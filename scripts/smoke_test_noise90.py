#!/usr/bin/env python3
"""Simulator-free checks with production SMAC shapes and real TD updates."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch as th
import yaml

import ozstar_submit_noise90_18jobs as suite
from smoke_test_fixed_mask_noise import ENV, StarCraft2Env, extras, make
from utils.mixer_state_importance import state_slot_names


def check_env(cfg, map_name, dim):
    common = dict(cfg, map_name=map_name, seed=1, mixer_state_noise=True)
    low = ENV['sc2'](**common)
    high = ENV['sc2'](**dict(common, mixer_state_noise_multiplier=9))
    same = ENV['sc2'](**dict(common, mixer_state_noise_multiplier=9))
    try:
        a, b = low.get_env_info(), high.get_env_info()
        assert (a['state_shape'], b['state_shape']) == (2*dim, 10*dim)
        assert b['mixer_noise_raw_state_dim'] == dim and b['mixer_noise_dim'] == 9*dim
        assert all(a[k] == b[k] for k in ('obs_shape', 'n_agents', 'n_actions', 'episode_limit'))
        raw = np.arange(dim, dtype=np.float32)
        with patch.object(StarCraft2Env, 'get_state', return_value=raw):
            for env in (low, high, same):
                env._episode_steps = 0
            x = high.get_state()
            assert np.array_equal(x, high.get_state()) and np.array_equal(x, same.get_state())
            assert np.array_equal(x[:2*dim], low.get_state())
            assert np.all((x[dim:] >= 0) & (x[dim:] < 1))
            high._episode_steps += 1
            assert not np.array_equal(x[dim:], high.get_state()[dim:])
    finally:
        for env in (low, high, same):
            env.close()


def check_learner(plan, temp):
    dim = plan['raw_state_dim']
    gated = plan['label'] == suite.LABELS[1]
    assert extras(plan)['mixer_state_noise_multiplier'] == 9
    learner, batch = make(plan, temp)
    assert batch['state'].shape[-1] == 10*dim
    assert learner.contract['noise_ratio'] == 9
    names = state_slot_names(learner.args, 10*dim)
    assert names[dim:] == ['noise_'+str(i) for i in range(9*dim)]
    probe = th.cat((th.ones(dim), th.zeros(9*dim)))
    metrics = learner._gate_metrics(probe)
    assert metrics['mixer_input/real_gate_mean'] == 1
    assert metrics['mixer_input/noise_gate_mean'] == 0
    assert learner.args.mixer_state_refresh_enabled == gated
    if gated:
        assert learner.args.mixer_state_refresh_full_steps == 8000000
        assert th.equal(batch['mixer_state_raw'][1], batch['state'][1])
    actor = learner.mac
    actor.init_hidden(batch.batch_size)
    before = actor.forward(batch, t=0).detach().clone()
    saved = batch['state'][..., dim:].clone()
    batch['state'][..., dim:] = .25
    actor.init_hidden(batch.batch_size)
    assert th.equal(before, actor.forward(batch, t=0).detach()), 'Noise leaked into the actor'
    batch['state'][..., dim:] = saved
    mixer = learner.mixer
    assert th.all(mixer.coefficients() == 1)
    q = th.zeros(batch.batch_size, batch.max_seq_length, learner.args.n_agents)
    assert th.allclose(mixer(q, batch['state']), mixer.base(q, batch['state']))
    learner.train(batch, 1000000, 1)
    assert all(th.isfinite(p).all() for p in learner.params)
    if gated:
        assert mixer.gate_parameter.grad is not None and th.isfinite(mixer.gate_parameter.grad).all()
        assert th.all((mixer.coefficients() >= 0) & (mixer.coefficients() <= 1))
    else:
        assert not hasattr(mixer, 'gate_parameter') and th.all(mixer.coefficients() == 1)
    print('PASS noise90 TD and input contracts:', plan['map_name'], plan['label'], flush=True)


def main():
    th.set_num_threads(1)
    cfg = yaml.safe_load((Path(suite.ROOT)/'src/config/envs/sc2.yaml').read_text())['env_args']
    plans = suite.build_plans(suite.ROOT)
    for _, map_name, dim in suite.base.MAPS:
        check_env(cfg, map_name, dim)
    with TemporaryDirectory(prefix='SYNTHETIC-noise90-') as temp:
        for plan in plans:
            if plan['seed'] == 1:
                check_learner(plan, temp)
    print('PASS 3 state layouts and 6 real learner updates; simulator not started', flush=True)


if __name__ == '__main__':
    main()
