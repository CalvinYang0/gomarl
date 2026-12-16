"""Verify matched 1x draws, unchanged observations and ungated TD updates."""
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import ozstar_submit_add_stage36 as suite


def check_noise(factory, base, cfg, dim):
    common = dict(cfg, mixer_state_noise=True, seed=7, mixer_state_noise_seed=271828)
    concat = factory(**common)
    add = factory(**common, mixer_state_additive=True)
    raw = np.linspace(-1, 1, dim, dtype=np.float32)
    try:
        assert add.get_state_size() == dim and concat.get_state_size() == 2*dim
        assert add.get_obs_size() == concat.get_obs_size()
        with patch.object(base, 'get_state', return_value=raw):
            previous = None
            for t in range(3):
                add._episode_steps = concat._episode_steps = t
                x, y = add.get_state(), concat.get_state()
                assert np.array_equal(x, raw + y[dim:]) and x.dtype == np.float32
                assert np.array_equal(x, add.get_state()) and not np.array_equal(x, previous)
                previous = x
    finally:
        add.close()
        concat.close()


def main():
    import torch as th
    import yaml
    from smoke_test_fixed_mask_noise import ENV, StarCraft2Env, make
    from modules.mixers.qmix import QMixer
    th.set_num_threads(1)
    root = suite.old.ROOT
    cfg = yaml.safe_load((root/'src/config/envs/sc2.yaml').read_text())['env_args']
    for _, name, dim in suite.old.base.MAPS:
        check_noise(ENV['sc2'], StarCraft2Env, dict(cfg, map_name=name), dim)
    with TemporaryDirectory() as temp:
        for p in suite.build_plans(root):
            if p['seed'] != 1:
                continue
            learner, batch = make(p, temp)
            assert type(learner.mixer) is QMixer
            assert batch['state'].shape[-1] == p['mixer_state_dim']
            if learner.args.mixer_state_refresh_enabled:
                raw = batch['mixer_state_raw']
                assert th.equal(batch['state'][0], raw[0, :1].expand_as(raw[0]))
                assert th.equal(batch['state'][1], raw[1])
            learner.train(batch, 1_000_000, 1)
            assert all(th.isfinite(v).all() for v in learner.params)
            print('PASS', p['job_name'], flush=True)


if __name__ == '__main__':
    main()
