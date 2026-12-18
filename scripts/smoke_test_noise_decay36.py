"""Check collected mixer inputs and one learner update per map and arm."""
import argparse
import shlex
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

import ozstar_submit_noise_decay36 as suite


def check_inputs(plan, factory, base, configure, cfg):
    opts = {k: yaml.safe_load(v) for k, v in
            (item.split('=', 1) for item in shlex.split(plan['exports']['EXTRA_ARGS']))}
    opts.update(env='sc2', env_args=dict(cfg, seed=plan['seed'], map_name=plan['map_name']),
                clean_model_type=plan['exports']['MODEL_TYPE'], mixer='qmix')
    args = SimpleNamespace(**opts)
    configure(args)
    assert not args.mixer_state_refresh_enabled
    env = factory(**args.env_args)
    d = plan['raw_state_dim']
    raw = np.linspace(-1, 1, d, dtype=np.float32)
    rng = np.random.default_rng(np.random.SeedSequence([plan['seed'], 271828, 0, 0]))
    try:
        assert env.get_state_size() == plan['mixer_state_dim']
        with patch.object(base, 'get_state', return_value=raw), patch.object(base, 'reset'):
            for step in (0, 2_000_000, 4_000_000, 6_000_000, 7_999_999, 8_000_000, 10_000_000):
                env.set_noise_progress(step)
                env.reset()
                for t in (0, 1):
                    env._episode_steps = t
                    x = env.get_state()
                    assert np.array_equal(x, env.get_state()) and x.dtype == np.float32
                    frac = max(0, 1 - step / 8_000_000)
                    if plan['label'] == 'qmix_add1x_decay8m':
                        np.testing.assert_allclose(x, raw + frac*rng.random(d, dtype=np.float32), atol=1e-7)
                    else:
                        assert np.array_equal(x[:d], raw)
                        n = int(np.ceil(9*d*frac)) if plan['label'] == 'qmix_noise9x_to_ones8m' else 0
                        if n:
                            assert np.array_equal(x[d:d+n], rng.random(9*d, dtype=np.float32)[:n])
                        assert np.all(x[d+n:] == 1)
            return x
    finally:
        env.close()


def inputs_only():
    """Use the production noise wrapper and factory without SC2 or PyTorch."""
    root = suite.old.ROOT
    for path in ('run/run.py', 'runners/episode_runner.py', 'runners/parallel_runner.py'):
        source = root / 'src' / path
        compile(source.read_bytes(), str(source), 'exec')
    plans = suite.build_plans(root)
    suite.old.validate_config_keys(root, plans)
    dims = {name: dim for _, name, dim in suite.old.base.MAPS}

    class StubSC2:
        def __init__(self, map_name, seed):
            self._seed = seed
            self.dim = dims[map_name]
            self.obs_instead_of_state = False

        def get_state_size(self):
            return self.dim

        def reset(self):
            pass

        def get_state(self):
            raise NotImplementedError

        def close(self):
            pass

    sys.path.insert(0, str(root / 'src'))
    with patch.dict(sys.modules, {'envs.starcraft': SimpleNamespace(StarCraft2Env=StubSC2)}):
        from envs import sc2_env
        from envs.starcraft_mixer_noise import configure_noise_env
        for p in plans:
            check_inputs(p, sc2_env, StubSC2, configure_noise_env, {})
    print('PASS 36 configurations and input schedules; simulator and learner not started')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs-only', action='store_true')
    if parser.parse_args().inputs_only:
        return inputs_only()
    import torch as th
    from smoke_test_fixed_mask_noise import ENV, StarCraft2Env, configure_noise_env, make
    th.set_num_threads(1)
    root = suite.old.ROOT
    cfg = yaml.safe_load((root/'src/config/envs/sc2.yaml').read_text())['env_args']
    references = {}
    for mult, historical in ((1, suite.old.base.build_plans(root, experiment='noise')),
                             (9, suite.old.build_plans(root))):
        for plan in historical:
            if plan['label'] == f'qmix_noise{mult}x' and plan['seed'] == 1:
                references[plan['map_name'], mult] = plan
    with TemporaryDirectory() as temp:
        for p in suite.build_plans(root):
            if p['seed'] != 1:
                continue
            x = check_inputs(p, ENV['sc2'], StarCraft2Env, configure_noise_env, cfg)
            learner, batch = make(p, temp)
            learner.args.seed = p['seed']
            assert batch['state'].shape[-1] == len(x)
            if len(x) > p['raw_state_dim']:
                # make() resets the torch seed for each model. Compare before any TD update.
                mult = len(x) // p['raw_state_dim'] - 1
                ref, _ = make(references[p['map_name'], mult], temp)
                actual, expected = learner.mixer.state_dict(), ref.mixer.state_dict()
                assert actual.keys() == expected.keys()
                assert all(th.equal(actual[k], expected[k]) for k in actual), 'Mixer initialization mismatch'
                del ref
            batch['state'][:] = th.from_numpy(x)
            learner.train(batch, 1_000_000, 1)
            assert all(th.isfinite(v).all() for v in learner.params)
            print('PASS', p['job_name'], flush=True)


if __name__ == '__main__':
    main()
