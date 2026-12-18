"""Opt-in appended or additive uniform mixer noise; obs unchanged.

Noise is sampled once per observed simulator timestep and stored in the normal
replay state. Repeated get_state calls, online/target forwards and diagnostics
therefore reuse the same values. Private worker-specific train/eval RNGs never
consume NumPy's global exploration/environment RNG.
"""
import numpy as np

from .starcraft import StarCraft2Env

DECAY_STEPS = 8_000_000


def validate_noise_multiplier(value):
    if type(value) is not int or value < 1:
        raise ValueError('State noise multiplier must be a positive integer')
    return value


def configure_noise_env(args):
    if not getattr(args, 'mixer_state_noise', False):
        return
    additive = getattr(args, 'mixer_state_additive', False)
    profile = getattr(args, 'mixer_noise_profile', 'uniform')
    if profile != 'uniform' and (getattr(args, 'mixer_state_refresh_enabled', False)
            or (not additive and (args.learner != 'fixed_onefill_mask_learner'
                                  or args.mixer_fixed_mask_kind != 'all_ones'))):
        raise ValueError('Noise controls require live states and ungated QMIX')
    expected = 'mixer_state_refresh_learner' if getattr(args, 'mixer_state_refresh_enabled', False) else 'clean_learner'
    if additive and args.learner != expected:
        raise ValueError('Additive noise requires ungated QMIX with matching refresh mode')
    if args.learner == 'clean_learner' and not additive:
        raise ValueError('Use the historical identity learner for plain concatenation')
    if (args.env != 'sc2' or args.clean_model_type != 'qmix_minimal' or args.mixer != 'qmix' or
            args.learner not in {'clean_learner', 'mixer_state_refresh_learner',
                                'fixed_onefill_mask_learner', 'noise_projected_refresh_learner',
                                'noise_projected_freeze_refresh_learner'}):
        raise ValueError('State noise is opt-in to the audited ordinary-agent mixer experiments only')
    args.env_args = dict(args.env_args, mixer_state_noise=True, mixer_state_additive=additive,
                        mixer_noise_profile=profile,
                        mixer_state_noise_seed=args.mixer_state_noise_seed, mixer_state_noise_stream=0,
                        mixer_state_noise_multiplier=validate_noise_multiplier(
                            getattr(args, 'mixer_state_noise_multiplier', 1)))


class MixerNoiseStarCraft2Env(StarCraft2Env):
    def __init__(self, noise_seed=271828, noise_stream=0, noise_multiplier=1, additive=False,
                 mixer_noise_profile='uniform', **kwargs):
        if type(noise_seed) is not int or noise_seed < 0 or type(noise_stream) is not int or noise_stream < 0:
            raise ValueError('Noise seed and worker stream must be nonnegative integers')
        self.noise_multiplier = validate_noise_multiplier(noise_multiplier)
        if type(additive) is not bool or (additive and self.noise_multiplier != 1):
            raise ValueError('Additive noise needs exactly one draw per state field')
        self.additive = additive
        self.profile = mixer_noise_profile
        if self.profile != 'uniform' and (self.profile, additive, noise_multiplier) not in {
                ('add_decay8m', True, 1), ('ones', False, 1), ('ones', False, 9),
                ('concat_decay8m', False, 9)}:
            raise ValueError('Invalid mixer noise profile, layout or multiplier')
        self.set_noise_progress(0)
        super().__init__(**kwargs)
        if self.obs_instead_of_state:
            raise ValueError('State-noise experiment requires ordinary global state, not concatenated observations')
        self.raw_state_dim = int(super().get_state_size())
        self.noise_dim = self.raw_state_dim * self.noise_multiplier
        seed = 0 if self._seed is None else int(self._seed)
        self._noise_rng = [np.random.default_rng(np.random.SeedSequence(
            [seed % 2**32, noise_seed, noise_stream, mode])) for mode in (0, 1)]
        self._noise_test = False
        self._noise_cache = None
        self._noise_cache_step = None

    def set_noise_progress(self, t_env):
        # Fixed for one rollout. Replay retains the collected condition.
        self.remaining = max(0, DECAY_STEPS - int(t_env))

    def set_noise_test_mode(self, test_mode):
        if type(test_mode) is not bool:
            raise ValueError('Noise test mode must be boolean')
        self._noise_test = test_mode

    def reset(self):
        self._noise_cache = self._noise_cache_step = None
        return super().reset()

    def get_state_size(self):
        if self.additive:
            return int(super().get_state_size())
        return (1 + self.noise_multiplier) * int(super().get_state_size())

    def get_state(self):
        raw = np.asarray(super().get_state(), dtype=np.float32)
        if raw.shape != (self.raw_state_dim,):
            raise RuntimeError('Raw SMAC state dimension changed')
        key = (self._noise_test, int(self._episode_steps))
        if key != self._noise_cache_step:
            if self.profile == 'ones':
                self._noise_cache = np.ones(self.noise_dim, dtype=np.float32)
            else:
                # Draw the full vector to preserve the historical RNG stream.
                self._noise_cache = self._noise_rng[int(self._noise_test)].random(
                    self.noise_dim, dtype=np.float32)
                if self.profile == 'add_decay8m':
                    self._noise_cache *= self.remaining / DECAY_STEPS
                elif self.profile == 'concat_decay8m':
                    active = (self.noise_dim * self.remaining + DECAY_STEPS - 1) // DECAY_STEPS
                    self._noise_cache[active:] = 1.0
            self._noise_cache_step = key
        if self.additive:
            return raw + self._noise_cache
        return np.concatenate((raw, self._noise_cache)).astype(np.float32, copy=False)

    def get_env_info(self):
        info = super().get_env_info()
        if self.profile != 'uniform':
            info.update(mixer_noise_raw_state_dim=self.raw_state_dim,
                        mixer_noise_dim=0 if self.additive else self.noise_dim,
                        mixer_noise_distribution=self.profile)
            return info
        if self.additive:
            info.update(mixer_noise_raw_state_dim=self.raw_state_dim, mixer_noise_dim=0,
                        mixer_noise_distribution='additive_uniform_0_1')
            return info
        info.update(mixer_noise_raw_state_dim=self.raw_state_dim,
                    mixer_noise_dim=self.noise_dim, mixer_noise_distribution='uniform_0_1')
        return info
