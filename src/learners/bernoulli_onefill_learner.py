"""Joint historical TD with genuinely sampled, rather than weighted, state."""
import json
from pathlib import Path

from .onefill_gate_learner import OneFillGateLearner
from .mixer_state_refresh_learner import MixerStateRefreshAuditMixin
from modules.mixers.bernoulli_onefill_gate import BernoulliOneFillGateMixer


class BernoulliOneFillLearner(OneFillGateLearner):
    mixer_class = BernoulliOneFillGateMixer

    def __init__(self, mac, scheme, logger, args):
        if args.mixer_onefill_objective != 'td' or args.mixer_onefill_residual:
            raise ValueError('Bernoulli experiment requires single-mixer joint TD only')
        super().__init__(mac, scheme, logger, args)
        self.contract.update(version=8, architecture='single_qmix_bernoulli_onefill',
            sampling='independent_bernoulli_per_batch_timestep_field',
            target='independent_hard_bernoulli_one_sample',
            evaluation='hard_bernoulli_for_mixer_only_actor_unchanged',
            gate_gradient='biased_binary_concrete_straight_through',
            gate_scope='static_per_state_field_keep_probability',
            forward='x=m*state+(1-m); m in {0,1}; never substitute p for m',
            freeze='none', probability_importance_claim=False)
        for key in ('residual_scale', 'kl_prior', 'kl_ratio', 'kl_decay', 'kl_eps',
                    'kl_max', 'mc_coef'):
            self.contract.pop(key, None)

    def _gate_metrics(self, values):
        entropy = -(values.clamp_min(1e-8).log()*values +
                    (1-values).clamp_min(1e-8).log()*(1-values))
        return {'mixer_input/bernoulli_keep_probability_mean': values.mean().item(),
                'mixer_input/bernoulli_expected_open_slots': values.sum().item(),
                'mixer_input/bernoulli_entropy_mean': entropy.mean().item()}

    def _snapshot(self, t_env, states=None, valid=None):
        import matplotlib.pyplot as plt
        p = self.mixer.coefficients().detach().cpu()
        directory = Path(self.args.local_results_path)/'mixer_bernoulli_onefill_gate'/self.args.unique_token
        directory.mkdir(parents=True, exist_ok=True)
        stem = 'step_{:09d}_update_{:07d}'.format(int(t_env), self.train_steps)
        path, image = directory/(stem+'.json'), directory/(stem+'.png')
        record = dict(t_env=int(t_env), train_updates=self.train_steps,
            run_name=self.args.wandb_run_name, state_slot_names=self.names,
            keep_probability=p.tolist(), contract=self.contract,
            note='Keep probabilities, NOT input weights or proven importance. '
                 'Every actual mixer forward uses binary m; x=m*state+(1-m).')
        path.write_text(json.dumps(record, indent=2, allow_nan=False))
        fig, ax = plt.subplots(figsize=(max(14, len(self.names)*.15), 3), constrained_layout=True)
        try:
            pixels = ax.imshow(p.unsqueeze(0).numpy(), aspect='auto', vmin=0, vmax=1, cmap='Reds')
            ax.set_yticks([0], labels=['Bernoulli keep probability'])
            ax.set_xticks(range(len(self.names)), labels=self.names, rotation=90, fontsize=6)
            title = '{} / Bernoulli one-fill / seed={} / step={} / p0={} / binary masks; no freeze'.format(
                self.args.env_args.get('map_name'), self.args.seed, t_env,
                self.args.mixer_input_initial_probability)
            if self.args.wandb_run_name.startswith('SYNTHETIC'):
                title = 'SYNTHETIC QA — NOT EXPERIMENT DATA\n'+title
            ax.set_title(title)
            fig.colorbar(pixels, ax=ax)
            fig.savefig(image, dpi=130)
        finally:
            plt.close(fig)
        if self.logger.use_wandb:
            self.logger._update_wandb_buffer('mixer_input/bernoulli_keep_probability_heatmap',
                self.logger.wandb_module.Image(str(image)), t_env)
            self.logger.wandb_module.save(str(path), base_path=str(directory))


class BernoulliOneFillRefreshLearner(MixerStateRefreshAuditMixin, BernoulliOneFillLearner):
    refresh_architecture = 'historical_qmix_minimal_bernoulli_onefill'

    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        self.contract.update(architecture='single_qmix_bernoulli_onefill_with_refresh',
            mixer_state_refresh=self.refresh_contract,
            state_selection='collected held raw state BEFORE independent binary mask')
