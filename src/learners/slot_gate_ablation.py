"""Historical Double-Q TD(lambda) with one opt-in penalty on the online gate."""
import copy
import json
import math
from pathlib import Path

import torch as th

from .fixed_mask_noise_learner import NoiseProjectedRefreshLearner
from .onefill_gate_learner import OneFillGateLearner
from modules.mixers.qmix import QMixer
from modules.slot_ablation_gate import penalty


class PlainQMixer(QMixer):
    """Accept the shared TD routine's keyword arguments; state is untouched."""
    def forward(self, agent_qs, states, mode="eval", detach_gate=False):
        return super().forward(agent_qs, states)


class SparseSlotUpdates:
    def _setup_sparse(self):
        a = self.args
        if (a.slot_gate_penalty not in {"none", "l1", "mean"} or
                not math.isfinite(a.slot_gate_strength) or a.slot_gate_strength < 0 or
                not 0 < a.slot_gate_cut_threshold <= 1 or not 0 <= a.slot_gate_mean_target <= 1 or
                type(a.slot_gate_cut_step) is not int or a.slot_gate_cut_step <= 0):
            raise ValueError("Invalid slot gate configuration")
        self.contract.update(slot_penalty=a.slot_gate_penalty, strength=a.slot_gate_strength,
            mean_target=a.slot_gate_mean_target, cut_step=a.slot_gate_cut_step,
            threshold=a.slot_gate_cut_threshold, cut_rule="p < threshold -> 0; otherwise keep p")

    def _training_loss(self, td, kl, coefficient):
        p, _ = self._slot(False)
        if not p.requires_grad:
            return td
        return td + self.args.slot_gate_strength * penalty(p, self.args.slot_gate_penalty,
                                                          self.args.slot_gate_mean_target)

    @th.no_grad()
    def _before_training_update(self, t_env):
        p, stamp = self._slot(False)
        if t_env < self.args.slot_gate_cut_step or stamp.item() >= 0:
            return
        if not th.isfinite(p).all():
            raise RuntimeError("Non-finite gate at cutoff")
        kept = th.where(p >= self.args.slot_gate_cut_threshold, p, 0.)
        for target in (False, True):
            param, step = self._slot(target)
            param.copy_(kept)
            param.grad = None
            param.requires_grad_(False)
            step.fill_(t_env)
        self.optimiser.state.pop(p, None)
        self.last_image_t = t_env - self.image_interval

    @th.no_grad()
    def _after_main_optimizer_step(self):
        p, _ = self._slot(False)
        if not th.isfinite(p).all():
            raise RuntimeError("Non-finite slot gate")
        if p.requires_grad:
            p.clamp_(0, 1)

    def _log_gate_and_branch(self):
        p, stamp = self._slot(False)
        values = p.detach()
        n = values.numel() // 10
        out = {"slot_gate/frozen": int(stamp.item() >= 0), "slot_gate/mean": values.mean().item()}
        for key, block in (("real", values[:n]), ("noise", values[n:])):
            out["slot_gate/" + key + "_mean"] = block.mean().item()
            out["slot_gate/" + key + "_at_or_above_cut"] = (
                block >= self.args.slot_gate_cut_threshold).float().mean().item()
        return out

    def load_models(self, path):
        super().load_models(path)
        online, step = self._slot(False)
        target, other = self._slot(True)
        frozen = step.item() >= 0
        if step.item() != other.item() or (frozen and not th.equal(online, target)):
            raise ValueError("Inconsistent gate checkpoint")
        for param in (online, target):
            param.requires_grad_(not frozen)


class SparseMixerRefresh(SparseSlotUpdates, NoiseProjectedRefreshLearner):
    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        for m in (self.mixer, self.target_mixer):
            m.register_buffer("sparse_frozen_at", th.tensor(-1, dtype=th.long))
        self._setup_sparse()

    def _slot(self, target):
        m = self.target_mixer if target else self.mixer
        return m.gate_parameter, m.sparse_frozen_at


class SparseActorLearner(SparseSlotUpdates, OneFillGateLearner):
    """Reuse the TD update/checkpoint code only. No one-fill mixer or auxiliary branch."""
    def __init__(self, mac, scheme, logger, args):
        if (not hasattr(mac.agent, "obs_slot_gate") or not args.double_q or
                args.clean_model_type != "qmix_minimal" or args.mixer_state_refresh_enabled or
                args.qmix_condition_input != "state"):
            raise ValueError("Actor ablation requires gated minimal QMIX, live unmodified state")
        self.mac, self.target_mac = mac, copy.deepcopy(mac)
        self.logger, self.args = logger, args
        self.mixer = PlainQMixer(args)
        self.target_mixer = copy.deepcopy(self.mixer)
        self.params = self.main_params = list(mac.parameters()) + list(self.mixer.parameters())
        self.optimiser = self._make_optimiser(self.params)
        self.objective, self.gate_optimiser = "td", None
        self.ema_td = self.ema_kl = None
        self.image_interval = args.slot_heatmap_interval
        self.last_image_t, self.log_stats_t = -self.image_interval, -args.learner_log_interval-1
        self.train_steps = self.last_target_update_episode = 0
        self.contract = dict(architecture="shared_actor_obs_multiply", noise="9D N(0,1)",
                             gate_dim=mac.agent.obs_slot_gate.p.numel(), refresh=False)
        self._setup_sparse()

    def _slot(self, target):
        g = (self.target_mac if target else self.mac).agent.obs_slot_gate
        return g.p, g.frozen_at

    def _snapshot(self, t_env, states=None, valid=None):
        import matplotlib.pyplot as plt
        p, stamp = self._slot(False)
        v = p.detach().cpu()
        directory = Path(self.args.local_results_path)/"actor_slot_gate"/self.args.wandb_run_name
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / f"step_{t_env:09d}.json"
        dest.write_text(json.dumps(dict(t_env=int(t_env), real_dim=len(v)//10, gate=v.tolist(),
            frozen_at=int(stamp.item()), contract=self.contract), allow_nan=False))
        fig, ax = plt.subplots(figsize=(12, 2), constrained_layout=True)
        try:
            ax.imshow(v[None, :], aspect="auto", vmin=0, vmax=1)
            ax.axvline(len(v)//10 - .5, color="white")
            ax.set(xlabel="observation slots | appended Gaussian noise", yticks=[])
            fig.savefig(dest.with_suffix(".png"))
        finally:
            plt.close(fig)
        if self.logger.use_wandb:
            w = self.logger.wandb_module
            self.logger._update_wandb_buffer("actor_input/gate_heatmap", w.Image(str(dest.with_suffix(".png"))), t_env)
            w.save(str(dest), base_path=str(directory))
