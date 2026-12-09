"""No simulator launch, no W&B: real env layouts, MAC rollout, TD and cutoff tests."""
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch as th
import yaml

import ozstar_submit_slot_gate_54jobs as suite
from smoke_test_fixed_mask_noise import (ENV, StarCraft2Env, extras, make, make_case,
    configure_noise_env, EpisodeBatch, OneHot, REGISTRY)
from controllers.clean_controller import CleanMAC
from modules.slot_ablation_gate import penalty


def actor_case(plan, temp):
    cfg = extras(plan)
    cfg.update(clean_model_type="qmix_minimal")
    mac, _, raw, logger = make_case("baseline", plan["map_name"], config_overrides=cfg,
                                     production_shapes=True)
    args = mac.args
    args.env, args.wandb_run_name, args.local_results_path = "sc2", plan["job_name"], temp
    configure_noise_env(args)
    scheme = {k: dict(v) for k,v in raw.scheme.items() if k not in ("filled","actions_onehot")}
    d = scheme["obs"]["vshape"]
    scheme["obs"]["vshape"] = 10*d
    batch = EpisodeBatch(scheme, raw.groups, raw.batch_size, raw.max_seq_length,
                         preprocess={"actions": ("actions_onehot", [OneHot(args.n_actions)])})
    data = {k:v for k,v in raw.data.transition_data.items() if k != "actions_onehot"}
    obs = data["obs"]
    data["obs"] = th.cat([obs, th.randn(*obs.shape[:-1], d*9)], dim=-1)
    batch.update(data, mark_filled=False)
    mac = CleanMAC(batch.scheme, raw.groups, args)
    learner = REGISTRY[args.learner](mac, batch.scheme, logger, args)
    learner.last_image_t = 10_000_000
    return learner, batch


def env_check(map_name):
    cfg = yaml.safe_load((suite.ROOT/"src/config/envs/sc2.yaml").read_text())["env_args"]
    cfg.update(map_name=map_name, seed=7)
    plain = ENV["sc2"](**cfg)
    env = ENV["sc2"](**cfg, slot_ablation_site="actor", slot_noise_distribution="normal")
    try:
        d = plain.get_obs_size()
        assert env.get_obs_size() == 10*d and plain.get_state_size() == env.get_state_size()
        with patch.object(StarCraft2Env, "get_obs_agent", return_value=np.ones(d, np.float32)):
            env._episode_steps = 0
            x = env.get_obs_agent(0)
            assert np.all(x[:d] == 1) and np.array_equal(x, env.get_obs_agent(0))
            assert not np.array_equal(x, env.get_obs_agent(1))
            assert x.min() < 0 and x.max() > 1
            env._episode_steps += 1
            assert not np.array_equal(x, env.get_obs_agent(0))
    finally:
        env.close()
        plain.close()


def main():
    th.set_num_threads(1)
    plans = suite.build_plans(suite.ROOT)
    suite.old.validate_config_keys(suite.ROOT, plans)
    for _, name, _ in suite.old.base.MAPS:
        env_check(name)
    for kind, values, sign in [("l1", .2, 1), ("mean", .5, -1), ("mean", .9, 1)]:
        p = th.full((10,), values, requires_grad=True)
        penalty(p, kind, .8).backward()
        assert th.all(p.grad.sign() == sign)
    with tempfile.TemporaryDirectory() as temp:
        for plan in plans:
            if plan["seed"] != 1:
                continue
            actor = plan["gate_site"] == "actor"
            case_dir = Path(temp) / plan["job_name"]
            case_dir.mkdir()
            def build_case():
                learner, batch = (actor_case if actor else make)(plan, str(case_dir))
                # Production supplies this top-level Sacred override via ozstar_train_offline.sbatch.
                learner.args.seed = int(plan["exports"]["SEED"])
                return learner, batch
            learner, batch = build_case()
            learner.train(batch, 4_999_999, 1)
            if plan["cut_at"] is None:
                learner.train(batch, 5_000_001, 2)
                assert learner.mixer.gate_parameter.requires_grad
                continue
            gate, _ = learner._slot(False)
            assert gate.grad is not None and th.isfinite(gate.grad).all()
            with th.no_grad():
                gate[:3].copy_(gate.new_tensor([.949, .95, .975]))
            learner.train(batch, 5_000_001, 2)
            frozen = gate.detach().clone()
            snapshots = list(case_dir.rglob("step_005000001*.json"))
            assert len(snapshots) == 1 and snapshots[0].with_suffix(".png").stat().st_size > 0
            assert th.equal(frozen[:3], gate.new_tensor([0., .95, .975]))
            assert th.equal(frozen, learner._slot(True)[0])
            assert not gate.requires_grad and gate not in learner.optimiser.state
            assert any(p.grad is not None for p in learner.mac.parameters() if p is not gate)
            learner.train(batch, 6_000_000, 3)
            assert th.equal(frozen, gate)
            learner.save_models(str(case_dir))
            loaded, _ = build_case()
            loaded.load_models(str(case_dir))
            assert not loaded._slot(False)[0].requires_grad and th.equal(loaded._slot(False)[0], frozen)
            print("PASS", plan["job_name"], flush=True)
    print("PASS 54-plan inventory; three layouts; all six arms per map; checkpoint/cutoff")


if __name__ == "__main__":
    main()
