"""Run --unit without SC2 dependencies; compute preflight also exercises real learners."""
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import shlex

import torch as th
import ozstar_submit_dropout36 as suite
sys.path.insert(0, str(suite.old.ROOT / "src"))
from modules.mixers.state_dropout import StateDropoutMixer


def check():
    th.set_num_threads(1)
    th.manual_seed(33)
    plans = suite.build_plans(suite.old.ROOT)
    suite.old.validate_config_keys(suite.old.ROOT, plans)
    for p in plans:
        x = dict(v.split("=",1) for v in shlex.split(p["exports"]["EXTRA_ARGS"]))
        _, mode, refresh = next(a for a in suite.ARMS if a[0] == p["label"])
        assert x["mixer_dropout_mode"] == mode and float(x["mixer_dropout_p"]) == .8
        assert x["mixer_state_refresh_enabled"] == str(refresh) and x["mixer_state_noise"] == "False"
        assert x["learner"] == ("mixer_state_refresh_learner" if refresh else "clean_learner")
        if p["seed"] != 1:
            continue
        d = p["raw_state_dim"]
        args = SimpleNamespace(state_shape=d, n_agents=3, mixing_embed_dim=8,
            mixer_dropout_mode=mode, mixer_dropout_p=.8, mixer_state_noise=False)
        m = StateDropoutMixer(args)
        states = th.full((20,40,d), .5)
        assert th.equal(m.transform(states), states)
        masked = m.transform(states, sample=True)
        assert abs((masked == 0).float().mean().item() - .8) < .012
        assert th.allclose(masked[masked != 0], th.full_like(masked[masked != 0], 2.5))
        assert not th.equal(masked[:,0], masked[:,1])
        q = th.randn(20,40,3,requires_grad=True)
        m(q,states,sample=True).square().mean().backward()
        assert q.grad.abs().sum() > 0
        if mode != "fixed":
            param = m.gate if mode == "gated" else m.drop_logits
            assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
        m.eval()
        assert th.equal(m.transform(states, sample=True), states)
    print("PASS 36 plans and 12 mixer forward/backward checks", flush=True)
    if "--unit" in sys.argv:
        return
    from smoke_test_fixed_mask_noise import make
    with TemporaryDirectory() as tmp:
        for plan in plans:
            if plan["seed"] != 1:
                continue
            learner,batch = make(plan,tmp)
            assert isinstance(learner.mixer, StateDropoutMixer) and not learner.target_mixer.training
            before = batch["state"].clone()
            model = learner.mixer
            if model.mode == "learned":
                logits = model.drop_logits.detach().clone()
            learner.train(batch, 1_000_000, 1)
            assert th.equal(batch["state"],before)
            assert all(th.isfinite(v).all() for v in learner.params)
            if model.mode == "learned":
                assert not th.equal(logits, model.drop_logits)
            if model.mode == "gated":
                assert ((model.gate >= 0) & (model.gate <= 1)).all()
            print("PASS TD",plan["job_name"],flush=True)


if __name__ == "__main__":
    check()
