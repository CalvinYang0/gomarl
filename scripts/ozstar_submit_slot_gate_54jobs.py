"""Dec 9: two families x three gate treatments x three maps x three seeds."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import ozstar_submit_noise90_18jobs as old
from ozstar_submit_qmix_vdn_calibration_gate_18jobs import rename

ROOT = Path(__file__).resolve().parents[1]
GROUP = "slot_gate_ablation_54jobs_20261209"
SMOKE = "scripts/smoke_test_slot_gate_ablation.py"


def build_plans(repo):
    plans = []
    for base in old.build_plans(repo):
        actor = base["label"] == old.LABELS[0]
        for kind in ("none", "l1", "mean"):
            p = deepcopy(base)
            x = dict(v.split("=", 1) for v in shlex.split(p["exports"]["EXTRA_ARGS"]))
            cut = actor or kind != "none"
            site = "actor" if actor else "mixer"
            label = f"{site}_{'normal' if actor else 'uniform'}9x_{kind}_{'cut5m95' if cut else 'continuous'}"
            if actor:
                x.update(learner="sparse_actor_gate", mixer_state_noise="False",
                         slot_ablation_site="actor", slot_noise_distribution="normal")
                p.update(mixer_state_dim=p["raw_state_dim"], noise_state_dim=0)
                # Replay holds observations per agent, not one state per team.
                p["memory"] = "128G" if p["map_name"] == "corridor" else "64G"
                p["sbatch_args"] = ["--mem="+p["memory"] if a.startswith("--mem=") else a
                                    for a in p["sbatch_args"]]
            elif cut:
                x["learner"] = "sparse_mixer_refresh"
            if cut:
                x.update(slot_gate_penalty=kind, slot_gate_strength="0.0" if kind=="none" else "0.01",
                         slot_gate_mean_target="0.8", slot_gate_cut_step="5000000",
                         slot_gate_cut_threshold="0.95")
            rename(p, f"{p['scene']}_{label}_10m_s{p['seed']}_slot20261209")
            p.update(label=label, gate_site=site, penalty=kind, cut_at=5000000 if cut else None,
                     inventory_note=("N(0,1) actor observation x p; live clean mixer" if actor
                       else "U[0,1) mixer state, historical 8M refresh and one-fill"))
            p["exports"].update(GROUP_NAME=GROUP, EXTRA_ARGS=shlex.join(k+"="+v for k,v in x.items()))
            plans.append(p)
    assert len(plans) == len({p["job_name"] for p in plans}) == 54
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    plans = build_plans(ROOT)
    for p in plans:
        print(p["job_name"], p["memory"])
    submit = os.environ.get("SUBMIT") == "YES"
    if not (submit or args.preflight):
        print("PLAN ONLY: 54 jobs")
        return
    old.validate_config_keys(ROOT, plans)
    runtime = Path(os.environ.get("RUNTIME_ROOT", "/home/kyang/gomarl-runtime/gomarl-dual-branch"))
    receipt = runtime/"ozstar_logs"/("."+GROUP+"_preflight.json")
    if runtime.resolve() != runtime or receipt.resolve() != receipt:
        raise RuntimeError("Unsafe receipt path")
    contract = dict(digest=old.fingerprint(ROOT, plans), python=str(Path(sys.executable).resolve()))
    if args.preflight:
        if submit or not os.environ.get("SLURM_JOB_ID", "").isdigit():
            raise RuntimeError("Preflight separately inside a compute allocation")
        sys.path.insert(0, str(ROOT / "src"))
        old.base.validate_maps()
        subprocess.run([sys.executable, SMOKE], cwd=ROOT, check=True)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps(dict(contract, time=time.time())))
        print("PREFLIGHT VERIFIED", receipt)
        return
    saved = json.loads(receipt.read_text())
    if not 0 <= time.time()-saved.pop("time") < 86400 or saved != contract:
        raise RuntimeError("Stale or mismatched preflight")
    parent = old.base.parent
    parent.require_capacity(parent.parse_home_quota(subprocess.check_output(["quota", "-v"], text=True)))
    os.environ["REPO_DIR"] = str(ROOT)
    parent.submit_suite(GROUP, __file__, lambda _: plans, (), map_validator=lambda: None)


if __name__ == "__main__":
    main()
