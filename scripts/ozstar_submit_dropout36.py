"""Clean mixer-state dropout: four arms, three SMAC maps, seeds 1/2/3."""
from copy import deepcopy
import shlex

import ozstar_submit_add_stage36 as stage

old = stage.old
GROUP = "smac_mixer_dropout80_36jobs_v1"
ARMS = (
    ("qmix_drop80", "fixed", False),
    ("qmix_fast8m_drop80", "fixed", True),
    ("qmix_fast8m_gate1_drop80", "gated", True),
    ("qmix_fast8m_learned_drop80", "learned", True),
)


def build_plans(repo):
    plans = []
    for base in stage.build_plans(repo):
        if base["label"] != "qmix_faststages8m":
            continue
        for label, mode, refresh in ARMS:
            p = deepcopy(base)
            x = dict(v.split("=", 1) for v in shlex.split(p["exports"]["EXTRA_ARGS"]))
            x.update(learner="mixer_state_refresh_learner" if refresh else "clean_learner",
                     mixer_state_refresh_enabled=str(refresh), mixer_dropout_mode=mode,
                     mixer_dropout_p="0.8")
            old.rename(p, f"{p['scene']}_{label}_10m_s{p['seed']}_drop80v1")
            p.update(label=label, inventory_note=f"Clean state; refresh8M={refresh}; {mode} "
                     "online inverted field dropout p_drop0=.8, per replay timestep, deterministic target.")
            p["exports"].update(GROUP_NAME=GROUP, EXTRA_ARGS=shlex.join(k+"="+v for k,v in x.items()))
            plans.append(p)
    expected = {(m,l,i) for _,m,_ in old.base.MAPS for l,_,_ in ARMS for i in (1,2,3)}
    if (len(plans) != 36 or len({p["job_name"] for p in plans}) != 36 or
            {(p["map_name"],p["label"],p["seed"]) for p in plans} != expected):
        raise RuntimeError("Invalid dropout cohort")
    return plans


if __name__ == "__main__":
    old.run_suite(GROUP, build_plans(old.ROOT), "scripts/smoke_test_dropout36.py", __file__, __doc__)
