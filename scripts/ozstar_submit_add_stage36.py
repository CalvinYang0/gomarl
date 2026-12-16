"""Four ungated QMIX controls; reuse the existing clean and concat-1x baselines."""
from copy import deepcopy
import shlex

import ozstar_submit_noise90_18jobs as old

GROUP = 'smac_qmix_add_stage36_20261216'
# label, noise mode, use the historical 8M sample-and-hold schedule
ARMS = (('qmix_add1x', 'add', False),
        ('qmix_add1x_faststages8m', 'add', True),
        ('qmix_faststages8m', 'clean', True),
        ('qmix_noise1x_faststages8m', 'concat', True))


def build_plans(repo):
    plans = []
    for template in old.base.build_plans(repo, experiment='noise'):
        if template['label'] != old.base.MODELS[1]:
            continue
        for label, mode, stage in ARMS:
            p = deepcopy(template)
            args = dict(v.split('=', 1) for v in shlex.split(p['exports']['EXTRA_ARGS']))
            args.pop('mixer_fixed_mask_kind')
            args.update(learner='mixer_state_refresh_learner' if stage else 'clean_learner',
                        mixer_state_noise=str(mode != 'clean'), mixer_state_noise_multiplier='1',
                        mixer_state_additive=str(mode == 'add'), mixer_state_refresh_enabled=str(stage),
                        mixer_state_refresh_schedule='faster_stages', mixer_state_refresh_full_steps='8000000',
                        mixer_state_refresh_eval_live='True')
            old.rename(p, f"{p['scene']}_{label}_10m_s{p['seed']}_addstage20261216")
            d = p['raw_state_dim']
            p.update(label=label, mixer_state_dim=2*d if mode == 'concat' else d,
                     noise_state_dim=0 if mode == 'clean' else d,
                     inventory_note=f"Ungated QMIX; {mode}; FastStage8M={stage}; "
                     "noise if enabled: D independent U[0,1) draws per step; hold entire mixer input.")
            p['exports'].update(GROUP_NAME=GROUP, EXTRA_ARGS=shlex.join(k+'='+v for k,v in args.items()))
            plans.append(p)
    expected = {(m, label, i) for _, m, _ in old.base.MAPS for label, _, _ in ARMS for i in (1, 2, 3)}
    if (len(plans) != 36 or len({p['job_name'] for p in plans}) != 36 or
            {(p['map_name'], p['label'], p['seed']) for p in plans} != expected):
        raise RuntimeError('Incomplete add/stage suite')
    return plans


if __name__ == '__main__':
    old.run_suite(GROUP, build_plans(old.ROOT), 'scripts/smoke_test_add_stage36.py', __file__, __doc__)
