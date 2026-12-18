"""Live-state QMIX: additive amplitude decay, two constant controls and concat count decay."""
from copy import deepcopy
import shlex

import ozstar_submit_noise90_18jobs as old

GROUP = 'smac_qmix_noise_decay36_20261218'
ARMS = (('qmix_add1x_decay8m', 'add_decay8m', 1),
        ('qmix_ones1x', 'ones', 1),
        ('qmix_ones9x', 'ones', 9),
        ('qmix_noise9x_to_ones8m', 'concat_decay8m', 9))


def build_plans(repo):
    plans = []
    for template in old.base.build_plans(repo, experiment='noise'):
        if template['label'] != old.base.MODELS[1]:
            continue
        for label, profile, mult in ARMS:
            p = deepcopy(template)
            args = dict(v.split('=', 1) for v in shlex.split(p['exports']['EXTRA_ARGS']))
            add = profile == 'add_decay8m'
            if add:
                args.pop('mixer_fixed_mask_kind')
                args['learner'] = 'clean_learner'
            args.update(mixer_noise_profile=profile, mixer_state_additive=str(add),
                        mixer_state_noise_multiplier=str(mult))
            old.rename(p, f"{p['scene']}_{label}_10m_s{p['seed']}_decay20261218")
            d = p['raw_state_dim']
            memory = '64G' if mult == 9 and p['map_name'] == 'corridor' else '32G'
            p.update(label=label, memory=memory, mixer_state_dim=d if add else (1+mult)*d,
                     noise_state_dim=0 if profile == 'ones' else mult*d,
                     inventory_note=f'Live state; {profile}; {mult}x; decay by rollout t_env, ends at 8M.')
            p['sbatch_args'] = ['--mem='+memory if a.startswith('--mem=') else a for a in p['sbatch_args']]
            p['exports'].update(GROUP_NAME=GROUP, EXTRA_ARGS=shlex.join(k+'='+v for k,v in args.items()))
            plans.append(p)
    expected = {(m, label, i) for _, m, _ in old.base.MAPS for label, _, _ in ARMS for i in (1, 2, 3)}
    if (len(plans) != 36 or len({p['job_name'] for p in plans}) != 36 or
            {(p['map_name'], p['label'], p['seed']) for p in plans} != expected):
        raise RuntimeError('Incomplete noise decay matrix')
    return plans


if __name__ == '__main__':
    old.run_suite(GROUP, build_plans(old.ROOT), 'scripts/smoke_test_noise_decay36.py', __file__, __doc__)
