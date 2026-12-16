#!/usr/bin/env python3
"""Run the historical noisy QMIX pair with 9D nuisance slots instead of D."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import ozstar_submit_fixed_mask_noise_27jobs as base
from ozstar_submit_linear_three_model_counter_mmm2_10m_3seeds import validate_config_keys
from ozstar_submit_qmix_vdn_calibration_gate_18jobs import rename

ROOT = Path(__file__).resolve().parents[1]
GROUP = 'smac_noise90_init1_fast8m_vs_qmix_18jobs_20261203'
MULTIPLIER = 9
SMOKE = 'scripts/smoke_test_noise90.py'
LABELS = ('qmix_noise9x', 'qmix_projected_init1_faststages8m_noise9x')


def build_plans(repo):
    plans = base.build_plans(repo, experiment='noise')
    for plan in plans:
        gated = plan['label'] == base.MODELS[2]
        label = LABELS[gated]
        raw_dim = plan['raw_state_dim']
        # The refresh arm stores live and held states in replay.  The largest
        # map needs more headroom at the historical replay capacity.
        memory = '64G' if plan['map_name'] == 'corridor' else '32G'
        args = dict(v.split('=', 1) for v in shlex.split(plan['exports']['EXTRA_ARGS']))
        args['mixer_state_noise_multiplier'] = str(MULTIPLIER)
        plan.update(label=label, memory=memory, noise_state_dim=MULTIPLIER * raw_dim,
                    mixer_state_dim=(1 + MULTIPLIER) * raw_dim)
        plan['exports'].update(GROUP_NAME=GROUP, EXTRA_ARGS=shlex.join(k+'='+v for k,v in args.items()))
        rename(plan, '{}_{}_10m_s{}_noise90d20261203'.format(plan['scene'], label, plan['seed']))
        plan['sbatch_args'] = ['--mem='+memory if a.startswith('--mem=') else a
                              for a in plan['sbatch_args']]
        plan['inventory_note'] = (
            'Fresh 10M; D real state + 9D U[0,1) mixer-only noise, one draw per timestep; '
            'ordinary actor obs unchanged. Seeds 1/2/3, 48h, offline; historical replay and TD. '
            + ('Projected init1 one-fill + original 8M refresh of the concatenated state, no freeze.'
               if gated else 'Identity mixer input and live state from step zero; no learned gate.'))
    expected = {(scene, model, seed) for scene, _, _ in base.MAPS
                for model in LABELS for seed in (1, 2, 3)}
    observed = {(p['scene'], p['label'], p['seed']) for p in plans}
    if observed != expected or len(plans) != len({p['job_name'] for p in plans}) or len(plans) != 18:
        raise RuntimeError('Expected exactly 18 distinct map/model/seed combinations')
    return plans


def fingerprint(repo, plans):
    # The historical noise support was deployed as an overlay; include both
    # tracked files and untracked source so it cannot change after preflight.
    names = subprocess.check_output(['git', 'ls-files', '--cached', '--others',
                                     '--exclude-standard', '-z', '--', 'src', 'scripts'],
                                    cwd=repo).decode().split('\0')
    digest = hashlib.sha256(json.dumps(plans, sort_keys=True).encode())
    for name in sorted(set(names)):
        if Path(name).suffix not in {'.py', '.yaml', '.yml', '.json', '.sh', '.sbatch'}:
            continue
        path = repo / name
        if not path.is_file() or path.is_symlink():
            raise RuntimeError('Missing or linked source: ' + name)
        digest.update(name.encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def run_suite(group, plans, smoke, entrypoint, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    submit = os.environ.get('SUBMIT') == 'YES'
    if args.preflight and submit:
        parser.error('--preflight and SUBMIT=YES are separate steps')
    for p in plans:
        print('{}: state={} mixer={} noise_draws={}; {}'.format(
            p['job_name'], p['raw_state_dim'], p['mixer_state_dim'], p['noise_state_dim'], p['memory']), flush=True)
    if not (args.preflight or submit):
        print(f'Plan only: {len(plans)} fresh jobs; run compute preflight before SUBMIT=YES.')
        return
    validate_config_keys(ROOT, plans)
    runtime = Path(os.environ.get('RUNTIME_ROOT', '/home/kyang/gomarl-runtime/gomarl-dual-branch'))
    receipt = runtime / 'ozstar_logs' / ('.'+group+'_preflight.json')
    if any(p.is_symlink() for p in (runtime, receipt.parent, receipt)):
        raise RuntimeError('Unsafe preflight receipt path')
    current = fingerprint(ROOT, plans)
    python = str(Path(sys.executable).resolve())
    if args.preflight:
        job = os.environ.get('SLURM_JOB_ID', '')
        if not job.isdigit():
            raise RuntimeError('Preflight must run in a Slurm compute allocation')
        sys.path.insert(0, str(ROOT/'src'))
        base.validate_maps()
        subprocess.run([sys.executable, smoke], cwd=ROOT, check=True)
        if current != fingerprint(ROOT, plans):
            raise RuntimeError('Source changed during preflight')
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps(dict(fingerprint=current, python=python, job=job, time=time.time())))
        print('PREFLIGHT VERIFIED:', receipt, flush=True)
        return
    if not receipt.is_file():
        raise RuntimeError('Run --preflight in a compute allocation before submission')
    record = json.loads(receipt.read_text())
    if (record['fingerprint'] != current or record['python'] != python or
            not str(record['job']).isdigit() or not 0 <= time.time()-record['time'] < 86400):
        raise RuntimeError('Source/plan/Python changed or receipt expired; rerun --preflight')
    quota = subprocess.check_output(['quota', '-v'], text=True, timeout=30)
    base.parent.require_capacity(base.parent.parse_home_quota(quota))
    os.environ['REPO_DIR'] = str(ROOT)
    base.parent.submit_suite(group, entrypoint, lambda _: plans, (), map_validator=lambda: None)


def main():
    run_suite(GROUP, build_plans(ROOT), SMOKE, __file__, __doc__)


if __name__ == '__main__':
    main()
