# SPDX-License-Identifier: MIT
"""Run the synthetic federated glucose reconstruction experiment."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import jax
import numpy as np

from .cnn_privacy import receipt, verify
from .dmss import load_clients
from . import patient_exports
from .evaluation import evaluate
from .experiment import TrainingConfig, run_training
from .fixture import make_clients
from .physiology import PARAM_NAMES
from .reporting import write_plots


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Optional authorized py-mgipsim CSV, directory of Patient_N.csv files, ZIP or legacy DMSS.R archive; default is independent artificial fixture')
    parser.add_argument('--sample-minutes', type=int, choices=[1, 5],
                        help='py-mgipsim export interval (default: 5; ignored for fixture/DMSS.R)')
    parser.add_argument('--out', type=Path, default=Path('results/dmss'))
    defaults = {'rounds': 4, 'epochs': 1, 'hours': 12, 'batch-size': 8,
                'samples': 4, 'eval-samples': 64, 'seed': 42}
    for name, value in defaults.items():
        parser.add_argument('--' + name, type=int, default=value)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--glucose', choices=['interstitial', 'sensor'], default='interstitial')
    parser.add_argument('--modes', nargs='+', choices=['federated', 'private', 'centralized', 'local'],
                        default=['federated', 'private'])
    parser.add_argument('--clip', type=float, default=.015)
    parser.add_argument('--sigma', type=float, default=2.)
    parser.add_argument('--delta', type=float, default=1e-5)
    parser.add_argument('--noise-source', choices=['system', 'seeded'], default='system')
    args = parser.parse_args()
    if min(args.rounds, args.epochs, args.batch_size, args.samples, args.eval_samples) < 1 or args.lr <= 0:
        parser.error('Positive hyperparameters required')
    if len(set(args.modes)) != len(args.modes):
        parser.error('Repeated modes are not supported')
    return args


def build_report(args, clients, dataset, audit=None):
    digest = None
    if args.data:
        if args.data.is_dir():
            # Hash a canonical manifest of relative paths and file content hashes.
            entries = []
            for path in patient_exports.patient_csv_files(args.data):
                with path.open('rb') as file:
                    entries.append([path.relative_to(args.data).as_posix(),
                                    hashlib.file_digest(file, 'sha256').hexdigest()])
            manifest = json.dumps(entries, ensure_ascii=True, separators=(',', ':'))
            digest = hashlib.sha256(manifest.encode('utf-8')).hexdigest()
        else:
            with args.data.open('rb') as file:
                digest = hashlib.file_digest(file, 'sha256').hexdigest()
    return {
        'data_sha256': digest,
        'data_sha256_kind': ('csv-directory-manifest' if args.data and args.data.is_dir() else 'file' if args.data else None),
        'dataset': dataset,
        'preprocessing_audit': audit,
        'config': {k: v for k, v in vars(args).items() if k not in ('data', 'out')},
        'jax_version': jax.__version__,
        'python_version': platform.python_version(),
        'parameter_names': list(patient_exports.PARAM_NAMES if audit is not None else PARAM_NAMES),
        'input_semantics': ('normalized py-mgipsim input drives; physical units unverified'
                            if audit is not None else 'legacy fixture/DMSS.R profile'),
        'input_profile': ({'channels': ['glucose', 'fast_carbs', 'slow_carbs', 'insulin'],
                           'drive_divisors': patient_exports.INPUT_SCALE.tolist(),
                           'drive_signs': patient_exports.SIGNS.tolist(),
                           'parameter_reference': patient_exports.REFERENCE.tolist()}
                          if audit is not None else None),
        'task': 'within-known-patient retrospective trajectory reconstruction; NOT forecasting',
        'privacy': 'synthetic-only full report; NOT DP. Conditional accounting covers noisy global encoder only, not this report or other model releases.',
        'clients': [
            {'id': c.id, 'minutes': c.minutes,
             **{s: len(getattr(c, s)['y']) for s in ('train', 'val', 'test')}}
            for c in clients
        ],
        'models': {},
    }


def prepare_receipt(args, clients):
    path = args.out / 'privacy_receipt.json'
    if path.exists():
        path.unlink()
    if 'private' not in args.modes:
        return None
    ledger = receipt(args.rounds, args.clip, args.sigma, args.delta,
                     [c.id for c in clients], args.noise_source)
    if verify(ledger):
        raise RuntimeError('Internal accounting check failed')
    return ledger


def main():
    args = parse_args()
    audit = None
    if args.data and patient_exports.is_patient_export(args.data):
        if args.sample_minutes is None:
            args.sample_minutes = 5
        clients, audit = patient_exports.load_patient_exports(args.data, args.hours, args.sample_minutes)
        dataset = 'py-mgipsim synthetic patient exports'
    elif args.data:
        clients = load_clients(args.data, args.hours, args.glucose)
        dataset = 'DMSS.R external synthetic archive (legacy)'
    else:
        clients = make_clients(args.hours)
        dataset = 'independent artificial fixture'
    print(f'{dataset}: {len(clients)} clients', flush=True)
    if len(clients) == 1 and any(m in ('federated', 'private') for m in args.modes):
        print('Warning: one client is a smoke test, not multi-client federated learning.', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    ledger = prepare_receipt(args, clients)
    report = build_report(args, clients, dataset, audit)
    config = TrainingConfig(
        rounds=args.rounds, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, samples=args.samples, seed=args.seed, clip=args.clip,
        sigma=args.sigma, noise_source=args.noise_source,
    )
    samples = {}
    for mode in args.modes:
        trained = run_training(clients, mode, config)
        val, _ = evaluate(clients, trained, mode, 'val', args.seed + 101, args.eval_samples)
        test, examples = evaluate(clients, trained, mode, 'test', args.seed + 102, args.eval_samples)
        report['models'][mode] = {'train_objective': trained.history, 'validation': val, 'test': test}
        samples[mode] = examples
        if mode != 'local':
            np.savez(args.out / f'{mode}_encoder.npz',
                     **{k: np.asarray(v) for k, v in trained.encoder.items()})
        print(f'{mode}: test RMSE {test["rmse"]:.2f} mg/dL; MAE {test["mae"]:.2f} mg/dL', flush=True)
    if ledger is not None:
        (args.out / 'privacy_receipt.json').write_text(json.dumps(ledger, indent=2) + '\n')
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    write_plots(args.out, clients, samples, report, ledger)


if __name__ == '__main__':
    main()
