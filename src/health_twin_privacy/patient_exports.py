# SPDX-License-Identifier: MIT
"""Read py-mgipsim Patient_N.csv exports with unverified input units."""
import re
from contextlib import contextmanager
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from .dmss import Client

COLUMNS = ['Unnamed: 0', 'glucose (mgdl)', 'uFastCarbs ()', 'uSlowCarbs ()', 'uInsulin ()']
# Public, fixed numerical scales, NOT unit conversions or fitted statistics.
INPUT_SCALE = np.array([10., 10., 100.])
SIGNS = np.array([1., 1., -1.], dtype=np.float32)
REFERENCE = np.array([100., 4., 10., 10., 30.], dtype=np.float32)
PARAM_NAMES = ('equilibrium_glucose_mg_dl', 'glucose_relaxation_hours',
               'fast_carb_gain_per_normalized_input_hour',
               'slow_carb_gain_per_normalized_input_hour',
               'insulin_gain_per_normalized_input_hour')


PATIENT_NAME = re.compile(r'Patient_(\d+)\.csv$', re.IGNORECASE)


def patient_csv_files(path):
    """Find patient CSVs in a directory (including nested folders)."""
    return sorted(p for p in Path(path).rglob('*')
                  if p.is_file() and PATIENT_NAME.fullmatch(p.name))


def is_patient_export(path):
    """Detect py-mgipsim CSV, directory or ZIP sources."""
    path = Path(path)
    if path.is_dir() or path.suffix.lower() == '.csv':
        return True
    with zipfile.ZipFile(path) as archive:
        return any(PATIENT_NAME.fullmatch(Path(name).name) for name in archive.namelist())


def _client_id(name):
    match = PATIENT_NAME.fullmatch(Path(name).name)
    return f'Patient_{int(match.group(1))}' if match else Path(name).stem


@contextmanager
def _source(path):
    """Yield (client ID, filename) pairs and a common file opener."""
    path = Path(path)
    if path.is_dir() or path.suffix.lower() == '.csv':
        files = patient_csv_files(path) if path.is_dir() else [path]
        yield [(_client_id(p), p) for p in files], lambda p: p.open('rb')
    else:
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if PATIENT_NAME.fullmatch(Path(name).name)]
            yield [(_client_id(name), name) for name in names], archive.open


def _sort_key(entry):
    cid = entry[0]
    match = re.fullmatch(r'Patient_(\d+)', cid)
    return (0, int(match.group(1))) if match else (1, cid)


def load_patient_exports(path, hours=12, sample_minutes=5):
    """Return patient datasets and preprocessing audit.

    Five minutes is the confirmed interval for the supplied py-mgipsim export.

    Inputs are provisional dimensionless drive signals, not measured doses.
    Average within a five-minute interval and use as constant decoder drives.
    No additional absorption filter: export signal semantics are unknown.
    """
    if sample_minutes not in (1, 5):
        raise ValueError('sample_minutes must be 1 or 5')
    if hours < 1 or 24 % hours:
        raise ValueError('hours must divide 24')
    stride, steps = 5 // sample_minutes, hours * 12
    clients, audit = [], []
    with _source(path) as (names, open_file):
        if not names or len({cid for cid, _ in names}) != len(names):
            raise ValueError('Missing or duplicate patient CSV IDs')
        for cid, name in sorted(names, key=_sort_key):
            with open_file(name) as file:
                a = pd.read_csv(file, usecols=COLUMNS)[COLUMNS].to_numpy(dtype=float)
            if (not np.isfinite(a).all() or not np.array_equal(a[:, 0], np.arange(len(a)))
                    or (a[:, 2:] < 0).any()):
                raise ValueError(f'Invalid index or inputs in {name}')
            n = (len(a) - 1) // stride
            y = a[:n * stride + 1:stride, 1]
            drives = a[:n * stride, 2:].reshape(n, stride, 3).mean(axis=1) / INPUT_SCALE
            b1, b2 = int(n * .7), int(n * .85)
            splits, counts = [], {}
            for label, lo, hi in [('train', 0, b1), ('val', b1, b2), ('test', b2, n)]:
                starts = np.arange(lo, hi - steps + 1, steps, dtype=int)
                valid = np.array([np.all(a[s*stride:(s+steps)*stride+1, 1] > 0) for s in starts], dtype=bool)
                counts[label] = {'candidate_windows': len(starts), 'excluded_nonpositive': int((~valid).sum())}
                starts = starts[valid]
                if not len(starts):
                    raise ValueError(f'No valid {label} windows for {cid}; adjust --hours or review data')
                idx = starts[:, None] + np.arange(steps)
                inputs = np.concatenate(((y[idx][..., None] - 140) / 50, drives[idx]), axis=-1)
                splits.append({'u': inputs.astype(np.float32), 'rates': drives[idx].astype(np.float32),
                               'y0': y[starts].astype(np.float32), 'y': y[idx+1].astype(np.float32),
                               'start_min': starts * 5,
                               'signs': np.tile(SIGNS, (len(starts), 1)),
                               'reference': np.tile(REFERENCE, (len(starts), 1))})
            clients.append(Client(cid, *splits, len(a) * sample_minutes))
            audit.append({'id': cid, 'rows': len(a), 'sample_minutes': sample_minutes, 'nonpositive_glucose_rows': int((a[:, 1] <= 0).sum()), 'splits': counts})
    return clients, audit
