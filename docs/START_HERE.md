<!-- SPDX-License-Identifier: MIT -->

# Start here

## Installation and first run

Use Python 3.12 or 3.13. On Linux and macOS, the run script creates a virtual environment and installs the pinned runtime dependencies. An internet connection is needed for installation.

From the repository root:

```bash
bash run_demo.sh
```

This runs FedAvg and clipped/noisy aggregation on the built-in synthetic dataset. For a shorter test, use a separate output directory:

```bash
bash run_demo.sh --rounds 1 --out results/smoke
```

Alternatively, create and activate a virtual environment manually (on Windows, activate it using the command appropriate for your shell), then run:

```bash
python -m pip install -r requirements-demo.txt -e '.[dmss]'
health-twin-dmss --out results/demo
```

## Use the py-mgipsim dataset

Put the synthetic `patient_exports.zip` in the repository root. Start a one-round smoke test:

```bash
bash run_demo.sh --data patient_exports.zip --rounds 1 --out results/py-mgipsim-smoke
```

Omit `--rounds 1` for the default four rounds. The five-minute sampling interval is the default for this format; no extraction or py-mgipsim installation is required. After manual installation, the equivalent command is:

```bash
health-twin-dmss --data patient_exports.zip --rounds 1 --out results/py-mgipsim-smoke
```

For the external dataset, check a patient receipt using `--client Patient_0` rather than `fixture-01`:

```bash
.venv/bin/health-twin-check-cnn results/py-mgipsim-smoke/privacy_receipt.json --client Patient_0 --max-epsilon 10
```

See [Patient exports](PATIENT_EXPORTS.md) for the input profile and exclusions.

## Inspect the results

Look in `results/demo/` (or the directory passed to `--out`).

| Output | Contents |
|---|---|
| `report.json` | Run configuration, training losses and reconstruction metrics |
| `privacy_receipt.json` | Declared privacy budget for each client |
| `federated_encoder.npz`, `private_encoder.npz` | Final shared encoder weights |
| `training.png` | Training objectives |
| `trajectories.png` | Observed and reconstructed glucose curves |
| `privacy_budget.png` | Calculated privacy budget by round |

Use the checker from the activated environment, or invoke it directly on Linux/macOS:

```bash
.venv/bin/health-twin-check-cnn results/demo/privacy_receipt.json --client fixture-01 --max-epsilon 10
```

The checker recalculates the budget from the receipt. A successful check does not establish that clipping and noise were applied. The ceiling of 10 is just an example, not a medical privacy recommendation.

## Try another configuration

After installation, run `health-twin-dmss --help` for the available options. For example, vary clipping and noise while keeping the other defaults:

```bash
health-twin-dmss --clip 0.03 --sigma 2 --out results/clip_test
health-twin-dmss --clip 0.015 --sigma 4 --out results/noise_test
```

Use `--modes centralized` or `--modes local` for additional controls. The default noise source is system randomness, so the noisy results will vary. `--noise-source seeded` is useful for debugging only; the receipt checker rejects it.

Run the unit tests from the activated environment:

```bash
python -m unittest discover -s tests -v
```

The optional `--data` argument detects py-mgipsim `Patient_N.csv` exports and also supports legacy DMSS.R archives. Neither is required for the built-in fixture. Do not distribute external archives or their derived outputs without permission.

Only use synthetic data with this demo. For the assumptions behind the budget calculation, read [Privacy](PRIVACY.md). For the next experiments, see the [research plan](RESEARCH.md).
