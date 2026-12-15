<!-- SPDX-License-Identifier: MIT -->

# Validation

## Baseline run

The archived example uses ten synthetic patients, four rounds, a clipping bound of 0.015, a noise multiplier of 2 and delta = 1e-5. It was generated with Python 3.13.5 and JAX 0.9.0.1.

| Mode | Test RMSE (mg/dL) | Test MAE (mg/dL) |
|---|---:|---:|
| FedAvg | 14.15 | 11.74 |
| Clipped/noisy aggregation | 56.28 | 49.57 |

The noisy run has conditional epsilon = 5.2985. Its reconstruction error is almost four times that of FedAvg. Since the two methods differ in clipping, noise and weighting, this run cannot isolate the effect of any one change. It also provides no estimate of variation across runs. The metrics are reconstruction errors on held-out segments of known synthetic patients, not forecasting performance or clinical validation.

The original configuration and per-patient metrics are in [`examples/report.json`](../examples/report.json); the associated calculation is in [`examples/privacy_receipt.json`](../examples/privacy_receipt.json).

## Recorded software checks

Previous validation records report the following checks on Python 3.13.5 / JAX 0.9.0.1:

- All 14 unit tests passed, including component-interface tests.
- A seeded comparison against the earlier v0.3 implementation matched parameter arrays and objectives for two synthetic clients and two rounds, in all four training modes.
- One-round CLI tests completed on the built-in fixture and a separately authorized simulator archive. The latter's data and outputs are not included.
- The built-in ten-client, one-round smoke test produced all seven expected files and its receipt passed the arithmetic checker at conditional epsilon = 2.5243 (ceiling 10). The archived four-round receipt also passed.

These are recorded software checks, not independent evidence of honest aggregation. A fresh dependency installation, Windows run and hosted CI run have not been independently confirmed here.

## py-mgipsim integration checks

The revised repository was tested on Python 3.13.5 / JAX 0.9.0.1 in an existing CPU environment. All 16 unit tests passed (the original 14 plus two adapter/profile tests). A one-round run of both FedAvg and clipped/noisy aggregation completed with all 20 clients from the supplied py-mgipsim archive, using the default five-minute spacing. The generated receipt passed the arithmetic checker for `Patient_0`. The independent ten-client fixture also completed both modes and its receipt passed. External data and derived plots, checkpoints and reports are not bundled. The original fixture example remains unchanged.

This was a smoke test, not a four-round benchmark, clinical validation, clean dependency installation or hosted CI run.

## Reproduction

```bash
bash run_demo.sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/health-twin-check-cnn results/demo/privacy_receipt.json --client fixture-01 --max-epsilon 10
```

Runtime dependency versions are pinned; the build environment is not fully locked. Exact noisy outputs vary with system randomness. Seeded noise can support numerical regression tests but does not provide a privacy guarantee.

The next validation steps are repeated runs, independent accounting checks, fault injection and targeted inference experiments. Their design is described in the [research plan](RESEARCH.md).
