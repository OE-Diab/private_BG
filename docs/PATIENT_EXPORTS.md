<!-- SPDX-License-Identifier: MIT -->

# py-mgipsim patient exports

## Quick start

```bash
bash run_demo.sh --data patient_exports.zip --rounds 1 --out results/py-mgipsim-smoke
```

The supplied synthetic [py-mgipsim](https://github.com/illinoistech-itm/py-mgipsim) export contains 20 `Patient_N.csv` files, each with 8,640 indexed rows. The confirmed sample spacing is five minutes (30 days of samples, 8,639 observed intervals). The archive stores row indices rather than timestamps. Five minutes is the default; `--sample-minutes 1` is available for other exports only if their interval is known. The ZIP is read without extracting files.

## Adapter contract

`patient_exports.load_patient_exports()` returns patient dataset records and a preprocessing audit. Each patient is one client. Each default 12-hour window contains 144 intervals with four encoder channels:

| CSV column | Input |
|---|---|
| `glucose (mgdl)` | Observed glucose |
| `uFastCarbs ()` | Fast carbohydrate drive |
| `uSlowCarbs ()` | Slow carbohydrate drive |
| `uInsulin ()` | Combined insulin drive |

Heart rate and energy expenditure are unused. The CSV headers do not specify physical units for the drive signals; fixed divisors 10, 10, 100 are engineering scales only. Glucose is normalized as `(glucose - 140) / 50` for the encoder; targets remain in mg/dL. The decoder uses two positive carbohydrate gains and one negative insulin gain. No additional absorption filter is used because the exact input semantics are not established. The model is a reduced-order surrogate, not py-mgipsim itself.

The chronological interval splits are 70% train, 15% validation, 15% test (rounded to integer intervals). Nonoverlapping windows are extracted within each split, with incomplete windows discarded. A window is excluded if any original glucose observation in it, including either endpoint, is nonpositive. This is a conservative demo policy, not validated cleaning; it may bias results against low-glucose episodes. No values are clipped or imputed. Each patient must retain at least one valid window per split. Boundary observations may be shared as an initial condition, but target intervals do not overlap.

The report records the archive SHA-256, effective sample spacing, profile, parameter names and per-patient candidate/excluded window counts. Encoder checkpoints must be interpreted using their corresponding profile. The federated client, server and aggregation APIs are unchanged.

## Remaining limitations

Input units and exact signal semantics remain unverified. The reason for nonpositive glucose values has not been established. The full demo exports non-private patient diagnostics; use synthetic data only. External data and derived results are not bundled because redistribution permission has not been established. The default no-data command still generates the independent artificial fixture for public reproduction; legacy DMSS.R loading remains available for compatibility.
