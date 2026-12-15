<!-- SPDX-License-Identifier: MIT -->

# Privacy-Preserving Federated Digital Twins for Type 1 Diabetes

This project uses a federated glucose reconstruction model to study patient-level privacy. The model learns a shared encoder from glucose, meal and insulin time series while maintaining a separate set of local parameters for each patient.

The repository currently contains a small JAX implementation, a synthetic dataset generator and two aggregation methods: standard FedAvg and uniform averaging with update clipping and Gaussian noise. The latter produces a privacy receipt that can be checked independently for numerical consistency.

The next step is to investigate how a patient could verify the privacy budget associated with their participation, including whether the declared aggregation and release policy was followed. The current receipt does not provide that assurance.

## Getting started

On Linux or macOS with Python 3.12 or 3.13, run:

```bash
bash run_demo.sh
```

The script installs the dependencies in `.venv` and runs four training rounds on ten synthetic patients. It runs on CPU and does not require an external dataset. Results are saved in `results/demo/`.

For installation on other platforms, shorter runs and the receipt checker, see [Start here](docs/START_HERE.md).

### Run with py-mgipsim patient exports

The primary external dataset is a synthetic [py-mgipsim](https://github.com/illinoistech-itm/py-mgipsim) export with 20 patients sampled every five minutes. Place the separately obtained ZIP in the repository root (or pass an absolute path):

```bash
bash run_demo.sh --data patient_exports.zip --out results/py-mgipsim
```

The archive is read directly; `Patient_N.csv` entries become individual federated clients. The loader uses glucose, fast carbohydrates, slow carbohydrates and one insulin input. It records excluded nonpositive-glucose windows and data provenance in `report.json`. Input units remain unverified; the decoder uses normalized drives, not physical insulin doses. See [Dataset adapter](docs/PATIENT_EXPORTS.md).

## Initial results

One four-round run on the synthetic fixture gave the following held-out reconstruction errors:

| Aggregation | RMSE (mg/dL) | MAE (mg/dL) |
|---|---:|---:|
| FedAvg | 14.15 | 11.74 |
| Clipped + Gaussian noise | 56.28 | 49.57 |

The noisy encoder has a conditional privacy bound of epsilon = 5.2985 at delta = 1e-5. The deterioration in reconstruction is substantial. Further experiments are needed to separate the effects of clipping and noise and to determine whether there is a useful range of privacy settings.

The [example outputs](examples/README.md) include the receipt, training curves and reconstructed trajectories from this run.

## Documentation

- [Start here](docs/START_HERE.md) — installation and running experiments
- [Research plan](docs/RESEARCH.md) — questions, experimental design and proposed schedule
- [Privacy](docs/PRIVACY.md) — accounting, threat model and limits of verification
- [Dataset adapter](docs/PATIENT_EXPORTS.md) — py-mgipsim format, preprocessing and assumptions
- [Model](docs/MODEL.md) — mathematical description of the glucose model
- [Validation](docs/VALIDATION.md) — tests and interpretation of the results

## AI disclosure

OpenAI's GPT-6.2 (ChatGPT) was used to assist with code development, code review, and project documentation. The authors take responsibility for the scientific methodology, implementation, and interpretation of the results.

## Scope

The current implementation is a single-process simulation. Its privacy calculation applies only to the intended noisy global encoder releases, assuming the aggregation mechanism is executed as specified. The full demo also exports non-private diagnostic information. **Use synthetic data only.** The model reconstructs observed glucose segments; it is not a clinical forecasting tool.

The research plan is intended for the [2026/27 Verifiable privacy for digital health twins call](https://opening.science/apply/health-twin-privacy-2026/), under Aggregation.

## License

- **Source code:** Licensed under the [MIT License](LICENSE).
- **Dataset:** The synthetic datasets contained in the `data/` directory
  are licensed under the [Creative Commons Attribution 4.0 International
  License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

The synthetic datasets were generated using
[py-mgipsim](https://github.com/illinoistech-itm/py-mgipsim),
an open-source physiological simulator of type 1 diabetes.
