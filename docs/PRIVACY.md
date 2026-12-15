<!-- SPDX-License-Identifier: MIT -->

# Privacy model

## Accounting for a single patient

The protected unit is a client's entire dataset. Two datasets are adjacent if one client's longitudinal record is replaced, with the public roster of `m` clients unchanged.

Let `phi` denote the shared encoder and `d_j` the difference between client `j`'s fitted encoder and `phi`. In the noisy aggregation mode, each difference is clipped to L2 norm `C`, and the server applies the following update:

```text
phi_new = phi + (1/m) * sum_j clip_C(d_j) + N(0, (2*C*sigma/m)^2 * I)
```

Conditioned on the previous released encoders, fixed participation schedule and independent client randomness, replacing one patient's data changes only that client's clipped contribution. Its difference is bounded by `2*C`, giving sensitivity `2*C/m` for the mean. Assuming ideal independent Gaussian noise, the per-round zCDP parameter is `rho_t = 1/(2*sigma_t^2)`.

Across releases:

```text
rho_total = sum_t rho_t
epsilon(delta) = rho_total + 2 * sqrt(rho_total * ln(1/delta))
```

For the default run (`m=10`, `C=0.015`, `sigma=2`, four rounds), sensitivity is 0.003, noise standard deviation is 0.006, and total rho is 0.5. At delta = 1e-5, epsilon is approximately 5.2985.

The bound is the same for every participating client because participation and weighting are fixed. It does not conceal roster membership or measure the actual information inferred about a particular patient. Across repeated sessions, sum the rho values for that patient and convert using the chosen cumulative delta; the current receipt covers only one run.

## Assumptions

The calculation assumes an honest aggregator, a fixed public configuration and schedule, independent randomness, and no data-dependent control flow or additional disclosures. Practical floating-point Gaussian sampling and failure behavior have not been formally analyzed. System randomness is used by default; seeded noise is reserved for debugging.

Only the intended noisy global encoder releases fall under this calculation. Individual updates are visible to the aggregator. Raw records, patient priors and local optimizer state are not part of the aggregation interface, but all components run in the same process, without security isolation. Losses, reconstruction metrics, figures, baseline model weights and external archive hashes are also outside the accountant. There is no secure aggregation, attestation or end-to-end DP implementation. The complete demo is therefore restricted to synthetic data.

## Receipt checker

`cnn_privacy.receipt()` generates a `cnn-model-release-v1` JSON receipt from the declared configuration. `verify()` recalculates its fields and compares them with the supplied receipt. The CLI in `check_cnn.py` also checks the selected client's budget against an optional ceiling and rejects seeded noise.

The receipt is not derived from authenticated execution events. A changed epsilon value will fail the check, but a fabricated receipt with consistent settings and arithmetic can pass. Neither clipping nor noise generation is verified, and the checker cannot discover hidden releases or stop the server from publishing a model.

## Evidence to investigate

For the proposed verifier, the patient would retain a policy specifying the mechanism, allowed releases, privacy ceiling and delta before participation. Release evidence would link the policy and configuration to the round, model digest and accountant state. The verifier would check this evidence and accumulate the budget across sessions.

A signature authenticates the source of a statement; it does not establish that the statement is true. Evidence of correct computation or a complete release history requires an enforcement boundary or an independent witness that the patient can trust. The planned experiments will distinguish those assumptions from what is directly checked. Private records, individual updates and noise realizations should not form part of the public evidence.

See the [research plan](RESEARCH.md) for fault cases and the proposed evaluation.

## Reference

Bun, M. and Steinke, T. (2016). [Concentrated Differential Privacy: Simplifications, Extensions, and Lower Bounds](https://arxiv.org/abs/1605.02065).
