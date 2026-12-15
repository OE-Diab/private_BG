<!-- SPDX-License-Identifier: MIT -->

# Research plan

**Call:** [Verifiable privacy for digital health twins 2026/27](https://opening.science/apply/health-twin-privacy-2026/), Aggregation.

## Motivation

In the current glucose twin, a patient contributes to the training of a shared encoder without sending raw glucose records to the aggregation interface. This alone does not protect the patient: individual model updates may contain information about their underlying records, and repeated model releases can increase privacy loss.

Clipping updates and adding Gaussian noise gives a way to calculate a patient-level privacy bound. The existing receipt checker can confirm this calculation, but it has no way of knowing whether the aggregator actually used the declared settings. For example, a server could omit noise and still produce a numerically correct receipt. This is the problem the proposed research addresses.

The glucose model is useful here because the data are longitudinal, the protected unit is a whole patient record, and the effect of noisy aggregation can be measured directly in terms of reconstruction error.

## Research question and hypothesis

Can a patient independently check their cumulative privacy budget and detect deviations from a declared federated aggregation protocol without accessing other patients' data?

The hypothesis is that binding the accounting to independently checkable release evidence will detect more protocol violations than checking a self-reported receipt alone, under an explicitly defined trust model. A second question is how much reconstruction utility can be retained at a given privacy budget.

The project will first review related work on privacy accounting, verifiable aggregation, transparency logs and withdrawal to establish where a new contribution is possible. There is no assumption that a signed log by itself proves correct execution.

## Experiment

Use the existing synthetic glucose workload with a fixed public roster. A neighboring dataset replaces one client's entire longitudinal record. The model recipient sees the authorized noisy encoder releases; a separate adversarial experiment considers an operator who deviates from the protocol. The exact observable releases, adversary capabilities, seeds, neighboring records and evaluation criteria will be specified before the experiment.

Compare three configurations using the same model, data and training schedule:

1. Standard FedAvg, as a reference for reconstruction and inference attacks.
2. Clipped/noisy aggregation with the existing arithmetic-only checker.
3. The same noisy aggregation with a patient-side verifier and an independently enforced or witnessed release mechanism.

For the third configuration, start with a controlled execution harness. Attach a policy identifier, roster commitment, code and configuration identity, round number, release digest and accountant state to each release. Investigate whether a reference monitor or, if feasible, an attestation mechanism can provide evidence of execution. The patient should be able to retain checkpoints and check the evidence without receiving individual updates or noise seeds.

Generate honest and deliberately faulty traces: inconsistent receipts, internally consistent fabricated receipts, altered clipping or noise settings, replayed or reordered events, missing or extra observable releases, and continued releases after budget exhaustion. Include compromised monitors and hidden releases as negative controls. The verifier may be unable to detect these without an additional trust assumption.

Before participation, calculate the expected budget against a patient-selected ceiling. Across sessions, compose rho for the same individual and convert at a fixed cumulative delta. Test restarts, aborts and exhaustion of the budget. A rejected policy must actually prevent release within the harness, not merely display a warning.

### Measurements

Measure detection and false rejection rates separately for each observable fault, with confidence intervals from independent traces. Compare the composed accountant against an independent numerical implementation.

Run targeted inference experiments on synthetic alternatives for an individual patient's record. Measure attack advantage or AUC, and repeat training with several clipping bounds, noise multipliers and round counts. Report per-patient and pooled RMSE and MAE, including their distributions across runs, as well as verification overhead and evidence size. An unsuccessful attack does not establish differential privacy.

The initial design targets are 95% detection of observable injected faults and no more than 5% false rejection. For utility, a provisional target is median patient RMSE within 25% of FedAvg at epsilon <= 6 (delta = 1e-5). These are working thresholds to review before preregistration, not established clinical or privacy standards. The current example is well outside the utility target. If no settings meet it, report the measured frontier rather than selecting a favorable run.

### Withdrawal

As a smaller follow-up experiment, remove a patient from future training rounds and record the roster change. Compare a model retrained without that patient against an independently reproduced reference on the synthetic fixture. This tests future exclusion and evidence for a replacement model; it does not demonstrate erasure of previously released models or reverse accumulated privacy loss.

## Proposed schedule

Nine months, tentatively February to October 2027:

| Months | Work |
|---|---|
| 1–2 | Literature review, threat model, baseline and preregistration |
| 3–4 | Patient-side policy, ledger and release verifier |
| 5–6 | Fault injection, cumulative accounting and withdrawal tests |
| 7–8 | Targeted inference and reconstruction experiments |
| 9 | Reproduction, research report and archived release |

The expected outputs are a verifier prototype, reproducible synthetic benchmarks, an adversarial test suite and a report describing the results and limitations. Code and research outputs should be released openly after checking publication rights and licenses. No real patient records or clinical deployment are needed.
