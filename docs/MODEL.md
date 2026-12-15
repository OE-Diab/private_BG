<!-- SPDX-License-Identifier: MIT -->

# Glucose reconstruction model

The model provides a longitudinal reconstruction task for comparing aggregation methods. It combines a variational CNN with a differentiable, reduced-order glucose model. It does not implement the internal py-mgipsim or DMSS.R simulator equations.

## Input and encoder

For the built-in fixture and legacy DMSS.R profile, the time step is five minutes (`h = 5/60` hours). Each segment contains normalized observed glucose at the left endpoints and the corresponding carbohydrate, bolus and basal insulin doses. The default segment length is 12 hours. The first 48 hours of each record are discarded as burn-in; the remaining windows are split chronologically into training, validation and test sets.

The CNN uses two convolutional layers, mean/max pooling and a linear output layer. For segment `i` of patient `j`, it estimates a diagonal Gaussian in log-parameter space:

```text
(mu_ij, sd_ij) = E_phi(u_ij)
z_ij(s) = mu_ij + sd_ij * epsilon_s,  epsilon_s ~ N(0,I)
p_ij(s) = exp(z_ij(s))
```

The five positive model parameters and their reference values are:

| Parameter | Reference |
|---|---:|
| Equilibrium glucose (mg/dL) | 150 |
| Glucose relaxation time (h) | 4 |
| Carbohydrate gain (mg/dL per 10 g) | 14 |
| Bolus gain (mg/dL per 10,000 pmol) | 25 |
| Basal gain (mg/dL per 100,000 pmol) | 100 |

Log means are constrained to log(reference) +/- 1.5 and standard deviations to (0.025, 0.5). These reference values and bounds are engineering choices for the prototype, not independently validated physiological estimates. The patient-specific Gaussian uses the same parameterization.

## Glucose dynamics

Preprocess the three input channels with two serial absorption pools. For the external minute-resolution synthetic archive, integrate raw rates over the five-minute interval and scale the resulting doses to the units above. The built-in fixture generates doses directly in those units.

For each input channel, with dose `d_t` and fixed absorption time constant `tau_abs`, update the pools as follows:

```text
a = exp(-h / tau_abs)
X <- X + d_t
q = (1-a)*X; X <- X-q
Z <- Z+q
out = (1-a)*Z; Z <- Z-out
r_t = out/h
```

The absorption time constants for carbohydrate, bolus and basal insulin are 0.55, 0.8 and 9 hours. Both pools start at zero at the beginning of the record. Preprocessing is causal and independent of the trainable parameters.

The differential equation and its exact update for piecewise constant absorption rates are:

```text
dG/dt = (G_eq - G)/tau_G + k_m*r_m - k_b*r_b - k_l*r_l
A = exp(-h/tau_G)
G[t+1] = G_eq + (G[t]-G_eq)*A + tau_G*(1-A)*(k_m*r_m-k_b*r_b-k_l*r_l)
```

JAX `scan` and `vmap` are used for differentiating through the dynamics and Monte Carlo samples. The initial glucose value is observed. No hidden simulator state is needed. The surrogate does not explicitly model circadian variation, exercise, renal excretion, endogenous insulin or rescue carbohydrates. Parameter identifiability and physiological accuracy have not been established.

## py-mgipsim decoder profile

The py-mgipsim adapter uses the same encoder architecture and lognormal parameterization, but the input channels are glucose, fast carbohydrates, slow carbohydrates and combined insulin. The decoder uses signs (+, +, -), with reference parameters (100, 4, 10, 10, 30) for equilibrium glucose, relaxation time, fast carbohydrate gain, slow carbohydrate gain and insulin gain. Carbohydrate and insulin signals are divided by fixed numerical constants (10, 10, 100). These are engineering scales, not physical unit conversions. The normalized drives enter the reduced-order dynamics directly, without additional absorption filtering. The same positive parameter constraints, Gaussian likelihood and patient-specific KL objective apply. For windowing and units see [Patient exports](PATIENT_EXPORTS.md). The preceding dose and absorption definitions apply only to the fixture and legacy DMSS.R profile.

## Training objective

Each patient has a trainable Gaussian prior `q_j = N(mu_j, diag(sd_j**2))`. The objective for a segment combines the expected negative log likelihood with the KL divergence from this prior:

```text
NLL_s = sum_t [0.5*((y_t-yhat_t(s))/20)**2 + log(20*sqrt(2*pi))]
KL = sum_d [log(sd_j/sd_ij) + (sd_ij**2+(mu_ij-mu_j)**2)/(2*sd_j**2) - 0.5]
loss_ij = mean_s NLL_s + KL
```

The observation likelihood assumes independent Gaussian residuals with standard deviation 20 mg/dL. The loss is averaged over segments without additional KL weighting. The jointly fitted prior acts as empirical-Bayes-style regularization, rather than a validated estimate of patient physiology.

## Federation

Each round begins from a shared encoder. Clients optimize their encoder and prior; encoder Adam state resets each round, while local prior optimizer state persists. Standard FedAvg computes `phi = sum_j n_j*phi_j/sum_j n_j`, where `n_j` is the number of training segments. The noisy mode uses uniform averaging of clipped encoder differences, as described in [Privacy](PRIVACY.md).

The prior influences the encoder through the KL term during training; it is not a direct input to the decoder. Adaptation to a previously unseen patient is not implemented. Because the encoder receives observed glucose within the input window, the held-out task is retrospective reconstruction, not prospective forecasting.
