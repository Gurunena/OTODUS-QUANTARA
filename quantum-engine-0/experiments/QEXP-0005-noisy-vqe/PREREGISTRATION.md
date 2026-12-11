# QEXP-0005 — Pre-registration

**Written before the sweep was run.** Committed in the same commit as the
results, so the predictions below cannot have been edited to match them. What
had and had not already been measured when this was written is stated
explicitly in the last section, because some of it had.

**This experiment uses a SIMULATED, synthetic noise model with illustrative
error rates. It is not a calibrated model of any real device.** No
quantum-advantage or hardware-performance claim is made or implied.

## Hypothesis

> Noise adds a systematic energy bias that more shots cannot remove, so the
> noisy-optimised error has a floor above the QEXP-0004 noise-free floor, and
> the floor grows with the error rate.

## Mechanism, stated before testing

### Depolarising noise

A depolarising channel contracts the state toward the maximally mixed state.
If the net effect of all gate channels is approximated as a single global
contraction of strength ε,

```
rho  ->  (1 - eps) |psi><psi|  +  eps * I / 2^n
```

then because every non-identity Pauli is traceless,

```
E_noisy(theta)  ~=  (1 - eps) E(theta)  +  eps * Tr(H) / 2^n
                 =  (1 - eps) E(theta)  +  eps * c_I
```

where `c_I` is the Hamiltonian's identity coefficient. For H2/STO-3G in the
Jordan-Wigner mapping `c_I = Tr(H)/16 = -0.090476 Ha`, which is far **above**
`E0 = -1.137306 Ha`.

**Prediction D1.** The depolarising bias is *positive* — the reported energy
is too high, never too low — with magnitude about `eps * 1.0468 Ha`. It is
systematic, so averaging more shots cannot reduce it.

**Prediction D2.** The bias grows monotonically with `p2`.

**Prediction D3 (the sharp one).** That affine map has the same minimiser as
`E(theta)`, because `(1 - eps)` and `eps * c_I` do not depend on `theta`. So
the *parameters* a noisy optimisation finds should still be good: the exact
noise-free energy evaluated at the noisy-optimised parameters should stay near
the QEXP-0004 floor (order 1e-4 Ha), two to three orders of magnitude better
than the energy the run itself reports. **This is falsifiable:** if the exact
energy at the final parameters degrades as badly as the reported bias, D3 is
wrong.

### Readout error

A symmetric independent bit flip with probability `r`, applied after the
measurement-basis rotation, multiplies the expectation of a weight-`k` Pauli
string by `(1 - 2r)^k` and leaves the identity term untouched.

**Prediction R1.** The readout bias is also positive, for the same reason —
shrinking the correlated terms moves the energy toward the identity-only
value `c_I` — and grows monotonically with `r`.

**Prediction R2.** Unlike depolarising, this is *not* a uniform contraction:
weight-1, weight-2 and weight-4 terms are scaled by different factors
(`0.980`, `0.960`, `0.922` at `r = 0.01`). The minimiser therefore shifts.
Expect the exact energy at readout-optimised parameters to degrade *more*
than at depolarising-optimised parameters of comparable reported bias.

### Contrast between the two

Depolarising destroys information irreversibly: the contraction is not
invertible by post-processing. Readout error is a *classical* channel on
outcomes, exactly described by a known linear map, so inverting that map
removes it exactly in the infinite-shot limit. **Prediction M1:** readout
mitigation removes the readout bias to machine precision and does nothing
whatsoever for depolarising bias.

**Prediction M2.** Zero-noise extrapolation by gate folding assumes the
energy is polynomial in the noise scale. At small `p2` it should remove most
of the depolarising bias; at large `p2` the dependence saturates toward `c_I`
rather than continuing polynomially, so Richardson extrapolation should
overshoot and may be *worse* than no mitigation. Folding does not scale
readout error at all — readout is applied once per circuit regardless of
depth — so ZNE should not reduce readout bias.

## Prediction for the cost curve (experiment C)

Every non-zero noise setting in the grid has a bias far exceeding chemical
accuracy (1.6e-3 Ha). A biased estimator cannot be brought within 1.6e-3 of
`E0` by spending more shots, because shots reduce variance and not bias.

**Prediction C1.** Measured by the noisy *reported* energy, no non-zero noise
setting ever crosses 1.6e-3 Ha, at any shot budget. Only the noiseless
setting crosses. The expected finding is therefore **not** that noise makes
chemical accuracy more expensive, but that it makes it unreachable — the cost
curve has no finite value to report, and that is the result.

**Prediction C2.** Measured instead by the exact energy at the final
parameters, crossings should still happen for the depolarising settings, by
D3.

## Pre-registered design and budgets

| Item | Value |
|---|---|
| Ansatz | tied-amplitude UCCSD only (2 parameters), from QEXP-0004 |
| Optimisers | SPSA and Adam with parameter-shift gradients |
| Seeds | 20 per setting per optimiser |
| SPSA iterations | 300 |
| Adam iterations | 40 |
| Shots per energy evaluation | 10,000 (1,000 as a second arm only if time allows) |
| Noise grid | p2 ∈ {0, 1e-3, 5e-3, 1e-2} with p1 = p2/10; r ∈ {0, 1e-2, 5e-2}; each varied separately; plus one combined point |

The iteration budgets are fixed here and not tuned afterwards. They were
chosen from a pilot run at the combined noise setting, which showed SPSA still
descending at iteration 150 (so 300 is kept, as in QEXP-0004) and Adam
reaching its plateau by iteration ~18 while oscillating (so 40 gives margin).

## Wall-time estimate

The brief requires an estimate first, and notes that the QEXP-0004 estimate
ran 2.4x long. Measured on this machine: one noisy energy evaluation costs
about 15 ms through the numpy density-matrix path. The design above is
1,120 evaluations per seed-pair and 140 seed-pairs, giving **about 0.65 h**.

The dominant risk is not the model but machine load: the same measurement was
observed at 30 ms and at 300 ms on this 7.7 GB machine depending on what else
was running, a 10x swing. A 3x slowdown still lands inside the 2 h budget; a
10x one would not. Results are therefore written incrementally, so a stop
leaves a complete dataset rather than nothing.

## What had already been measured when this was written

Honesty requires separating prediction from observation.

**Already observed** during implementation validation, before the sweep:

* the noiseless analytic energy agrees with QEXP-0003/0004 to 5.6e-16;
* the analytic biases at the exact optimum: `p2 = 1e-3` → +5.060e-02 Ha,
  `p2 = 5e-3` → +2.293e-01, `p2 = 1e-2` → +4.078e-01, `r = 0.01` → +2.746e-02,
  `r = 0.05` → +1.339e-01 — all positive, as D1 and R1 predict, and
  monotone, as D2 and R2 predict;
* readout mitigation removing the readout bias to -2.2e-16, as M1 predicts;
* density matrices Hermitian with unit trace to 4.4e-16.

So D1, D2, R1 and M1 were **confirmed before** this was written, and are
recorded here as mechanism rather than as open predictions. Experiment A in
the report is the systematic version of those probes.

**Not yet run, genuinely open** at the time of writing: all of experiment B
(optimisation under noise), experiment C (the cost curve), the ZNE half of
experiment D, and predictions **D3, R2, M2, C1 and C2**. Those are the
predictions this pre-registration exists to pin down.
