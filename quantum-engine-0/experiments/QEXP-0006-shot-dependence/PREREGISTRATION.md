# QEXP-0006 — Pre-registration

**Project:** OTODUS QUANTARA
**Engine:** quantum-engine-0
**Title:** Shot-count dependence of the noisy-VQE ceiling for H2
**Written:** before the sweep, and committed with the results so it cannot
have been edited to match them.

## Scope, stated first

**This is a SIMULATED, synthetic noise model with illustrative error rates.
It is not a calibrated model of any real device.** No hardware-performance
claim and no quantum-advantage claim is made anywhere in this experiment.
The H2/STO-3G Hamiltonian is a 16x16 matrix that QEXP-0001 diagonalised
exactly; nothing here is a statement about what any processor would do.

## What this experiment exists to settle

QEXP-0005 found that noisy VQE still recovers good *parameters* over most of
its grid even though the energies it *reports* are biased far beyond chemical
accuracy, and that this breaks down at `p2 = 1e-2`. It offered a mechanism for
the breakdown:

> A depolarising channel acts on the energy as `E_noisy ≈ (1 - ε)E(θ) + ε c_I`.
> That is an affine map with θ-independent coefficients, so it has the *same
> minimiser*. What it does change is the energy **contrast** between nearby
> parameter points, which it multiplies by `(1 - ε)`. At a fixed shot budget
> the shot noise does not shrink with it, so the optimiser's effective
> resolution degrades. The ceiling is a resolution problem, not a landscape
> problem.

QEXP-0005 could not test that, because the brief fixed one shot count and the
optional second arm was gated off by the time budget. The mechanism makes a
sharp, falsifiable prediction, and this experiment exists to test it:

**If the ceiling is a resolution problem, it must move with the shot budget.**

It also makes a *contrasting* prediction for readout error, which QEXP-0005
showed damages parameters through a different route — `(1 - 2r)^k` scales each
weight-`k` Pauli string differently, which reweights the Hamiltonian's
coefficients and genuinely **moves the minimiser**. A moved minimum does not
come back with more shots. More shots simply locate the *wrong* minimum more
precisely.

So the two channels should separate again, and this time on the shot axis.

## The sharp version: a predicted numerical floor

Both predictions can be made quantitative rather than directional, which is
how this experiment avoids grading itself on a vague "better".

For each noise setting, define the **analytic noisy optimum** `θ*_noisy`: the
minimiser of the noisy energy evaluated with *no sampling at all* (exact
density-matrix expectation, infinite-shot limit). An optimiser given an
unlimited shot budget converges there, not to the noise-free optimum `θ*`.

That gives a predicted asymptotic floor for every setting, computed before any
optimisation is run:

```
floor(setting) = E_exact(θ*_noisy(setting)) - E0
```

where `E_exact` is the *noise-free* energy. This is what "the parameters are
still good" must converge to as shots go to infinity.

**Prediction A1.** For pure depolarising settings the affine-map argument says
`θ*_noisy = θ*` exactly, so `floor ≈ 0` (limited only by the optimiser
tolerance, target `< 1e-8` Ha). *Falsified if* the depolarising floor exceeds
1e-6 Ha, which would mean the channel is not acting as a uniform contraction
and the whole D3 explanation in QEXP-0005 is wrong.

**Prediction A2.** For readout settings `θ*_noisy ≠ θ*`, giving a floor
strictly above zero. *Falsified if* the readout floor is below 1e-6 Ha, which
would mean readout error does not move the minimiser and the QEXP-0005 R2
result was an artifact of finite sampling rather than a property of the
channel.

## Main predictions

**Prediction S1 (the one this experiment is for).** Under pure depolarising
noise, parameter quality improves monotonically with the shot budget. Measured
by the mean exact `|ΔE|` at the final parameters, and by the mean parameter
distance `‖θ_final - θ*‖`:

```
quality(1,000)  worse than  quality(10,000)  worse than  quality(100,000)
```

at `p2 = 1e-2`, the setting where QEXP-0005 found the ceiling.

*Falsified if* the 100,000-shot cells are not better than the 10,000-shot
cells at `p2 = 1e-2` by more than the seed-to-seed spread, or if the
1,000-shot cells are not worse. Either outcome would mean the ceiling is not
a resolution effect, and the QEXP-0005 explanation would have to be withdrawn
rather than qualified.

**Prediction S2.** Under pure readout noise, parameter quality is **flat** in
the shot budget once shots are sufficient to resolve the shifted minimum. The
exact error should approach the `floor` of prediction A2 and stop, rather than
continuing to improve.

*Falsified if* readout cells improve with shots by a factor comparable to the
depolarising cells, or if the readout exact error falls materially below the
predicted floor — the latter would mean the floor calculation is wrong.

**Prediction S3.** The distance to the *noisy* optimum, `‖θ_final - θ*_noisy‖`,
shrinks with shots for **every** setting including readout. This is the
control that distinguishes "the optimiser is failing" from "the optimiser is
succeeding at the wrong problem". Readout cells should converge well — just to
the wrong place.

*Falsified if* readout cells do not approach their own noisy optimum as shots
grow, which would mean readout noise degrades optimisation as well as moving
the target.

**Prediction S4.** The combined setting shows both effects: a non-zero floor
inherited from its readout component, approached as shots grow, with the
depolarising component controlling how fast it gets there.

*Falsified if* the combined floor is not close to the pure-readout floor of
the same `r`, or if it shows no shot dependence at all.

## What would make the whole experiment uninformative

If 1,000-shot runs fail so badly that they do not converge at all, the
comparison degenerates into "broken vs working" rather than a resolution
gradient. This is recorded as a risk rather than a prediction. QEXP-0004
measured usable optimisation at 1,000 shots in the noise-free case, so the
expectation is that it is degraded but functional.

## Design, fixed in advance

| Item | Value |
|---|---|
| Noise grid | `noiseless`, `p2=0.005`, `p2=0.01`, `r=0.05`, `p2=5e-3, r=2e-2` |
| Shot counts | 1,000 / 10,000 / 100,000 |
| Seeds | 10 per cell: 42, 7, 21, 123, 2024, 1, 2, 3, 5, 8 |
| Optimisers | SPSA (300 iterations), Adam + parameter-shift (40 iterations) |
| Ansatz | tied-amplitude UCCSD, 2 free parameters |
| Cells | 5 settings x 2 optimisers x 3 shot counts = 30 |
| Runs | 300 |

The grid, the shot counts, the seeds and the iteration budgets are all fixed
here and are not to be tuned after seeing results. The seeds are the first ten
of the QEXP-0005 seed list, deliberately, so that the 10,000-shot cells are
*the same runs* rather than merely comparable ones.

The combined point is `p2=5e-3, r=2e-2`, identical to the QEXP-0005 combined
point, for the same reuse reason.

### Reuse of QEXP-0005

The 10,000-shot arm of this grid was already run in QEXP-0005, with the same
ansatz, optimisers, iteration budgets, monitor interval, estimator and seeds.
Those runs are **reused rather than repeated**. The report names exactly which
cells are reused and which are new.

Reuse is only legitimate if it is verified, so one reused cell is re-run from
scratch and required to reproduce the stored result **bitwise**. If it does
not, the reuse is abandoned and the whole 10,000-shot arm is re-run. This is
recorded as a check, pass or fail.

## Measured wall time, estimated before running

A timing probe measured, on this machine under its current load:

| Quantity | Measurement |
|---|---|
| Density matrix evolution alone | 30.1 ms |
| Full energy evaluation @ 1,000 shots | 36.6 ms |
| Full energy evaluation @ 10,000 shots | 46.7 ms |
| Full energy evaluation @ 100,000 shots | 46.8 ms |

The important and slightly counter-intuitive fact: **100,000 shots costs the
same as 10,000**. Sampling is a multinomial draw over 5 measurement groups,
whose cost depends on the number of outcomes and not on the number of trials,
and the density-matrix evolution that dominates the total is independent of
shots entirely. The expensive arm is therefore free, and only the 1,000-shot
arm is cheaper.

With the 10,000-shot arm reused, the work is 20 new cells (1,000 and 100,000
shots) plus one verification cell:

```
100 runs @ 1,000 shots   x ~590 evaluations x 36.6 ms  =  2,159 s
100 runs @ 100,000 shots x ~590 evaluations x 46.8 ms  =  2,761 s
 10 runs @ 10,000 shots  (verification cell)           =    276 s
                                                 total ≈  5,196 s ≈ 1.44 h
```

**Estimate: about 1.4 h, against a 2 h budget.**

Stated risk, from experience rather than theory: QEXP-0005 estimated 0.65 h
and took 5.82 h, and essentially all of the overrun was a single cell that
stalled for 4.58 h while the machine was under memory pressure. This machine
currently reports 0.67 GB available of 7.71 GB with memory load at 91 percent,
from processes this experiment did not start and will not kill. The same stall
can happen again. The mitigations are pre-registered below rather than
improvised afterwards.

## Pre-registered operational rules

1. Cells run **one at a time**, never concurrently.
2. Results are written to disk **after every cell**, so a stall or a kill
   loses at most one cell.
3. Wall time is logged **per cell** and reported.
4. If a cell exceeds **10x the running median** cell time, that fact is
   recorded in the results and the sweep moves on. The cell's completed runs
   are kept; the incident is reported, not hidden.
5. The run is resumable: an interrupted sweep restarts from the saved cells
   rather than from the beginning.
6. Every run is recorded, including failures. Distributions are reported, not
   best-of-N.

## What had already been measured when this was written

Honesty requires separating what was already known from what is open.

**Already known, from QEXP-0005 at 10,000 shots** (and reused here, so it is
not re-measured):

- `p2=0.01`: SPSA 4/20 seeds within chemical accuracy, Adam 13/20; mean exact
  `|ΔE|` 2.290e-03 and 1.548e-03.
- `r=0.05`: SPSA 10/20, Adam 11/20; mean exact `|ΔE|` 1.749e-03 and 1.588e-03.
- `p2=0.005`: SPSA 19/20, Adam 20/20.
- The bias at each setting, and that readout damages parameters more than
  depolarising per unit of reported bias.

**Known by construction, not measurement:** that the affine-map argument
implies A1. The algebra is in the QEXP-0005 report. A1 is nonetheless listed
as a prediction because it has never been checked numerically, and because
the floor computation that A2 and S2 depend on is only trustworthy if A1
comes out as the algebra says.

**Genuinely open, and the reason this experiment is being run:** S1, S2, S3,
S4, and the numerical values of the floors in A1 and A2. No optimisation at
1,000 or 100,000 shots under noise has been run on this project at the time of
writing, and no `θ*_noisy` has been computed for any setting.
