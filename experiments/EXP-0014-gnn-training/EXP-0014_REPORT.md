# EXP-0014 — Molecular GNN Training Baseline

**Project:** OTODUS QUANTARA
**Status:** Completed — validation training
**Dataset:** ESOL / Delaney
**Records:** 1,128
**Split:** Scaffold-based, seed 42 (frozen manifest from EXP-0007)
**Target:** `measured log solubility in mols per litre`

## Objective

Train the message-passing GNN from EXP-0011 end to end on the frozen scaffold split and establish whether a learned molecular-graph representation reaches the neighbourhood of the leading classical baseline from EXP-0009.

## Methodology

- Training: 902 molecules
- Validation: 113 molecules
- Test: **never loaded** — `get_split("test")` is not called anywhere in `scripts/train_gnn.py`
- Architecture: `MolecularGNN(node_dim=9, edge_dim=6, hidden_dim=64, num_layers=2, dropout=0.1)`
- Trainable parameters: 53,441
- Message aggregation: sum at destination node; pooling: global mean
- Optimiser: Adam, learning rate 0.001
- Loss: MSELoss, batch size 16, 150 epochs, train loader shuffled
- Seed: `torch.manual_seed(42)`, device CPU, torch 2.15.0+cpu
- Selection metric: validation MAE, matching EXP-0009 and EXP-0010

Targets were standardised using **training-split statistics only** (mean -2.810678, std 1.949492, from `results/experiment_config.json`). The network was optimised in standardised space; every metric below was computed after inverting that transform, so all values are in original log-solubility units. The 11 integrity gates in `MolecularSplitDataset` ran on load and passed.

## Results

Validation metrics, quoted from `results/validation_results.csv`:

| Model | Selection | MAE | RMSE | R² | Source |
|---|---|---:|---:|---:|---|
| Molecular GNN | epoch 124 of 150 | 0.7494 | 0.9473 | 0.8884 | EXP-0014 `results/training_history.csv` |
| Combined Ridge | alpha 10 | 0.7635 | 0.9534 | 0.8870 | EXP-0009 `results/best_model_summary.csv` |
| Descriptor Ridge | alpha 1 | 0.7974 | 0.9886 | 0.8785 | EXP-0009 `results/best_model_summary.csv` |
| Fingerprint Ridge | alpha 10 | 1.6435 | 2.0456 | 0.4796 | EXP-0009 `results/best_model_summary.csv` |
| Mean Baseline | — | 2.5865 | 3.1041 | -0.1983 | EXP-0009 `results/best_model_summary.csv` |

Best checkpoint: epoch 124, MAE `0.7494034767150879`, RMSE `0.9473286715891008`, R² `0.8883963823318481` (`results/experiment_config.json`).

## Training dynamics — why the headline number overstates the model

The best-epoch MAE of 0.7494 is nominally below Combined Ridge's 0.7635, but the training history does not support reading that as the GNN being the better model. From `results/training_history.csv`:

- **Only 3 of 150 epochs** beat Combined Ridge's 0.7635: epochs 124, 134 and 149.
- Over epochs 101-150, validation MAE averaged **0.9142 with standard deviation 0.0831**, range 0.7494 to 1.1171. That mean is substantially *worse* than Ridge.
- Validation MAE moved by **0.0815 on average between adjacent epochs**, with a maximum single-epoch swing of 0.3180 — larger than the entire 0.0141 gap between the reported GNN and Ridge results.
- The final epoch (150) scored MAE 0.7986, RMSE 0.9815, R² 0.8802 — worse than Combined Ridge on all three.

Taking the minimum over 150 epochs is a 150-way selection on a 113-molecule set, whereas Ridge's figure came from a 5-way alpha sweep. The GNN's reported value therefore carries considerably more optimistic selection bias than the number it is being compared against. A fairer statement is that the GNN's late-training validation MAE sits around 0.91 ± 0.08, with its best observed epoch touching 0.75.

Training loss fell monotonically from 0.9978 (epoch 1) to 0.0747 (epoch 150) in standardised units while validation MAE plateaued and then oscillated — the signature of a 53k-parameter model beginning to overfit 902 molecules.

## Comparison with EXP-0009 and EXP-0010

The GNN clears the mean baseline decisively (MAE 0.7494 vs 2.5865) and beats fingerprint-only Ridge by a wide margin (1.6435). Against the descriptor-based models it is indistinguishable: all of Combined Ridge, Descriptor Ridge and the GNN land between 0.749 and 0.798 MAE and between 0.878 and 0.888 R², a spread smaller than the GNN's own epoch-to-epoch noise. Random Forest from EXP-0010 reached 0.8092 MAE / 0.8558 R² on combined features, which the GNN's best epoch also edges out, subject to the same caveat.

So: a learned graph representation with no hand-engineered descriptors reaches the same accuracy band as 32 RDKit descriptors plus 2,048 Morgan bits. That is the substantive result of this experiment — not a ranking.

## Why this is a neighbourhood comparison, not a win

**Validation is 113 molecules spread over only 16 scaffold groups**, and one group (`SCAFFOLD::c1ccc(-c2ccccc2)cc1`, biphenyl) accounts for 39 of them — 35% of the set. Its target mean is -4.0733 against the training mean of -2.8107, **a shift of 1.26 log units** (EXP-0007 `seed_robustness_summary.csv`).

Three consequences:

1. The effective sample size for model selection is closer to 16 independent groups than 113 molecules, so all differences of a few hundredths of an MAE are inside the noise.
2. Validation is systematically less soluble than training, so these numbers measure extrapolation under distribution shift, not in-distribution accuracy.
3. The figures are **not comparable to published ESOL benchmarks**, which are normally reported on random splits.

No claim of superiority over Combined Ridge is made or supported here.

## Limitations

- Single fixed scaffold split; EXP-0007's five seeds produce identical splits, so split variance remains unmeasured.
- No hyperparameter search at all — `hidden_dim`, `num_layers`, learning rate and dropout were taken as given from EXP-0011.
- No early stopping, learning-rate schedule, weight decay or gradient clipping.
- Best-epoch selection on a small validation set is optimistically biased, as quantified above.
- Six duplicate structures carry conflicting measured labels (EXP-0005), one differing by 1.03 log units; this sets a noise floor beneath all MAE values in this table.
- Node features are unnormalised raw values (atomic number, degree) alongside one-hot blocks.
- Test partition untouched. No external validation.
- The standardisation mean differs from the manifest's float64 mean by ~2e-9 because dataset targets are stored as float32 tensors; immaterial to the metrics.

## Research decision

1. Keep Combined Ridge as the reference classical baseline; EXP-0014 does not displace it.
2. Record the GNN as reaching baseline parity from graph structure alone, which justifies further investment in the learned representation.
3. Do not report the 0.7494 figure without its variance context.
4. Before any architecture tuning, fix the evaluation protocol — a single 16-group validation set cannot resolve the differences now being measured.

## Conclusion

The EXP-0011 GNN trains stably and reaches the accuracy band of the descriptor-based classical baselines, with a best-epoch validation MAE of 0.7494 against Combined Ridge's 0.7635. Its late-training average of roughly 0.91 MAE and its 0.08-per-epoch volatility mean the two should be treated as equivalent on present evidence. Parity from raw molecular graphs is the finding; a ranking is not available at this evaluation resolution.

## Next Experiment

EXP-0015 — grouped K-fold cross-validation over the 551 training scaffold groups, to replace the single 113-molecule validation set with an estimate that has resolvable error bars. Architecture and optimiser tuning should wait until that protocol is in place.

The test partition remains reserved for final evaluation.
