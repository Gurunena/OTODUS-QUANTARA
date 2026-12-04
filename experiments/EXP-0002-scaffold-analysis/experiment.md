
# EXP-0002 — Molecular Scaffold Analysis

## Experiment Information

- Project: OTODUS MolLM
- Version: MolLM-0
- Dataset: Delaney ESOL
- Status: Completed
- Method: Bemis-Murcko Scaffold Analysis

## Objective

Investigate the molecular framework distribution
and structural diversity of the ESOL dataset.

## Results

- Total molecules: 1128
- Unique molecular structures: 1117
- Duplicate structures: 11
- Unique scaffolds: 269
- Acyclic molecules: 317
- Molecules with non-empty scaffolds: 811

## Major Observations

1. Benzene scaffold is the most common non-empty scaffold.
2. Benzene scaffold occurs in 254 molecules.
3. Scaffold distribution is imbalanced.
4. Dataset contains 11 duplicate molecular structures.
5. Acyclic molecules account for approximately 28.1%.

## Scientific Interpretation

Molecular scaffold imbalance may cause overly optimistic
evaluation when using random train/test splitting.

Scaffold-aware splitting should be investigated to
evaluate generalisation to unseen molecular frameworks.

## Limitations

Duplicate structures have not yet been audited
for differences in measured target values.

Acyclic molecules require special consideration
during scaffold-based splitting.

## Conclusion

Scaffold analysis identified structural imbalance
and duplicate structures requiring further investigation.

## Next Experiment

EXP-0003 — Duplicate Molecular Structure Audit.
