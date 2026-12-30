# Compact PASE on Contra Costa with a paired two-branch control

This validation experiment asks whether maintaining a separate regional mean and
a within-region deviation improves forecasts over a node branch that can carry
the complete node state. Both arms use the same fixed regions, graph, encoder,
event inputs, synchronous bidirectional exchange, update networks and two
additive readouts. Each model has 73,357 trainable parameters.

| Operation | FULL | PLAIN |
| --- | --- | --- |
| Initial regional state | Region mean of hidden states | Same |
| Initial node state | Hidden state minus lifted regional mean | Complete hidden state |
| Exchange | Region-centered tanh scores, centered downward message | Raw tanh scores, weighted pooling and broadcast |
| Node source, recurrent state and readout | Region-centered | Unconstrained |
| Loss | Station MAE plus 0.2 times regional MAE | Same, computed from final predictions |

PLAIN replaces the within-region centering operator with the identity.
The comparison measures the joint effect of the state definition, message
projection and readout constraint. It cannot identify the effect of any one
projection or the benefit of event inputs. The free node readout can have a
nonzero regional mean. All regional scores therefore use the final station
forecasts and the same observed sites in both arms.

## Run

Use the existing igstgnn environment and a single GPU. Clone from the directory
that normally holds the compact checkout. The default dataset is
`../../data/xtraffic/Contra_Costa` relative to the new repository root.
Set `PASE_PAIR_DATA_DIR` to the absolute county directory if needed.

```bash
git clone --single-branch -b research/pase-pair-cc https://github.com/Serelity/IGSTGNN.git PASE-pair-code
conda activate igstgnn
bash PASE-pair-code/scripts/run_pase_pair.sh check
bash PASE-pair-code/scripts/run_pase_pair.sh run
```

The optional check authenticates the historical numerical sources and data,
compares both initial states and checks gradients on two training examples.
It performs no optimizer update. For CPU verification append `--device cpu`
to the check command. The run command also performs these checks.

A single job fits FULL and then PLAIN from scratch. Each uses seed 2025, 100
epochs, batch 48, Adam at 0.002, LR halved after epochs 40, 70 and 90, and the
published compact settings. The archived converted FULL is never loaded.
Both arms start with identical tensors, reset the training RNG after epoch
zero and share the epoch permutations. Histories log the permutation, RNG state
hash and learning rate after each epoch. The reported checkpoint for each arm
minimizes pooled validation MAE across epochs 0 through 100, choosing the first
minimum. No early stopping, hyperparameter sweep or test pass is performed.
The release stores all splits in one object array. Deserialization includes
test payloads, but this runner only batches training and validation examples.

For an interruption, repeat the same run command in the same checkout with the
same GPU model, packages and thread settings. It restores the last committed
epoch, optimizer, scheduler and RNG, then regenerates the next deterministic
permutation. Completed arms skip training. The selected checkpoints are
reevaluated on validation before export. Keep the checkpoints private and
only load files created by this run. Do not launch overlapping jobs.

## Results

Wait for `PASE_PAIR_CC_COMPLETE`. The result archive is
`PASE-pair-code/experiments/chronological_runs/pase_pair_cc/Contra_Costa/s2025/pase_pair_cc_export.zip`.
It contains validation arrays and should be handled as research data.
No weights are included.

* `comparison.csv` lists both arms and PLAIN minus FULL. Positive error
  differences favor FULL. The primary metric, `full_val_mae`, is the full
  validation set's equal average of 12 native horizon MAEs. The separately
  reported `pooled_val_mae` selects checkpoints.
* `station_mae`, `region_mae` and `local_mae` use a diagnostic subset. All
  12 history and 12 target flows must be finite and above 0.001 for a station.
  Each window-region needs at least four such stations and 80% coverage.
  Regional MAE weights window-regions equally. Station and local MAEs weight
  station-times equally. The three MSEs share station-time weights, so the
  regional and local MSE terms sum to station MSE.
* `summary.json` includes per-horizon scores, coverage counts, replay checks
  and best epochs. `paired_predictions.npz` includes both forecasts, history,
  targets, axes and region assignments. The histories and `identity.json`
  record the training and execution settings.

A one-seed validation result is exploratory. Report tradeoffs across metrics
and replicate on paired seeds and other counties before generalizing. Overlapping
windows cannot serve as independent replicates.

Run synthetic checks from inside the repository with
`python -B -m unittest discover -s tests -p 'test_pase_pair_*.py' -v`.
