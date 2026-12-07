# PlantMetBench Codabench starting kit

1. Train a model on the training split of a track (`splits_taxa.pt` or `splits_ath_pathway.pt`), select it on validation.
2. Write a submission for the **validation** reactions and score it locally:
   ```
   python codabench/starting_kit/export_submission.py --run-dir runs/<exp>/<config>/seed_42 --split val
   mkdir -p local/input/res local/out && cp predictions_*.tsv local/input/res/
   ln -s $PWD/codabench/starting_kit/val_reference local/input/ref
   python codabench/starting_kit/score.py local/input local/out
   ```
3. Write the **test** submission (`--split test`), zip it (`zip -j submission.zip predictions_taxa.tsv predictions_ath.tsv`) and upload it on Codabench.

Files: `val_input/` (validation queries and pool), `val_reference/` (validation labels, with bridging/novel type), each with `taxa/` and `ath/`,
`score.py` (identical to the Codabench scoring program), `export_submission.py` (works for any model trained with this repository).
Models from other code bases only need to write `predictions_taxa.tsv` and/or `predictions_ath.tsv` in the documented format.
