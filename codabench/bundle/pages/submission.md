# Submission format

Upload a `.zip` containing one or both of these tab-separated files (with a header row):

- `predictions_taxa.tsv`: taxa-holdout track (`predictions.tsv` is also accepted for this track)
- `predictions_ath.tsv`: *A. thaliana* track

```
reaction_id	rank	protein_id
<reaction IRI>	1	<protein IRI>
<reaction IRI>	2	<protein IRI>
...
```

- Give ranks 1–50 for every reaction in that track's `query_reactions.tsv` (ranks above 50 are ignored).
- Every `protein_id` must be in that track's `pool.tsv`; a protein may appear only once per reaction.
- Create the zip with `zip -j submission.zip predictions_taxa.tsv predictions_ath.tsv`.

`export_submission.py` in the starting kit writes these files from a PlantMetBench checkpoint and picks the
track from the checkpoint's split.
