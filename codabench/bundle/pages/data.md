# Data

Download the graph, node features and splits from the PlantMetBench repository
(https://github.com/pathway-lod/gnn-benchmark-for-biosynthesis-prediction) and Zenodo
(https://doi.org/10.5281/zenodo.21217732). Use the splits exactly as provided: train on the training
split and select models on the validation split.

| Track | Split file | Test reactions | Test edges | Ranking pool |
|---|---|---|---|---|
| Taxa holdout | `splits_taxa.pt` | 583 | 934 | 8,445 proteins with an ESM-C embedding |
| *A. thaliana* reaction holdout | `splits_ath_pathway.pt` | 454 | 864 | 5,289 *A. thaliana* proteins with an ESM-C embedding |

The public data of this benchmark contain, for each track (`taxa/`, `ath/`):

- `query_reactions.tsv`: the test reactions to rank proteins for (`reaction_id`, `type` = bridging/novel).
- `pool.tsv`: the candidate proteins.

Identifiers are the `node_id` values of `nodes.tsv` in the PlantMetBench release.

The starting kit (`codabench/starting_kit/` in the repository) contains the validation queries and labels for
both tracks, a local copy of the scoring program, and `export_submission.py`, which writes a submission from a
model trained with the PlantMetBench code.
