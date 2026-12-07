# PlantMetBench: enzyme–reaction prediction in plants

Most plant biosynthetic pathways are still unknown, and enzyme knowledge is concentrated in a few model species. PlantMetBench asks: **given a reaction, which protein catalyses it?** The benchmark is built on PlantMetWiki, a curated knowledge graph of plant metabolism, and has two tracks.

## Track 1: unseen species (taxa holdout, primary)

Whole species are held out (322 training, 11 validation, 69 test species), so no test protein is seen during training. For each of the 583 test reactions, rank all 8,445 proteins with an ESM-C embedding. Results are also reported separately for two kinds of test reactions:

- **Bridging**: the reaction already has a known catalyst in a training species.
- **Novel**: the reaction has no catalyst anywhere in training (new chemistry), the main open challenge.

| Reference model | P-H@50 all | bridging | novel |
|---|---|---|---|
| HeteroSAGE+Res&Jump (GNN) | 48.0 ± 2.9 | 65.9 ± 5.6 | 12.6 ± 1.7 |
| GAT+root (GNN) | 45.4 ± 4.4 | 60.5 ± 5.1 | 17.8 ± 3.9 |
| BLASTp | 32.4 | 49.6 | 0.9 |
| Dual encoder (non-graph) | 29.7 ± 1.4 | 42.9 ± 2.8 | 11.0 ± 0.9 |
| BLASTp-kNN (untrained, novel only) | – | – | 25.8 |
| Random | 0.59 | 0.59 | 0.59 |

## Track 2: unseen reactions in *Arabidopsis thaliana*

Within the best-characterised plant, reactions are held out (EC-stratified): no test reaction has a catalyst in training, while the *A. thaliana* proteins themselves are part of the training graph. For each of the 454 test reactions, rank the 5,289 *A. thaliana* proteins with an ESM-C embedding.

| Reference model | P-H@50 |
|---|---|
| Dual encoder (non-graph) | 64.6 ± 0.3 |
| HeteroSAGE+Res&Jump (GNN) | 58.9 ± 1.7 |
| BLASTp (EC-class matched) | 4.75 |
| Random | 0.95 |

The two tracks rank models differently: the dual encoder leads on *A. thaliana*, the GNN on unseen species.

Reference values are means ± std over 5 seeds from the paper; a single submission corresponds to one trained model.

**Paper:** PlantMetBench: A Multimodal Knowledge Graph Benchmark for Biosynthesis Prediction (Del Pup et al., 2026).
**Code and data:** https://github.com/pathway-lod/gnn-benchmark-for-biosynthesis-prediction
