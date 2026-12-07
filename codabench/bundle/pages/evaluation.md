# Evaluation

Each test edge is a (reaction, true catalyst) pair. An edge is a **hit at K** if its true catalyst is among the
K proteins you ranked highest for that reaction.

- **P-H@50**: fraction of test edges that are hits at 50 (primary metric).
  Random: 0.59% (taxa, 8,445 proteins) and 0.95% (*A. thaliana*, 5,289 proteins).
- **Taxa bridging / novel P-H@50**: restricted to reactions with (605 edges) or without (329 edges) a
  catalyst in a training species. All *A. thaliana* test reactions are novel by construction.
- **P-H@10**: hits at 10.
- **Coverage**: percentage of query reactions for which you submitted a ranking. Missing reactions count as
  misses; a track you do not submit scores 0.

The leaderboard is sorted by taxa-holdout P-H@50. Please report all three taxa values (all, bridging, novel)
and the *A. thaliana* value when comparing models: the settings can rank models differently.
