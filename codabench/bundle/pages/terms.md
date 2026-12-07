# Terms

1. Train only on the training split and select models on the validation split. **Do not use test labels for
   training, model selection or tuning.** The test labels are part of the public PlantMetBench release, so the
   leaderboard relies on participants following this rule.
2. Declare all external data and pretrained models in your submission description, in particular any resource
   with enzyme–reaction annotations (e.g. UniProt, Rhea, BRENDA, EC assignments; in the A. thaliana track also annotations of A. thaliana proteins), which may contain test catalysts.
3. Share code for leaderboard entries you want to be cited; we may re-run top entries.
4. Report results over multiple seeds (mean ± std) in publications; the leaderboard shows single submissions.
5. Data are released under the licence stated in the PlantMetBench repository. Cite the PlantMetBench paper when
   using the benchmark.
