"""Write a Codabench submission (top-50 proteins per query reaction) from a trained
PlantMetBench checkpoint. Run from the plantmetbench repo root:
    python codabench/starting_kit/export_submission.py --run-dir runs/<exp>/<config>/seed_42 \
        --split test
The track (taxa / ath) is taken from the checkpoint's split. Zip the file(s)
(zip -j submission.zip predictions_taxa.tsv predictions_ath.tsv) and upload."""
import argparse, csv, json, sys
from pathlib import Path
import pandas as pd, torch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))
from build_clean_ctx import load_ctx_for_run, interaction_node_ids
from models import build_model
from metrics import _score_all

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True); ap.add_argument("--split", default="test", choices=["val", "test"])
ap.add_argument("--queries", default=None, help="query_reactions.tsv (default: from the bundle/starting kit)")
ap.add_argument("--out", default=None, help="default: predictions_<track>.tsv"); ap.add_argument("--k", type=int, default=50)
a = ap.parse_args()
run = Path(a.run_dir)
ckpt = torch.load(sorted(run.glob("*best*.pt"))[-1], weights_only=False); hp = ckpt["hparams"]
ctx = load_ctx_for_run(hp, REPO / "data", download=False, print_summary=False)
import inspect
extra = {"gat_add_root": hp.get("gat_add_root", False)} if "gat_add_root" in inspect.signature(build_model).parameters else {}
model = build_model(ctx, gnn_name=hp.get("gnn_name", "sage"), hidden_dim=hp["hidden_dim"], num_layers=hp["num_layers"],
                    decoder=hp["decoder"], dropout=hp["dropout"], random_seed=hp["seed"],
                    use_norm=hp.get("layer_norm", False), **extra)
model.load_state_dict(ckpt["model_state"]); model.eval()
nodes = pd.read_csv(REPO / "data" / "nodes.tsv", sep="\t", low_memory=False)
prot = nodes.loc[nodes.node_type == "Protein", "node_id"].tolist()
inter = interaction_node_ids(nodes, hp.get("data_type", "raw")); r2i = {r: i for i, r in enumerate(inter)}
track = "ath" if hp.get("split_type") == "ath_pathway" else "taxa"
if hp.get("split_type") not in ("taxa", "ath_pathway"):
    sys.exit("checkpoint split %s is not a benchmark track" % hp.get("split_type"))
if track == "ath" and not hp.get("species_pool", False):
    sys.exit("A. thaliana track needs a model evaluated on the A. thaliana pool (species_pool=True)")
a.out = a.out or "predictions_%s.tsv" % track
qfile = a.queries or str(Path(__file__).resolve().parent.parent / ("bundle/input_data" if a.split == "test" else "starting_kit/val_input") / track / "query_reactions.tsv")
queries = [r["reaction_id"] for r in csv.DictReader(open(qfile), delimiter="\t")]
data = ctx.val_data if a.split == "val" else ctx.test_data
pool = torch.where(ctx.embedded_protein_mask)[0]
with torch.no_grad():
    z = model.gnn(data.x_dict, data.edge_index_dict)
    zp = z[ctx.src_type][pool.to(z[ctx.src_type].device)]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n"); w.writerow(["reaction_id", "rank", "protein_id"])
        zq = z[ctx.dst_type][torch.tensor([r2i[r] for r in queries], device=zp.device)]
        S = _score_all(model.predictor, zp, zq)            # [n_pool, n_queries]
        for qi, rid in enumerate(queries):
            top = torch.topk(S[:, qi], a.k).indices.cpu().tolist()
            for rank, j in enumerate(top, 1):
                w.writerow([rid, rank, prot[int(pool[j])]])
print("wrote", a.out, "for", len(queries), "reactions")
