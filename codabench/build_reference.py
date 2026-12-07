"""Build reference / public files for both PlantMetBench Codabench tracks from the released data
(nodes.tsv, splits_*.pt, embeddings_protein.pt). Output under build/ (bundle data + starting-kit data)."""
import csv
from pathlib import Path
import pandas as pd, torch
REPO = Path(__file__).resolve().parent.parent; D = REPO / "data"; OUT = Path(__file__).resolve().parent / "build"
nodes = pd.read_csv(D / "nodes.tsv", sep="\t", low_memory=False)
prot = nodes.loc[nodes.node_type == "Protein", "node_id"].tolist()
inter = nodes.loc[nodes.node_type == "Interaction", "node_id"].tolist()
emb = torch.load(D / "embeddings_protein.pt", weights_only=False)
embedded = {i for i, p in enumerate(prot) if p in emb and float(emb[p].abs().sum()) > 0}
def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n"); w.writerow(header); w.writerows(rows)
TRACKS = {"taxa": ("splits_taxa.pt", None), "ath": ("splits_ath_pathway.pt", "ath_protein_idxs")}
for track, (fname, pool_key) in TRACKS.items():
    s = torch.load(D / fname, weights_only=False)
    pool_idx = embedded & set(torch.as_tensor(s[pool_key]).tolist()) if pool_key else embedded
    pool = sorted(prot[i] for i in pool_idx)
    train_rx = set(s["train_edge_index"][1].tolist())
    for split, ref_root, pub_root in (("test", "bundle/reference_data", "bundle/input_data"),
                                      ("val", "starting_kit/val_reference", "starting_kit/val_input")):
        e = sorted({(inter[c], prot[p], "bridging" if c in train_rx else "novel")
                    for p, c in s[f"{split}_edge_index"].t().tolist() if p in pool_idx})
        write(OUT / ref_root / track / "reference.tsv", ["reaction_id", "protein_id", "type"], e)
        write(OUT / ref_root / track / "pool.tsv", ["protein_id"], [[p] for p in pool])
        write(OUT / pub_root / track / "query_reactions.tsv", ["reaction_id", "type"], sorted({(r, t) for r, _, t in e}))
        write(OUT / pub_root / track / "pool.tsv", ["protein_id"], [[p] for p in pool])
        nb = sum(t == "bridging" for *_, t in e)
        print(f"{track} {split}: {len(e)} edges ({nb} bridging), {len({r for r,_,_ in e})} reactions, pool {len(pool)}, random P-H@50 {5000/len(pool):.2f}%")
