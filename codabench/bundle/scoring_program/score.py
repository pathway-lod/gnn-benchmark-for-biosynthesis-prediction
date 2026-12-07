"""PlantMetBench Codabench scoring program (Python standard library only, Python >= 3.5).

Two tracks are scored from one submission zip:
  taxa : taxa holdout, 69 unseen species, pool of 8,445 proteins   -> predictions_taxa.tsv
  ath  : A. thaliana reaction holdout, pool of 5,289 proteins       -> predictions_ath.tsv
A file named predictions.tsv is accepted for the taxa track. A track without a file scores 0.

Each file is tab-separated with header  reaction_id <TAB> rank <TAB> protein_id
and ranks 1..50 per query reaction. A test edge (reaction, true catalyst) is a hit at K if the
true catalyst is among the reaction's top K. Reactions without predictions count as misses.
Layout: <input>/ref/<track>/{reference.tsv,pool.tsv}, <input>/res/<files>, output <output>/scores.json
"""
import csv, json, os, sys, glob

K_MAX = 50
TRACKS = ("taxa", "ath")

def fail(msg):
    sys.stderr.write("SUBMISSION ERROR: " + msg + "\n")
    sys.exit(1)

def find_file(res_dir, track):
    files = [p for p in glob.glob(os.path.join(res_dir, "**", "*"), recursive=True)
             if os.path.isfile(p) and "__MACOSX" not in p]
    names = ["predictions_%s.tsv" % track, "predictions_%s.csv" % track]
    if track == "taxa":
        names += ["predictions.tsv", "predictions.csv"]
    for n in names:
        hit = [p for p in files if os.path.basename(p) == n]
        if hit:
            return hit[0]
    return None

def read_ranking(path, queries, pool, track):
    delim = "," if path.endswith(".csv") else "\t"
    rows = csv.DictReader(open(path, newline=""), delimiter=delim)
    if not rows.fieldnames or not {"reaction_id", "rank", "protein_id"}.issubset(set(f.strip() for f in rows.fieldnames)):
        fail("%s: header must contain reaction_id, rank, protein_id (got %s)" % (os.path.basename(path), rows.fieldnames))
    ranking = {}
    for i, r in enumerate(rows, start=2):
        where = "%s line %d" % (os.path.basename(path), i)
        rid, pid = r["reaction_id"].strip(), r["protein_id"].strip()
        try:
            rank = int(r["rank"])
        except ValueError:
            fail(where + ": rank is not an integer")
        if rid not in queries:
            fail(where + ": reaction %s is not a %s query reaction" % (rid, track))
        if pid not in pool:
            fail(where + ": protein %s is not in the %s ranking pool" % (pid, track))
        if not 1 <= rank <= K_MAX:
            continue
        d = ranking.setdefault(rid, {})
        if pid in d or rank in d.values():
            fail(where + ": duplicate rank or protein for reaction " + rid)
        d[pid] = rank
    return ranking

def score_track(ref_dir, res_dir, track):
    tdir = os.path.join(ref_dir, track)
    pool = set(l.strip() for l in open(os.path.join(tdir, "pool.tsv")) if l.strip() and l.strip() != "protein_id")
    edges = list(csv.DictReader(open(os.path.join(tdir, "reference.tsv")), delimiter="\t"))
    queries = set(e["reaction_id"] for e in edges)
    path = find_file(res_dir, track)
    ranking = read_ranking(path, queries, pool, track) if path else {}
    def ph(es, k):
        if not es:
            return 0.0
        return round(100.0 * sum(1 for e in es if ranking.get(e["reaction_id"], {}).get(e["protein_id"], K_MAX + 1) <= k) / len(es), 4)
    groups = {"": edges, "_bridging": [e for e in edges if e["type"] == "bridging"],
              "_novel": [e for e in edges if e["type"] == "novel"]}
    out = {}
    for suffix, es in groups.items():
        if suffix and track == "ath":
            continue                       # reaction holdout: every test reaction is novel
        out["%s_ph50%s" % (track, suffix)] = ph(es, 50)
        out["%s_ph10%s" % (track, suffix)] = ph(es, 10)
    out["%s_coverage" % track] = round(100.0 * len(set(ranking) & queries) / len(queries), 2)
    return out, {k: len(v) for k, v in groups.items()}, path

def main(input_dir, output_dir):
    ref_dir, res_dir = os.path.join(input_dir, "ref"), os.path.join(input_dir, "res")
    scores, html = {}, []
    found = False
    for track in TRACKS:
        s, n, path = score_track(ref_dir, res_dir, track)
        scores.update(s); found = found or path is not None
        html.append("<tr><td>%s</td><td>%s</td>%s</tr>" % (
            track, os.path.basename(path) if path else "not submitted",
            "".join("<td>%s</td>" % s.get(k, "") for k in ("%s_ph50" % track, "%s_ph50_bridging" % track,
                                                             "%s_ph50_novel" % track, "%s_ph10" % track, "%s_coverage" % track))))
    if not found:
        fail("no predictions_taxa.tsv / predictions_ath.tsv (or predictions.tsv) found in the zip")
    os.makedirs(output_dir, exist_ok=True)
    json.dump(scores, open(os.path.join(output_dir, "scores.json"), "w"), indent=2)
    open(os.path.join(output_dir, "detailed_results.html"), "w").write(
        "<h3>PlantMetBench results</h3><table border=1 cellpadding=4><tr><th>Track</th><th>File</th>"
        "<th>P-H@50</th><th>bridging</th><th>novel</th><th>P-H@10</th><th>coverage</th></tr>"
        + "".join(html) + "</table><p>All values in %.</p>")
    print(json.dumps(scores))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/app/input", sys.argv[2] if len(sys.argv) > 2 else "/app/output")
