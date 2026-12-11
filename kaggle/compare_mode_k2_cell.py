# TAE-R amendment v5.1 (protocol section 27): MODE and selective search on the k-means topic model K2.
# 2WikiMultiHopQA only, CPU only, run once. Same Kaggle inputs as the section-26 comparison notebook.
import subprocess, sys, os, glob, hashlib
from pathlib import Path
W = Path("/kaggle/working"); os.chdir(W)
def sh(c, check=True): print("$", c, flush=True); return subprocess.run(c, shell=True, check=check)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()

# ---------------------------------------------------------------- 1. locate every input (fails fast, before installs)
IN = "/kaggle/input"
def hits(name, include=""):
    return sorted(Path(p) for p in glob.glob(f"{IN}/**/{name}", recursive=True)
                  if include in p and "tae-r-rep-" not in p)
def tree():
    for root, dirs, files in os.walk(IN):
        d = root[len(IN):].count(os.sep)
        if d <= 5: print("  " * d + os.path.basename(root) + "/", files[:6])
def need(cond, msg):
    if not cond: tree(); raise SystemExit(msg)

FROZEN_EMB = "19c5b4d6cb3bf0773f848a0a490f8787d8af8025ef616f5c6a074df0c0abd809"
ROUTER_K2 = "37c30a3ec54b3919a53f8f9f861160adf095d5589cec10539b2eb183c90d0093"   # protocol section 12 backup
REPORT_K2 = "5b4fd440ff17d6889a9197e443abc4b63be5079cf0d553e11a42682ec04ded34"   # protocol section 20
emb = [p.parent for p in hits("embeddings.npy") if (p.parent / "document_ids.jsonl").exists()]
emb = [d for d in emb if sha(d / "embeddings.npy") == FROZEN_EMB]
need(emb, "2Wiki MiniLM embeddings with the frozen hash not found (add tae-r-embeddings-v1)")
topics = [p.parent.parent for p in hits("umap_model.joblib") if (p.parent.parent / "K2/fit/stage_manifest.json").exists()]
need(topics, "topics dir with K2/fit not found (add tae-r-topics-v1)")
final_dir = [p.parent.parent.parent for p in hits("final_corpus_labels.npy", "K2/assign_final")]
need(final_dir, "final assignment dir (K2/assign_final) not found (add tae-r-final-v1)")
router = [p for p in hits("tae_r_router_K2*.joblib") if sha(p) == ROUTER_K2]
need(router, "saved K2 predictor with the frozen hash not found (add tae-r-results-v1)")
recorded = [p for p in hits("final_retrieval_K2.json") if sha(p) == REPORT_K2]
need(recorded, "recorded final report final_retrieval_K2.json not found (add tae-r-final-v1)")
corpora = hits("retrieval_final.jsonl", "tae-r-frozen-artifacts-v1")
need(corpora, "2Wiki corpora (tae-r-frozen-artifacts-v1) not found")
args = (f"--dataset 2wikimultihopqa_K2 --candidate K2 --corpora-dir {corpora[0].parent} --embeddings-dir {emb[0]} "
        f"--topics-dir {topics[0]} --final-dir {final_dir[0]} --router-model {router[0]} --recorded-report {recorded[0]}")
print(args)

# ---------------------------------------------------------------- 2. code and packages
if not Path("AT-RAG").exists():
    sh("git clone -q -b thesis/tae-r https://github.com/BandlaHemanth/AT-RAG.git")
sh("cd AT-RAG && git pull -q && git log --oneline -1")
sh("pip -q install umap-learn==0.5.12 hdbscan==0.8.44 2>&1 | grep -v 'requires' | tail -2", check=False)

# ---------------------------------------------------------------- 3. the run (stops if the rerun differs from the record)
sh(f"{sys.executable} AT-RAG/scripts/compare_other_filters.py {args} --output-dir {W}/comparison_k2 "
   f"2>&1 | tee {W}/comparison_2wikimultihopqa_K2.log", check=False)

# ---------------------------------------------------------------- 4. archive with checksums
sh(f"cd {W} && tar czf comparison_k2_results.tgz comparison_k2 comparison_2wikimultihopqa_K2.log "
   f"&& sha256sum comparison_k2_results.tgz")
print("all done")
