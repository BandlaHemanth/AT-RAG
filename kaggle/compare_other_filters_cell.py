# TAE-R amendment v5.0 (protocol section 26): compare TAE-R with the filtering rules of other work.
# CPU only (no GPU, no LLM). Run once. Inputs: the same Kaggle datasets as the e2e backbone notebook, plus
# tae-r-final-v1 (the recorded 2WikiMultiHopQA final report, used to check that the rerun reproduces it).
import subprocess, sys, os, json, glob, hashlib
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
def hits(name, include="", exclude=("tae-r-rep-",)):
    return sorted(Path(p) for p in glob.glob(f"{IN}/**/{name}", recursive=True)
                  if include in p and not any(e in p for e in exclude))
def tree():
    for root, dirs, files in os.walk(IN):
        d = root[len(IN):].count(os.sep)
        if d <= 5: print("  " * d + os.path.basename(root) + "/", files[:6])
def need(cond, msg):
    if not cond: tree(); raise SystemExit(msg)

FROZEN_EMB = "19c5b4d6cb3bf0773f848a0a490f8787d8af8025ef616f5c6a074df0c0abd809"
ROUTER_SHA = "724c287c519027b65fff0cc1a2161c388e9b38e3ee2dd171420dd5fa9f7cfcf3"
REPORT_SHA = "942aa6119e279be5265064c229660321a406c0e01d11701f3c338d4bb4bee62e"   # protocol section 20
emb = [p.parent for p in hits("embeddings.npy") if (p.parent / "document_ids.jsonl").exists()]
emb = [d for d in emb if sha(d / "embeddings.npy") == FROZEN_EMB]
need(emb, "2Wiki MiniLM embeddings with the frozen hash not found (add tae-r-embeddings-v1)")
topics = [p.parent.parent for p in hits("umap_model.joblib") if (p.parent.parent / "H2/fit/stage_manifest.json").exists()]
need(topics, "topics dir not found (add tae-r-topics-v1)")
final_dir = [p.parent.parent.parent for p in hits("final_corpus_labels.npy", "H2/assign_final")]
need(final_dir, "final assignment dir (H2/assign_final) not found")
router = [p for p in hits("tae_r_router_H2*.joblib") if sha(p) == ROUTER_SHA]
need(router, "saved TAE-R predictor with the frozen hash not found")
recorded = [p for p in hits("final_retrieval_H2.json") if sha(p) == REPORT_SHA]
need(recorded, "recorded final report final_retrieval_H2.json not found (add bandlahemanth/tae-r-final-v1)")
corpora = hits("retrieval_final.jsonl", "tae-r-frozen-artifacts-v1")
need(corpora, "2Wiki corpora (tae-r-frozen-artifacts-v1) not found")
runs = [("2wikimultihopqa", f"--corpora-dir {corpora[0].parent} --embeddings-dir {emb[0]} --topics-dir {topics[0]} "
         f"--final-dir {final_dir[0]} --router-model {router[0]} --recorded-report {recorded[0]}")]
for ds in ("hotpotqa", "musique"):
    roots = glob.glob(f"{IN}/**/tae-r-rep-{ds}-v1", recursive=True)
    need(roots, f"{ds}: replication work dir tae-r-rep-{ds}-v1 not found")
    root = Path(roots[0])
    need((root / "final" / "final_retrieval_H2.json").is_file(), f"{ds}: recorded final report missing in {root}")
    runs.append((ds, f"--replication-work-dir {root}"))
for r in runs: print(r)

# ---------------------------------------------------------------- 2. code and packages
if not Path("AT-RAG").exists():
    sh("git clone -q -b thesis/tae-r https://github.com/BandlaHemanth/AT-RAG.git")
sh("cd AT-RAG && git log --oneline -1")
sh("pip -q install umap-learn==0.5.12 hdbscan==0.8.44 2>&1 | grep -v 'requires' | tail -2", check=False)

# ---------------------------------------------------------------- 3. one run per dataset (stops if the rerun differs)
OUT = W / "comparison"
for ds, where in runs:
    sh(f"{sys.executable} AT-RAG/scripts/compare_other_filters.py --dataset {ds} {where} --output-dir {OUT} "
       f"2>&1 | tee {W}/comparison_{ds}.log", check=False)

# ---------------------------------------------------------------- 4. archive with checksums
sh(f"cd {W} && tar czf comparison_results.tgz comparison comparison_*.log && sha256sum comparison_results.tgz")
print("all done")
