# Exact cell run as Kaggle notebook TAE-R-e2e-backbone, version "e2e backbone v3" (amendment v4.0, section 25).
# TAE-R amendment v4.0: end-to-end AT-RAG with the frozen strong backbone (run once per dataset).
import subprocess, sys, os, json, glob, hashlib, time, traceback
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

sel = hits("backbone_selection.json", exclude=())
need(sel and len({sha(p) for p in sel}) == 1, f"backbone_selection.json not found (add the TAE-R-backbone notebook output): {sel}")
SEL = sel[0]
print("selection:", SEL, sha(SEL), json.load(open(SEL))["key"])

FROZEN_EMB = "19c5b4d6cb3bf0773f848a0a490f8787d8af8025ef616f5c6a074df0c0abd809"
emb = [p.parent for p in hits("embeddings.npy") if (p.parent / "document_ids.jsonl").exists()]
emb = [d for d in emb if sha(d / "embeddings.npy") == FROZEN_EMB]
need(emb, "2Wiki MiniLM embeddings with the frozen hash not found (add tae-r-embeddings-v1)")
topics = [p.parent.parent for p in hits("umap_model.joblib") if (p.parent.parent / "H2/fit/stage_manifest.json").exists()]
need(topics, "topics dir not found (add tae-r-topics-v1)")
final_dir = [p.parent.parent.parent for p in hits("final_corpus_labels.npy", "H2/assign_final")]
router = [p for p in hits("tae_r_router_H2*.joblib") if sha(p) == "724c287c519027b65fff0cc1a2161c388e9b38e3ee2dd171420dd5fa9f7cfcf3"]
ids500 = hits("e2e_500_ids.txt")
need(final_dir and router and ids500, f"missing final dir / router / e2e ids: {final_dir} {router} {ids500}")
need(len({sha(p) for p in router}) == 1 and len({sha(p) for p in ids500}) == 1, "conflicting router or e2e id files")
wiki = dict(corpora=hits("retrieval_final.jsonl", "tae-r-frozen-artifacts-v1")[0].parent, embeddings=emb[0],
            topics=topics[0], final=final_dir[0], router=router[0], ids=ids500[0])
runs = [("2wikimultihopqa", f"--corpora-dir {wiki['corpora']} --embeddings-dir {wiki['embeddings']} "
         f"--topics-dir {wiki['topics']} --final-dir {wiki['final']} --router-model {wiki['router']}", wiki["ids"])]
for ds in ("hotpotqa", "musique"):
    root = Path(glob.glob(f"{IN}/**/tae-r-rep-{ds}-v1", recursive=True)[0])
    ids = sorted(root.glob("**/e2e_300_ids.txt"))
    need(ids and (root / "corpora/corpora").is_dir(), f"{ds}: replication work dir incomplete at {root}")
    runs.append((ds, f"--replication-work-dir {root}", ids[0]))
for r in runs: print(r)

# ---------------------------------------------------------------- 2. environment: code, Python packages, Ollama + model
if not Path("AT-RAG").exists():
    sh("git clone -q -b thesis/tae-r https://github.com/BandlaHemanth/AT-RAG.git")
sh("cd AT-RAG && git log --oneline -1")
sh("pip -q install umap-learn==0.5.12 hdbscan==0.8.44 'sentence-transformers>=3,<4' 2>&1 | grep -v 'requires' | tail -2", check=False)
if subprocess.run("command -v ollama", shell=True).returncode:
    sh("(apt-get -qq update && apt-get -qq install -y zstd) >/dev/null 2>&1 || true")
    sh("curl -fsSL https://ollama.com/install.sh | sh >/dev/null 2>&1")
env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_NUM_PARALLEL="4", OLLAMA_KEEP_ALIVE="-1")
subprocess.Popen("ollama serve > /kaggle/working/ollama.log 2>&1", shell=True, env=env, start_new_session=True)
for _ in range(60):
    if subprocess.run("curl -sf http://127.0.0.1:11434/api/tags >/dev/null", shell=True).returncode == 0: break
    time.sleep(1)
sh("ollama pull qwen2.5:7b-instruct-q8_0 2>&1 | tail -1")
sh("ollama list")

# ---------------------------------------------------------------- 3. end-to-end runs (original, nofilter, tae_r), once each
CACHE = W / "bb_cache"
for ds, where, ids in runs:
    out = W / "e2e_backbone" / ds
    out.mkdir(parents=True, exist_ok=True)
    try:
        sh(f"{sys.executable} AT-RAG/scripts/controlled_at_rag.py {where} --split final_eval --allow-final "
           f"--question-ids {ids} --backbone-selection {SEL} --backbone-cache {CACHE} --workers 4 "
           f"--output-dir {out} 2>&1 | grep -v 'it/s\\]' | tee {out.parent}/{ds}.log", check=False)
        s = json.load(open(out / "summary.json"))
        print("RESULT", ds, {k: (round(100 * v["exact_match"], 2), round(100 * v["f1"], 2),
                                 round(100 * v["first_retrieval_allgold@5"], 2)) for k, v in s["systems"].items()}, flush=True)
    except Exception:
        traceback.print_exc()

# ---------------------------------------------------------------- 4. archive with checksums (cache removed)
sh(f"rm -rf {CACHE}", check=False)
sh(f"cd {W} && tar czf e2e_backbone_results.tgz e2e_backbone && sha256sum e2e_backbone_results.tgz")
print("all done")
