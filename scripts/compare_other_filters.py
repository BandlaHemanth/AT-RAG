"""Amendment v5.0: compare TAE-R with the filtering rules of other work on the same final test sets.

The frozen final evaluation (tae_r_router.run_final, saved predictor, no retraining) is run again. Before any new
number is reported, the run must reproduce the recorded final report exactly: the per-question hash over every
method of that report and the AllGold@5 of every method. Only then are the baselines from other work evaluated on
the same questions, pool, topics and MiniLM ranking (k = 5):

  MODE (Anand, 2025), cluster-and-route with a fixed number of clusters m:
      mode_m1 = the topic whose centre is nearest to the question (route P1_S1)
      mode_m2 = the two nearest topic centres (route P1_S2)
  Selective search with ReDDE resource selection (Kulkarni and Callan, 2015; Si and Callan, 2003):
      topics ranked by the number of the top-20 retrieved passages they hold (a complete sample), then a fixed
      cut-off: selective_top1 = the first topic (route R_S1), selective_top3 = the first three (route R_S3)

No baseline has a learned part or a tuned setting. TAE-R, the original filter, unfiltered search and the oracle
are the recorded methods, unchanged.

Usage (2WikiMultiHopQA):
    python scripts/compare_other_filters.py --dataset 2wikimultihopqa --corpora-dir C --embeddings-dir E \\
        --topics-dir T --final-dir F --router-model M --recorded-report final_retrieval_H2.json --output-dir OUT
Usage (HotpotQA / MuSiQue, replication work directory):
    python scripts/compare_other_filters.py --dataset hotpotqa --replication-work-dir W --output-dir OUT
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AMENDMENT = "v5.0"
CANDIDATE = "H2"
BASELINES = {  # method -> route recorded for every question by tae_r_router.question_rows
    "mode_m1": "P1_S1", "mode_m2": "P1_S2", "selective_top1": "R_S1", "selective_top3": "R_S3",
}
RECORDED = ("strict", "tae_r", "unfiltered", "oracle")
ORDER = ("strict", "mode_m1", "mode_m2", "selective_top1", "selective_top3", "tae_r", "unfiltered", "oracle")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


router = _load("tae_r_router", "tae_r_router.py")


def require(condition, message):
    if not condition:
        raise SystemExit(f"STOP: {message}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def availability(rows, choice):
    """Share of questions whose gold passages all lie in the searched topics (unfiltered: always)."""
    ok = 0
    for r, c in zip(rows, choice):
        topics = r["routes"][c]
        ok += topics is None or set(r["routes"]["oracle"]) <= set(topics)
    return ok / len(rows)


def verify(report, recorded):
    """The rerun must reproduce the recorded final evaluation exactly."""
    require(report["per_question_sha256"] == recorded["per_question_sha256"],
            "per-question hash differs from the recorded final report; nothing is reported")
    for method in recorded["methods"]:
        a, b = report["methods"][method]["allgold@5"], recorded["methods"][method]["allgold@5"]
        require(abs(a - b) < 1e-12, f"{method}: AllGold@5 {a} differs from the recorded {b}")
    return {m: recorded["methods"][m]["allgold@5"] for m in RECORDED if m in recorded["methods"]}


def compare(rows, choices, n_docs):
    choices = dict(choices)
    for method, route in BASELINES.items():
        choices[method] = [route] * len(rows)
    methods = {}
    for m in ORDER:
        s = router.summarise(rows, choices[m], n_docs, 0)
        methods[m] = {"gold_availability": availability(rows, choices[m]), "allgold@5": s["allgold@5"],
                      "recall@5": s["recall@5"], "allgold@10": s["allgold@10"],
                      "mean_searched_share": s["mean_searched_share"]}
    stats = {}
    for m in ORDER:
        mine = [r["outcomes"][c]["all@5"] for r, c in zip(rows, choices[m])]
        for ref in ("tae_r", "strict"):
            if m == ref:
                continue
            base = [r["outcomes"][c]["all@5"] for r, c in zip(rows, choices[ref])]
            diff = router.paired_bootstrap(mine, base)
            stats[f"{m}_vs_{ref}"] = dict(diff, **router.mcnemar(mine, base))
    return methods, stats, choices


def run(dataset, run_final_args, recorded_path, out_dir, log=print, candidate=CANDIDATE):
    started = time.time()
    recorded = json.loads(Path(recorded_path).read_text(encoding="utf-8"))
    report, rows, choices = router.run_final(*run_final_args["args"], **run_final_args["kwargs"], log=log)
    checked = verify(report, recorded)
    log(f"{dataset}: rerun reproduces the recorded final report (per-question hash and AllGold@5 of "
        f"{len(recorded['methods'])} methods)")
    methods, stats, choices = compare(rows, choices, report["final_documents"])
    require(report["candidate"] == candidate == recorded["candidate"], "topic model differs from the recorded report")
    result = {"amendment": AMENDMENT, "dataset": dataset, "candidate": candidate, "questions": len(rows),
              "final_documents": report["final_documents"], "recorded_report_sha256": sha256_file(recorded_path),
              "recorded_allgold@5": checked, "methods": methods, "comparisons": stats,
              "seconds": round(time.time() - started, 1)}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"comparison_{dataset}.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    with (out_dir / f"comparison_{dataset}.questions.jsonl").open("w", encoding="utf-8") as stream:
        for i, r in enumerate(rows):
            stream.write(json.dumps({"question_id": r["question_id"],
                                     "routes": {m: r["routes"][choices[m][i]] for m in ORDER},
                                     "all@5": {m: r["outcomes"][choices[m][i]]["all@5"] for m in ORDER}},
                                    sort_keys=True) + "\n")
    return result


def table(result):
    lines = [f"{result['dataset']} [{result['candidate']}] ({result['questions']} questions, {result['final_documents']} passages)",
             f"{'method':16s} {'avail%':>7s} {'AllGold@5':>9s} {'Recall@5':>8s} {'searched':>8s} "
             f"{'vs TAE-R (pt, 95% CI)':>28s} {'p':>9s}"]
    for m in ORDER:
        s = result["methods"][m]
        c = result["comparisons"].get(f"{m}_vs_tae_r")
        cmp = (f"{100 * c['difference']:+.2f} [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}]"
               if c else "")
        p = f"{c['exact_p']:.2g}" if c else ""
        lines.append(f"{m:16s} {100 * s['gold_availability']:7.2f} {100 * s['allgold@5']:9.2f} "
                     f"{100 * s['recall@5']:8.2f} {s['mean_searched_share']:8.3f} {cmp:>28s} {p:>9s}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--candidate", default=CANDIDATE, help="topic model: H2 (primary) or K2 (k-means, no outliers)")
    p.add_argument("--replication-work-dir", type=Path)
    p.add_argument("--corpora-dir", type=Path)
    p.add_argument("--embeddings-dir", type=Path)
    p.add_argument("--topics-dir", type=Path)
    p.add_argument("--final-dir", type=Path)
    p.add_argument("--router-model", type=Path)
    p.add_argument("--recorded-report", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if a.replication_work_dir:
        rep = _load("run_replication", "run_replication.py")
        work = rep.Work(a.replication_work_dir)
        for stage in ("corpora", "embed", "topics", "validate", "final"):
            require(work.done(stage), f"replication stage {stage} is not complete")
        model = work.dir("validate") / f"tae_r_router_{a.candidate}.joblib"
        require(sha256_file(model) == work.record("validate")["router_model_sha256"], "saved predictor changed")
        recorded = work.dir("final") / f"final_retrieval_{a.candidate}.json"
        require(sha256_file(recorded) == work.record("final")["report_sha256"], "recorded final report changed")
        args = {"args": (work.dir("corpora") / "corpora", work.dir("embed") / "embeddings",
                         work.dir("topics") / "topics", work.dir("final") / "assign", a.candidate, model),
                "kwargs": {"frozen": work.frozen()}}
    else:
        need = (a.corpora_dir, a.embeddings_dir, a.topics_dir, a.final_dir, a.router_model, a.recorded_report)
        require(all(need), "give --replication-work-dir, or all of --corpora-dir --embeddings-dir --topics-dir "
                           "--final-dir --router-model --recorded-report")
        recorded = a.recorded_report
        args = {"args": (a.corpora_dir, a.embeddings_dir, a.topics_dir, a.final_dir, a.candidate, a.router_model),
                "kwargs": {}}
    result = run(a.dataset, args, recorded, a.output_dir, candidate=a.candidate)
    print(table(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
