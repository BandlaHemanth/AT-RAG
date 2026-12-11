import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fit = load("fit_cmp", ROOT / "scripts" / "fit_tae_r_topic_models.py")
cmp = load("compare_other_filters", ROOT / "scripts" / "compare_other_filters.py")
router = cmp.router
fixture = load("fixture_cmp", ROOT / "tests" / "test_fit_tae_r_topic_models.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CountRankingTests(unittest.TestCase):
    def test_counts_then_mass_then_topic(self):
        labels = np.array([3, 1, 3, -1, 1, 1, 7, 8])
        sims = np.array([0.9, 0.2, 0.8, 0.5, 0.2, 0.2, 0.30, 0.30])
        # topic 1: 3 docs; topic 3: 2 docs; -1, 7, 8: 1 doc each, ordered by mass (0.5, 0.3, 0.3) then topic id
        self.assertEqual(router.count_ranking(labels, sims), [1, 3, -1, 7, 8])

    def test_count_differs_from_mass_ranking(self):
        labels, sims = np.array([5, 2, 2]), np.array([0.95, 0.30, 0.30])
        self.assertEqual(router.count_ranking(labels, sims)[0], 2)      # ReDDE: most documents
        self.assertEqual(router.topic_mass(labels, sims)[0][0], 5)      # TAE-R probe: most similarity mass


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.FitTests.setUpClass()
        f = cls.f = fixture.FitTests
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.corpora = root / "corpora"
        shutil.copytree(f.corpora, cls.corpora)
        shutil.copy(cls.corpora / "retrieval_validation.jsonl", cls.corpora / "retrieval_final.jsonl")
        shutil.copy(cls.corpora / "questions_validation.jsonl", cls.corpora / "questions_final_eval.jsonl")
        files = {p.stem: {"file": p.name, "sha256": sha(p)} for p in cls.corpora.glob("*.jsonl")}
        (cls.corpora / "manifest.json").write_text(json.dumps({"files": files}))
        cls.frozen = dict(f.frozen, corpus_manifest=sha(cls.corpora / "manifest.json"))
        cls.final = root / "final"
        fit.run(cls.corpora, f.emb, cls.final, ["assign_final"], ["H1", "K1"], frozen=cls.frozen, config=fixture.SMALL,
                encode=fixture.fake_encode, log=lambda m: None, allow_final=True, source_dir=f.out)
        val_report, _, _ = router.run(cls.corpora, f.emb, f.out, "H1", frozen=cls.frozen, log=lambda m: None)
        cls.model = root / "H1.joblib"
        joblib.dump(val_report["router_model"], cls.model)
        cls.args = {"args": (cls.corpora, f.emb, f.out, cls.final, "H1", cls.model), "kwargs": {"frozen": cls.frozen}}
        report, cls.rows, _ = router.run_final(*cls.args["args"], **cls.args["kwargs"], log=lambda m: None)
        cls.recorded = root / "final_retrieval_H1.json"
        cls.recorded.write_text(json.dumps(report))
        cls.out = root / "out"
        cls.result = cmp.run("toy", cls.args, cls.recorded, cls.out, log=lambda m: None, candidate="H1")

    @classmethod
    def tearDownClass(cls):
        fixture.FitTests.tearDownClass()
        cls.tmp.cleanup()

    def test_routes_follow_the_baseline_rules(self):
        for r in self.rows:
            self.assertEqual(r["routes"]["P1_S2"][:1], r["routes"]["P1_S1"])          # MODE m=2 extends m=1
            self.assertEqual(r["routes"]["P1_S2"], r["routes"]["P1_S3"][:2])
            self.assertEqual(r["routes"]["R_S3"][:1], r["routes"]["R_S1"])            # selective top 3 extends top 1
            self.assertEqual(len(r["routes"]["R_S3"]), len(set(r["routes"]["R_S3"])))

    def test_sanity_of_every_method(self):
        m = self.result["methods"]
        self.assertEqual(set(m), set(cmp.ORDER))
        self.assertEqual(m["unfiltered"]["gold_availability"], 1.0)
        self.assertEqual(m["oracle"]["gold_availability"], 1.0)
        self.assertEqual(m["unfiltered"]["mean_searched_share"], 1.0)
        for name, s in m.items():
            self.assertLessEqual(s["allgold@5"], m["oracle"]["allgold@5"] + 1e-12, name)
            self.assertLessEqual(s["allgold@5"], s["gold_availability"] + 1e-12, name)  # ranking cannot add gold
        self.assertLessEqual(m["mode_m1"]["gold_availability"], m["mode_m2"]["gold_availability"])
        self.assertLessEqual(m["selective_top1"]["gold_availability"], m["selective_top3"]["gold_availability"])
        self.assertIn("mode_m1_vs_tae_r", self.result["comparisons"])
        self.assertIn("selective_top3_vs_strict", self.result["comparisons"])

    def test_recorded_methods_are_unchanged(self):
        recorded = json.loads(self.recorded.read_text())
        for name in ("strict", "tae_r", "unfiltered", "oracle"):
            self.assertEqual(self.result["methods"][name]["allgold@5"], recorded["methods"][name]["allgold@5"])
        lines = (self.out / "comparison_toy.questions.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), self.result["questions"])

    def test_kmeans_candidate_and_wrong_candidate(self):
        val_report, _, _ = router.run(self.corpora, self.f.emb, self.f.out, "K1", frozen=self.frozen, log=lambda m: None)
        model = Path(self.tmp.name) / "K1.joblib"
        joblib.dump(val_report["router_model"], model)
        args = {"args": (self.corpora, self.f.emb, self.f.out, self.final, "K1", model), "kwargs": {"frozen": self.frozen}}
        report, rows, _ = router.run_final(*args["args"], **args["kwargs"], log=lambda m: None)
        recorded = Path(self.tmp.name) / "final_retrieval_K1.json"
        recorded.write_text(json.dumps(report))
        result = cmp.run("toy_k", args, recorded, Path(self.tmp.name) / "outk", log=lambda m: None, candidate="K1")
        self.assertEqual(result["candidate"], "K1")
        for r in rows:   # k-means has no outlier group: every passage has a topic centre, so MODE can reach the gold
            self.assertTrue(all(t >= 0 for t in r["routes"]["oracle"]))
        self.assertLessEqual(result["methods"]["mode_m1"]["gold_availability"],
                             result["methods"]["mode_m2"]["gold_availability"])
        with self.assertRaises(SystemExit):   # a K1 report must not be checked against an H1 claim
            cmp.run("toy_k", args, recorded, Path(self.tmp.name) / "outk2", log=lambda m: None, candidate="H1")

    def test_stops_when_the_rerun_differs_from_the_record(self):
        bad = json.loads(self.recorded.read_text())
        bad["per_question_sha256"] = "0" * 64
        path = Path(self.tmp.name) / "tampered.json"
        path.write_text(json.dumps(bad))
        with self.assertRaises(SystemExit):
            cmp.run("toy", self.args, path, Path(self.tmp.name) / "out2", log=lambda m: None, candidate="H1")
        bad = json.loads(self.recorded.read_text())
        bad["methods"]["tae_r"]["allgold@5"] += 0.01
        path.write_text(json.dumps(bad))
        with self.assertRaises(SystemExit):
            cmp.run("toy", self.args, path, Path(self.tmp.name) / "out3", log=lambda m: None, candidate="H1")


if __name__ == "__main__":
    unittest.main()
