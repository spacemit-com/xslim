"""L3 uses comparable evidence, never raw client artifacts or repeat counts."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from xslim.knowledge import KnowledgeStore
from xslim.knowledge.cli import run


def observation(trial="1", model="a", value=0.1, **overrides):
    return dict({
        "run_id": "private-job", "trial_id": trial, "model_fingerprint": model * 64,
        "route": "static", "pattern": "squeeze_excitation", "role": "gate",
        "previous": "int8", "use": "fp16",
        "metric": "numeric", "metric_name": "nmse", "direction": "minimize",
        "environment": "private-machine+ep-a", "status": "ok",
        "baseline": {"protocol_id": "private-inputs", "sample_count": 20, "value": 0.2},
        "candidate": {"protocol_id": "private-inputs", "sample_count": 20, "value": value},
    }, **overrides)


class TestKnowledge(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.home = Path(d.name)
        self.store = KnowledgeStore(home=self.home)

    def test_trial_ids_are_local_to_an_environment(self):
        cpu = self.store.record(observation(environment="cpu"))
        ep = self.store.record(observation(environment="ep"))
        self.assertNotEqual(cpu["id"], ep["id"])
        self.assertEqual(ep["status"], "observed")
        conflict = self.store.record(observation(environment="ep", value=.03))
        self.assertEqual(conflict["status"], "recheck")
        self.assertEqual(self.store.record(observation(environment="cpu"))["status"], "observed")

    def test_repeats_count_once_per_model_and_duplicate_is_idempotent(self):
        first = self.store.record(observation())
        self.assertEqual("observed", first["status"])
        self.assertEqual(first, self.store.record(observation()))
        repeated = self.store.record(observation("2"))
        self.assertEqual(1, repeated["positive_models"])
        self.assertEqual("observed", repeated["status"])
        second = self.store.record(observation("3", model="b"))
        self.assertEqual("recommended", second["status"])
        self.assertTrue(list((self.home / "local" / "recipes").glob("*.json")))
        self.assertTrue(list((self.home / "local" / "experience").glob("*.md")))

    def test_conflicting_results_quarantine_an_experiment_even_across_rollback(self):
        original = self.store.record(observation())
        self.store.record(observation("2", "b"))
        clash = self.store.record(observation(value=0.02))
        self.assertEqual("recheck", clash["status"])
        self.assertEqual(1, clash["conflicts"])
        self.assertEqual(1, clash["positive_models"])
        rolled = self.store.rollback(original["id"], original["revision"])
        self.assertEqual("recheck", rolled["status"])
        self.assertEqual(0, rolled["positive_models"])

    def test_ranking_is_reversible_and_does_not_leak_between_metrics_or_runtimes(self):
        a = self.store.record(observation())
        b = self.store.record(observation("2", "b"))
        self.store.record(observation("3", metric="task", metric_name="top1", direction="maximize", value=0.25))
        self.store.record(observation("4", environment="private-machine+ep-b"))
        self.assertEqual(["observed"], [s["status"] for s in self.store.search(metric="task")])
        self.assertEqual([], self.store.search(environment="another-board"))
        self.assertEqual("recheck", self.store.record(observation("5", "c", 0.5))["status"])
        restore = self.store.rollback(a["id"], a["revision"])
        self.assertGreater(restore["revision"], b["revision"])
        self.assertEqual("observed", restore["status"])
        self.assertEqual(2, self.store.record(observation("6", "c"))["positive_models"])
        self.assertEqual(3, len(self.store.search()))

    def test_incomparable_trials_and_nonfinite_values_do_not_vote(self):
        self.store.record(observation("1", status="offline", value=1))
        self.store.record(observation("2", candidate={"sample_count": 10, "protocol_id": "private-inputs", "value": 1}))
        self.store.record(observation("3", candidate={"sample_count": 20, "protocol_id": "other", "value": 1}))
        self.store.record(observation("4", value=float("inf")))
        self.store.record(observation("5", value=True))
        result = self.store.record(observation("6", "b"))
        self.assertEqual((1, 0, 5), (result["positive_models"], result["negative_models"], result["invalid"]))
        self.assertEqual("observed", result["status"])

    def test_scope_before_open_and_more_restrictive_setting_wins(self):
        self.store.record(observation())
        isolated_home = self.home / "unwritable"
        with patch.dict("os.environ", {"XSLIM_KNOWLEDGE_MODE": "isolated"}):
            isolated = KnowledgeStore("shared_local", home=isolated_home)
            self.assertEqual({"state": "disabled"}, isolated.record(observation()))
            self.assertFalse(isolated_home.exists())
            self.assertEqual([], KnowledgeStore("shared_local", home=self.home).search())
        with self.assertRaises(ValueError):
            KnowledgeStore("project", home=self.home)
        p1 = KnowledgeStore("project", project=self.home / "p1", home=self.home)
        p2 = KnowledgeStore("project", project=self.home / "p2", home=self.home)
        self.assertEqual([], p1.search())
        local = p1.record(observation())
        self.assertEqual([], p2.search())
        self.assertEqual(1, len(self.store.search()))
        with self.assertRaises(ValueError):
            p1.export(local["id"], self.home / "bad")
        with self.assertRaises(ValueError):
            KnowledgeStore(home=self.home, readonly=True).record(observation())

    def test_export_is_draft_local_only_with_no_model_or_host_data(self):
        entry = self.store.record(observation(metadata={"model": "client", "token": "private-secret"}))
        output = self.home / "contribution"
        self.store.export(entry["id"], output)
        with self.assertRaises(FileExistsError):
            self.store.export(entry["id"], output)
        self.assertEqual("draft", json.loads((output / "recipe.json").read_text())["status"])
        self.assertTrue((output / "experience_zh.md").is_file())
        for file in self.home.rglob("*"):
            if file.is_file():
                with self.subTest(path=file.name):
                    content = file.read_bytes()
                    for private in (b"private-", b"a" * 64, b"client"):
                        self.assertNotIn(private, content)
        with self.assertRaises(ValueError):
            self.store.record(observation(role="client-hack"))
        with self.assertRaises(ValueError):
            self.store.record(observation(route="none"))

    def test_pending_then_real_measurement_is_not_a_conflict(self):
        self.store.record(observation(status="pending"))
        observed = self.store.record(observation())
        self.assertEqual("observed", observed["status"])
        self.assertEqual(0, observed["conflicts"])
        self.assertEqual(2, len(self.store.history(observed["id"])))
        with self.assertRaises(ValueError):
            self.store.rollback(observed["id"], 1, expected_revision=1)
        with self.assertRaises(ValueError):
            self.store.record(observation(metric="task"))

    def test_concurrent_records_commit_once(self):
        def save(_):
            return KnowledgeStore(home=self.home).record(observation())["revision"]
        with ThreadPoolExecutor(max_workers=4) as executor:
            revisions = list(executor.map(save, range(8)))
        self.assertEqual(len(set(revisions)), 1)
        self.assertEqual(1, self.store.search()[0]["positive_models"])

    def test_cli_extract_and_search(self):
        p = self.home / "event.json"
        p.write_text(json.dumps(observation()))
        with patch.dict("os.environ", {"XSLIM_KNOWLEDGE_HOME": str(self.home)}):
            result = run(["knowledge", "extract", "--event", str(p)])
            items = run(["knowledge", "search", "--metric", "numeric"])
            self.assertEqual(result["id"], items["entries"][0]["id"])
            self.assertEqual([], run(["knowledge", "search", "--mode", "isolated"])["entries"])
