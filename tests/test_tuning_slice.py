# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Incremental top-1 evaluation reads and fingerprints only the new ordered samples."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from xslim.evaluator import dataset_fingerprint, evaluate_pair, measure


class TuningSlice(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source, self.candidate = self.root / "source.onnx", self.root / "candidate.onnx"
        x, scores = [h.make_tensor_value_info(name, T.FLOAT, ["batch", "classes"]) for name in ("x", "scores")]
        for op, dest in (("Identity", self.source), ("Neg", self.candidate)):
            graph = h.make_graph([h.make_node(op, ["x"], ["scores"])], "test", [x], [scores])
            onnx.save(h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 18)]), dest)
        self.listing = self.root / "tuning.txt"
        self.listing.write_text("b.npy\na.npz\nc.npy\n")
        np.save(self.root / "b.npy", np.array([[3, 0]], np.float32))
        np.savez(self.root / "a.npz", x=np.array([[0, 2, 1]], np.float32))
        np.save(self.root / "c.npy", np.array([[0, 4]], np.float32))
        self.labels = self.root / "labels.json"
        self.labels.write_text(json.dumps({"a.npz": 0, "b.npy": 0, "c.npy": 1}))
        self.goal = {"inputs": {"tuning": str(self.listing), "labels": str(self.labels)},
                     "accuracy": {"kind": "task", "evaluator_id": "classification.top1", "metric": "top1",
                                  "direction": "maximize", "unit": "fraction", "max_drop": .5},
                     "performance": {"warmup": 0, "iterations": 3, "repeats": 1},
                     "target": {"shapes": [{"x": [1, 2]}, {"x": [1, 3]}]}}

    def compare(self, part=None):
        return evaluate_pair(self.source, self.candidate, self.goal, tuning_slice=part)

    def test_independent_batch_totals_merge_to_original_full_evaluation(self):
        first, last = self.compare((0, 2)), self.compare((2, 3))
        self.assertEqual(first["reference_correct"], [1, 0])
        self.assertEqual(first["candidate_correct"], [0, 1])
        self.assertEqual(last["reference_correct"], [1])
        self.assertEqual(last["candidate_correct"], [0])
        self.assertTrue(first["passed"])
        self.assertFalse(last["passed"])
        full = self.compare()
        self.assertNotIn("reference_correct", full)
        self.assertNotIn("candidate_correct", full)
        for field, aggregate in (("reference_correct", "baseline"), ("candidate_correct", "candidate")):
            self.assertEqual(sum(first[field] + last[field]) / full["sample_count"], full[aggregate])
        self.assertEqual(full["dataset_fingerprint"], dataset_fingerprint(self.goal, tuning_slice=(0, 3)))
        self.assertNotEqual(full["dataset_fingerprint"], first["dataset_fingerprint"])

    def test_growth_never_requires_earlier_files_or_scores_later_cases(self):
        initial = self.compare((0, 2))
        (self.root / "c.npy").unlink()
        self.assertEqual(self.compare((0, 2)), initial)
        self.assertEqual(measure(self.candidate, self.goal, tuning_slice=(0, 2))["sample_count"], 2)
        self.labels.write_text(json.dumps({"a.npz": 1, "b.npy": 0}))
        self.assertNotEqual(initial["dataset_fingerprint"], dataset_fingerprint(self.goal, tuning_slice=(0, 2)))
        np.save(self.root / "c.npy", np.array([[0, 4]], np.float32))
        (self.root / "a.npz").unlink()
        (self.root / "b.npy").unlink()
        self.labels.write_text(json.dumps({"c.npy": 1}))
        last = self.compare((2, 3))
        self.listing.write_text("c.npy\n")
        self.assertEqual(last["dataset_fingerprint"], dataset_fingerprint(self.goal))

    def test_prefix_must_cover_shapes_and_later_slices_may_only_use_known_shapes(self):
        with self.assertRaisesRegex(ValueError, "shape coverage"):
            self.compare((0, 1))
        with self.assertRaisesRegex(ValueError, "shape coverage"):
            measure(self.candidate, self.goal, tuning_slice=(0, 1))
        self.assertEqual(measure(self.candidate, self.goal, tuning_slice=(2, 3))["sample_count"], 1)
        np.save(self.root / "c.npy", np.array([[0, 4, 1, 2]], np.float32))
        with self.assertRaisesRegex(ValueError, "shape coverage"):
            self.compare((2, 3))

    def test_reject_incomplete_or_non_tuning_requests(self):
        for part in ((0, 4), (-1, 1), (1, 1), (2, 1), (True, 2), (0, 2.0), (0,), [0, 2]):
            with self.subTest(part=part), self.assertRaisesRegex(ValueError, "tuning_slice"):
                self.compare(part)
        with self.assertRaisesRegex(ValueError, "tuning_slice"):
            evaluate_pair(self.source, self.candidate, self.goal, "validation", tuning_slice=(0, 2))
        self.goal["accuracy"] = {"kind": "numeric", "outputs": []}
        with self.assertRaisesRegex(ValueError, "classification.top1"):
            self.compare((0, 2))
        self.goal["accuracy"] = dict(kind="task", evaluator_id="detection.coco_bbox", metric="bbox_mAP_50_95",
                                     direction="maximize", unit="fraction", max_drop=.1)
        with self.assertRaisesRegex(ValueError, "classification.top1"):
            self.compare((0, 2))

    def test_multirow_files_allowed_only_in_full_evaluation(self):
        self.goal["target"].clear()
        np.save(self.root / "c.npy", np.array([[0, 4], [1, 0]], np.float32))
        self.labels.write_text(json.dumps({"a.npz": 0, "b.npy": 0, "c.npy": [1, 0]}))
        self.assertEqual(self.compare()["sample_count"], 4)
        with self.assertRaisesRegex(ValueError, "one classification sample"):
            self.compare((2, 3))
