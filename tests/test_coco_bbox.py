# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Small, controlled comparisons for decoded COCO detection outputs."""

import io
import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from xslim.evaluator import dataset_fingerprint, evaluate_pair


def _model(path, predictions):
    inputs = [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])]
    outputs = [helper.make_tensor_value_info("scores", TensorProto.FLOAT, predictions.shape)]
    node = helper.make_node("Constant", [], ["scores"], value=numpy_helper.from_array(predictions))
    graph = helper.make_graph([node], "detections", inputs, outputs)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), path)


class TestCocoBbox(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source.onnx"
        self.candidate = self.root / "candidate.onnx"
        inputs = np.full((1, 3, 8, 8), 114 / 255, np.float32)
        np.save(self.root / "a.npy", inputs)
        self.listing = self.root / "cases.txt"
        self.listing.write_text("a.npy\n")
        self.labels = self.root / "labels.json"
        self.labels.write_text(json.dumps({"a.npy": {"id": 7, "pre": [1, [0, 2], [4, 8]]}}))
        self.ann = self.root / "coco.json"
        self.gt = {"images": [{"id": 7, "height": 4, "width": 8}],
                   "categories": [{"id": k} for k in range(1, 91) if k not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)],
                   "annotations": [{"id": cid, "image_id": 7, "category_id": cid, "bbox": [1, 1, 4, 2],
                                    "area": 8, "iscrowd": 0} for cid in (1, 13)]}
        self.ann.write_text(json.dumps(self.gt))
        self.goal = {
            "inputs": {"tuning": str(self.listing), "labels": str(self.labels),
                       "annotations": str(self.ann), "format": "npy"},
            "accuracy": {"kind": "task", "evaluator_id": "detection.coco_bbox", "metric": "bbox_mAP_50_95",
                         "direction": "maximize", "unit": "fraction", "max_drop": .005},
        }
        # One anchor predicts two labels (YOLO index 11 maps to COCO category 13).
        # The second box is a duplicate only for category 1. The third is exactly at the cutoff.
        self.pred = np.zeros((1, 84, 3), np.float32)
        self.pred[0, :4, :] = np.array([3, 4, 4, 2], np.float32)[:, None]
        self.pred[0, 4] = [.89, .7, 0.]
        self.pred[0, 15, 0] = .85
        self.pred[0, 5, 2] = .001

    @unittest.skipUnless(find_spec("pycocotools"), "optional COCO evaluator requires pycocotools")
    def test_multilabel_class_aware_nms_and_letterbox_for_both_layouts(self):
        for pred in (self.pred, self.pred.transpose(0, 2, 1)):
            with self.subTest(shape=pred.shape):
                _model(self.source, pred)
                weaker = pred.copy()
                if weaker.shape[1] == 84:
                    weaker[0, 15] = 0
                else:
                    weaker[0, :, 15] = 0
                _model(self.candidate, weaker)
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    report = evaluate_pair(self.source, self.candidate, self.goal)
                self.assertEqual(stdout.getvalue(), "")
                self.assertFalse(report["passed"])
                self.assertFalse(report["device_verified"])
                self.assertEqual(report["sample_count"], 1)
                self.assertEqual(report["baseline_details"]["detections"], 2)
                self.assertEqual(report["candidate_details"]["detections"], 1)
                np.testing.assert_allclose([report["baseline"], report["candidate"], report["drop"]],
                                           [1.0, 0.5, 0.5], rtol=0, atol=1e-12)

    def test_dataset_identity_tracks_only_selected_annotations_and_preprocessing(self):
        initial = dataset_fingerprint(self.goal)
        self.gt["annotations"][0]["bbox"][0] = 2
        self.ann.write_text(json.dumps(self.gt))
        changed = dataset_fingerprint(self.goal)
        self.assertNotEqual(initial, changed)
        self.gt["images"].append({"id": 8, "width": 20, "height": 20})
        self.gt["annotations"].append(dict(self.gt["annotations"][0], id=40, image_id=8))
        self.ann.write_text(json.dumps(self.gt))
        self.assertEqual(changed, dataset_fingerprint(self.goal))
        self.goal["accuracy"]["nms"] = .5
        self.assertNotEqual(changed, dataset_fingerprint(self.goal))

    def test_duplicate_image_alias_and_corrupt_labels_are_rejected(self):
        np.save(self.root / "b.npy", np.ones((1, 3, 8, 8), np.float32))
        self.listing.write_text("a.npy\nb.npy\n")
        labels = json.loads(self.labels.read_text())
        labels["b.npy"] = labels["a.npy"]
        self.labels.write_text(json.dumps(labels))
        with self.assertRaisesRegex(ValueError, "duplicate.*id"):
            dataset_fingerprint(self.goal)
        self.listing.write_text("a.npy\n")
        self.gt["annotations"][0]["bbox"] = [0, 0, -1, 3]
        self.ann.write_text(json.dumps(self.gt))
        with self.assertRaisesRegex(ValueError, "bbox"):
            dataset_fingerprint(self.goal)

    @unittest.skipUnless(find_spec("pycocotools"), "optional COCO evaluator requires pycocotools")
    def test_empty_predictions_cannot_pass_even_a_permissive_drop(self):
        _model(self.source, self.pred)
        _model(self.candidate, np.zeros_like(self.pred))
        self.goal["accuracy"]["max_drop"] = 1.0
        report = evaluate_pair(self.source, self.candidate, self.goal)
        self.assertFalse(report["passed"])
        self.assertEqual(report["candidate"], 0.)
        self.assertEqual(report["candidate_details"]["detections"], 0)
        with self.assertRaisesRegex(ValueError, "reference produced no detections"):
            evaluate_pair(self.candidate, self.candidate, self.goal)

    def test_malformed_thresholds_and_absent_optional_dependency(self):
        from unittest.mock import patch

        for key, value in [("max_drop", False), ("conf", 1.), ("nms", -1), ("nms", np.nan), ("max_det", 0),
                           ("max_det", 3.2), ("max_det", 30001)]:
            goal = {**self.goal, "accuracy": {**self.goal["accuracy"], key: value}}
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                evaluate_pair(self.source, self.candidate, goal)
        with patch.dict("sys.modules", {"pycocotools.coco": None}), self.assertRaisesRegex(RuntimeError, "pycocotools"):
            evaluate_pair(self.source, self.candidate, self.goal)

    def test_ambiguous_or_undecoded_output_and_wrong_letterboxing_are_rejected(self):
        from xslim.coco_bbox import CocoBbox

        labels = json.loads(self.labels.read_text())
        metric = CocoBbox(self.goal["inputs"], labels, .001, .65, 300)
        image = np.load(self.root / "a.npy")
        for shape in ((1, 84, 84), (2, 84, 10), (1, 85, 20), (1, 84, 0), (1, 80, 20, 20)):
            pred = np.zeros(shape, np.float32)
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "decoded YOLO"):
                metric.add(labels["a.npy"], image, pred, pred)
        shifted = {"id": 7, "pre": [1, [0, 1], [4, 8]]}
        with self.assertRaisesRegex(ValueError, "padding"):
            metric.add(shifted, image, self.pred, self.pred)
        wrong_digest = dict(labels["a.npy"], tensor_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "Cached tensor"):
            metric.add(wrong_digest, image, self.pred, self.pred)

    def test_new_encoding_of_same_coco_image_cannot_enter_holdout(self):
        from xslim.workspace import _data_identity

        other = self.root / "holdout.txt"
        other.write_text("b.npy\n")
        np.save(self.root / "b.npy", np.zeros((1, 3, 8, 8), np.float32))
        labels = json.loads(self.labels.read_text())
        labels["b.npy"] = labels["a.npy"]
        self.labels.write_text(json.dumps(labels))
        self.goal["inputs"]["validation"] = str(other)
        with self.assertRaisesRegex(ValueError, "COCO image ID"):
            _data_identity(self.goal)


    def test_local_search_rejects_new_data_for_a_held_out_image_id(self):
        from xslim.workspace import _local_search

        np.save(self.root / "different.npy", np.zeros((1, 3, 8, 8), np.float32))
        self.goal["inputs"]["validation"] = str(self.listing)
        labels = json.loads(self.labels.read_text())
        labels["different.npy"] = labels["a.npy"]
        self.labels.write_text(json.dumps(labels))
        query = self.root / "search.json"
        query.write_text(json.dumps({"selection": "tensor", "domains": ["x"], "tuning": [{"x": "different.npy"}],
                                     "parameters": {"x": [{"scale": 1, "zero_point": 0}]}}))
        with self.assertRaisesRegex(ValueError, "COCO image ID"):
            _local_search(self.root, {"used": {"local_trials": 0}}, self.goal, query)
