# Copyright (c) 2026 SpacemiT. All rights reserved.
"""COCO bbox AP for already decoded YOLO boxes and 80 class probabilities."""

from contextlib import redirect_stdout
import hashlib
import io
import math

import numpy as np

from .policy import load_json

# YOLO indexes the 80 categories consecutively. COCO instance category IDs have gaps.
_CATEGORY_IDS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)
_PRE_NMS = 30000


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _records(data, field):
    if not isinstance(data, dict) or not isinstance(data.get(field), list):
        raise ValueError(f"Missing COCO {field}")
    for record in data[field]:
        if not isinstance(record, dict) or type(record.get("id")) is not int:
            raise ValueError(f"Invalid COCO {field} id")
        yield record


def _ground_truth(path, labels):
    if not path:
        raise ValueError("MISSING_INPUTS: detection.coco_bbox requires inputs.annotations")
    selected = {}
    for name, label in labels.items():
        if not isinstance(label, dict) or type(label.get("id")) is not int or label["id"] < 0:
            raise ValueError(f"Invalid COCO image id for {name}")
        if label["id"] in selected:
            raise ValueError(f"Ambiguous duplicate image id for {name}")
        selected[label["id"]] = name

    dataset = load_json(path)
    categories = list(_records(dataset, "categories"))
    if sorted(c["id"] for c in categories) != list(_CATEGORY_IDS):
        raise ValueError("Expected the 80 distinct COCO instance category IDs")
    images = {}
    for image in _records(dataset, "images"):
        key = image["id"]
        if key not in selected:
            continue
        if key in images:
            raise ValueError(f"Ambiguous duplicate COCO image id {key}")
        name = selected[key]
        label = labels[name]
        if label.get("npy", name) != name or ("file_name" in label and label["file_name"] != image.get("file_name")):
            raise ValueError(f"Mismatched filename for {name}")
        pre = label.get("pre")
        if not isinstance(pre, list) or len(pre) != 3:
            raise ValueError(f"Expected pre=[gain,[left,top],[height,width]] for {name}")
        gain, pad, size = pre
        if (not _number(gain) or gain <= 0 or not isinstance(pad, list) or len(pad) != 2
                or any(type(v) is not int or v < 0 for v in pad)
                or size != [image.get("height"), image.get("width")]
                or any(type(v) is not int or v < 1 for v in size)):
            raise ValueError(f"Invalid letterbox transform or original dimensions for {name}")
        images[key] = image
    if images.keys() != selected.keys():
        raise ValueError("Missing selected COCO image id in annotations")

    boxes = {}
    for ann in _records(dataset, "annotations"):
        if type(ann.get("image_id")) is not int:
            raise ValueError("Invalid COCO annotation image_id")
        if ann["image_id"] not in selected:
            continue
        box = ann.get("bbox")
        if (ann["id"] <= 0 or ann["id"] in boxes or type(ann.get("category_id")) is not int
                or ann["category_id"] not in _CATEGORY_IDS or type(ann.get("iscrowd")) is not int
                or ann["iscrowd"] not in (0, 1) or not _number(ann.get("area")) or ann["area"] <= 0
                or not isinstance(box, list) or len(box) != 4 or not all(map(_number, box)) or min(box[2:]) <= 0):
            raise ValueError(f"Invalid or duplicate COCO bbox annotation {ann['id']}")
        boxes[ann["id"]] = ann
    if not any(not a["iscrowd"] for a in boxes.values()):
        raise ValueError("No non-crowd COCO ground truth in this split")
    return {"images": list(images.values()), "categories": categories, "annotations": list(boxes.values())}


def _nms(boxes, scores, classes, nms, max_det):
    # Match evaluation-time float32 coordinate offsets and score ordering. Also mask
    # unlike classes explicitly for coordinates exceeding the usual 7680-pixel range.
    shifted = boxes + classes.astype(np.float32)[:, None] * 7680.0
    x1, y1, x2, y2 = shifted.T
    area = np.maximum(0., x2 - x1) * np.maximum(0., y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size and len(keep) < max_det:
        i, rest = int(order[0]), order[1:]
        keep.append(i)
        widths = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        heights = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        intersection = np.maximum(0., widths) * np.maximum(0., heights)
        iou = intersection / (area[i] + area[rest] - intersection + 1e-7)
        order = rest[(classes[rest] != classes[i]) | (iou <= nms)]
    return keep


def _decode(values, label, conf, nms, max_det):
    if (values.ndim != 3 or values.shape[0] != 1 or values.shape[1:].count(84) != 1
            or not values.size or values.dtype not in (np.float16, np.float32)):
        raise ValueError("Expected one decoded YOLO floating [1,84,N] or [1,N,84] output with unambiguous axes")
    pred = values[0].astype(np.float32, copy=False)
    if pred.shape[0] == 84:
        pred = pred.T
    probabilities = pred[:, 4:]
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Expected 80 decoded YOLO probabilities in [0,1]")
    indices, classes = np.where(probabilities > conf)
    if not len(indices):
        return []
    scores = probabilities[indices, classes]
    if scores.size > _PRE_NMS:
        keep = np.argpartition(scores, -_PRE_NMS)[-_PRE_NMS:]
        scores, indices, classes = scores[keep], indices[keep], classes[keep]
    centers, half_size = pred[indices, :2], pred[indices, 2:4] * 0.5
    boxes = np.concatenate((centers - half_size, centers + half_size), axis=1)
    keep = _nms(boxes, scores, classes, nms, max_det)
    boxes = boxes[keep]
    gain, (left, top), (h, w) = label["pre"]
    boxes[:, ::2] = np.clip((boxes[:, ::2] - left) / gain, 0., float(w))
    boxes[:, 1::2] = np.clip((boxes[:, 1::2] - top) / gain, 0., float(h))
    results = []
    for (x1, y1, x2, y2), i in zip(boxes.tolist(), keep):
        if x2 > x1 and y2 > y1:
            results.append({"image_id": label["id"], "category_id": _CATEGORY_IDS[classes[i]],
                            "bbox": [round(v, 3) for v in (x1, y1, x2 - x1, y2 - y1)],
                            "score": round(float(scores[i]), 6)})
    return results


class CocoBbox:
    """Collect predictions in the existing paired ORT loop, then score each full split."""

    def __init__(self, inputs, labels, conf, nms, max_det):
        if inputs.get("format") not in ("npy", None):
            raise ValueError("detection.coco_bbox requires one NPY image per case")
        if conf >= 1 or max_det > _PRE_NMS:
            raise ValueError(f"Require conf < 1 and max_det <= {_PRE_NMS}")
        self.dataset = _ground_truth(inputs.get("annotations"), labels)
        self.options = {"conf": conf, "nms": nms, "max_det": max_det}
        self.baseline, self.candidate = [], []

    def start(self):
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError as exc:
            raise RuntimeError("detection.coco_bbox requires pycocotools. Install with pip install pycocotools") from exc
        self.evaluate = COCOeval
        self.gt = COCO()
        self.gt.dataset = self.dataset
        with redirect_stdout(io.StringIO()):
            self.gt.createIndex()

    def add(self, label, image, reference, candidate):
        if image.dtype != np.float32 or image.ndim != 4 or image.shape[:2] != (1, 3):
            raise ValueError("Expected a single RGB FP32 NCHW image")
        if image.min() < 0 or image.max() > 1:
            raise ValueError("Expected a YOLO input normalized to [0,1]")
        if "tensor_sha256" in label and hashlib.sha256(image.tobytes()).hexdigest() != label["tensor_sha256"]:
            raise ValueError("Cached tensor does not match the labeled image")
        gain, pad, (h, w) = label["pre"]
        height, width = image.shape[-2:]
        expected = min(height / h, width / w)
        if (not math.isclose(gain, expected, rel_tol=1e-6) or
                pad != [(width - round(w * expected)) // 2, (height - round(h * expected)) // 2]):
            raise ValueError("Letterbox gain or padding does not match input size")
        self.baseline.extend(_decode(reference, label, **self.options))
        self.candidate.extend(_decode(candidate, label, **self.options))

    def score(self, predictions):
        if not predictions:
            return {"ap": 0., "ap50": 0., "ap75": 0., "detections": 0}
        with redirect_stdout(io.StringIO()):
            ev = self.evaluate(self.gt, self.gt.loadRes(predictions), "bbox")
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        ap, ap50, ap75 = map(float, ev.stats[:3])
        if not all(0 <= v <= 1 for v in (ap, ap50, ap75)):
            raise ValueError("COCO AP is undefined for this split")
        return {"ap": ap, "ap50": ap50, "ap75": ap75, "detections": len(predictions)}

    def finish(self, max_drop):
        if not self.baseline:
            raise ValueError("COCO reference produced no detections")
        baseline, candidate = self.score(self.baseline), self.score(self.candidate)
        drop = baseline["ap"] - candidate["ap"]
        return {"baseline": baseline["ap"], "candidate": candidate["ap"], "drop": drop,
                "baseline_details": baseline, "candidate_details": candidate, "postprocessing": self.options,
                "passed": bool(self.candidate) and drop <= max_drop}
