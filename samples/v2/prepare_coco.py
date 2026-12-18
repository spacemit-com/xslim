"""Prepare explicit YOLO letterbox inputs for a COCO annotation subset."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np


def letterbox(image, side):
    h, w = image.shape[:2]
    gain = min(side / h, side / w)
    target = (round(w * gain), round(h * gain))
    left, top = ((side - size) // 2 for size in target)
    resized = cv2.resize(image, target, interpolation=cv2.INTER_LINEAR)
    padded = np.full((side, side, 3), 114, dtype=np.uint8)
    padded[top:top + target[1], left:left + target[0]] = resized
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), [gain, [left, top], [h, w]]


def prepare(images, annotations, output, calibration, tuning, side, seed):
    records = sorted(json.loads(annotations.read_text(encoding="utf-8"))["images"], key=lambda r: r["id"])
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("COCO image IDs must be unique")
    if min(calibration, tuning, side) < 1 or calibration + tuning >= len(records):
        raise ValueError("Use positive counts and reserve an independent validation set")
    random.Random(seed).shuffle(records)
    output.mkdir(parents=True, exist_ok=False)
    labels = {}
    splits = {"calibration": records[:calibration], "tuning": records[calibration:calibration + tuning],
              "validation": records[calibration + tuning:]}
    for split, rows in splits.items():
        files = []
        for record in rows:
            source = (images / record["file_name"]).resolve()
            if images.resolve() not in source.parents:
                raise ValueError("Image path outside the requested directory")
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (record["height"], record["width"]):
                raise ValueError(f"Missing or mismatched image {source.name}")
            tensor, transform = letterbox(image, side)
            name = f"{record['id']:012d}.npy"
            np.save(output / name, tensor, allow_pickle=False)
            labels[name] = {"id": record["id"], "pre": transform, "file_name": record["file_name"],
                            "tensor_sha256": hashlib.sha256(tensor.tobytes()).hexdigest()}
            files.append(name)
        (output / f"{split}.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
    (output / "letterbox.json").write_text(json.dumps(labels, sort_keys=True), encoding="utf-8")
    return {k: len(v) for k, v in splits.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=int, required=True)
    parser.add_argument("--tuning", type=int, required=True)
    parser.add_argument("--side", type=int, default=640)
    parser.add_argument("--seed", type=int, default=220)
    print(json.dumps(prepare(**vars(parser.parse_args()))))
