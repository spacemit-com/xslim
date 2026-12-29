"""Rebuild approved ONNX transformations from a source and frozen tensor deltas."""
import hashlib
from pathlib import Path

import onnx

from .mixed import atomic_write, write_json
from .policy import load_json
from .precision import read_model


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def _serialize(message):
    return message.SerializeToString(deterministic=True)


def freeze(root, source, plan, report, model):
    """Keep transformed graph plus only changed initializers, never read the candidate on replay."""
    original = {w.name: w for w in source.graph.initializer}
    layout = onnx.ModelProto()
    layout.CopyFrom(model)
    del layout.graph.initializer[:]
    inherited = []
    for pos, weight in enumerate(model.graph.initializer):
        if weight.name in original and original[weight.name] == weight:
            inherited.append([pos, weight.name])
        else:
            layout.graph.initializer.append(weight)
    atomic_write(root / "frozen.pb", _serialize(layout))
    write_json(root / "precision_plan.json", plan)
    write_json(root / "precision_report.json", report)
    v3 = plan["schema_version"] == 3
    route = {"modes": plan["modes"], "target_opset": plan["target_opset"]} if v3 else {"int8_mode": plan["int8_mode"]}
    write_json(root / "config.resolved.json", {
        "schema_version": plan["schema_version"], **route, "plan_digest": plan["digest"],
        "decisions": [{"id": n["id"], "mode": n["precision"],
                       **({"profile": n["profile"], "use": n["use"]} if v3 else {})} for n in plan["nodes"]],
        "regions": report.get("regions", []), "parameters": "frozen.pb",
    })
    names = ["frozen.pb", "precision_plan.json", "precision_report.json", "config.resolved.json"]
    manifest = {"schema_version": 1, "source_sha256": plan["fingerprint"], "plan_digest": plan["digest"],
                "model_sha256": hashlib.sha256(_serialize(model)).hexdigest(),
                "inherited": inherited, "files": {name: sha256_file(root / name) for name in names}}
    if v3:
        manifest.update(schema_version=2, build_digest=report["build_digest"])
    write_json(root / "manifest.json", manifest)
    return manifest


def checked_manifest(path, *, require_model=True):
    path = Path(path)
    manifest = load_json(path)
    required = {"frozen.pb", "precision_plan.json", "precision_report.json", "config.resolved.json"}
    if manifest.get("schema_version") not in (1, 2) or set(manifest.get("files", {})) != required:
        raise ValueError("EVIDENCE_MISMATCH: invalid frozen file list")
    files = dict(manifest["files"])
    if require_model:
        files["model.onnx"] = manifest["model_sha256"]
    for name, expected in files.items():
        if sha256_file(path.parent / name) != expected:
            raise ValueError(f"EVIDENCE_MISMATCH: changed {name}")
    return manifest


def replay(manifest_path, source, output):
    path = Path(manifest_path)
    manifest = checked_manifest(path, require_model=False)
    out = Path(output)
    if out.exists() or out.is_symlink():
        raise ValueError("Choose a new path for the replayed model")
    original = read_model(source)
    if hashlib.sha256(_serialize(original)).hexdigest() != manifest["source_sha256"]:
        raise ValueError("EVIDENCE_MISMATCH: original graph or external weights changed")
    weights = {w.name: w for w in original.graph.initializer}
    restored = onnx.load_model_from_string((path.parent / "frozen.pb").read_bytes())
    # Repeated protobuf insertion is quadratic for large networks.
    retained = dict(manifest["inherited"])
    changed = iter(restored.graph.initializer)
    size = len(retained) + len(restored.graph.initializer)
    ordered = [weights[retained[i]] if i in retained else next(changed) for i in range(size)]
    del restored.graph.initializer[:]
    restored.graph.initializer.extend(ordered)
    onnx.checker.check_model(restored, full_check=True)
    data = _serialize(restored)
    if hashlib.sha256(data).hexdigest() != manifest["model_sha256"]:
        raise ValueError("EVIDENCE_MISMATCH: frozen reconstruction differs from selected model")
    atomic_write(out, data)
    return {"model": str(out), "model_sha256": manifest["model_sha256"], "rebuilt": True}
