"""Bounded ONNX reads, referenced ranges and graph-last file publication."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
from math import prod
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from google.protobuf.message import Message
from onnx import TensorProto as T, external_data_helper as data, numpy_helper as nh

# Leave room below protobuf's signed 32-bit ceiling for rewritten nodes and tensor descriptors.
INLINE_LIMIT = 2_000_000_000
_BLOCK_BYTES = 8 << 20


def _tensors(message):
    # Include sparse values/indices, Constant attributes, nested graphs, local functions and training graphs.
    if isinstance(message, T):
        yield message
        return
    for field, value in message.ListFields():
        if field.message_type is not None:
            for child in ((value,) if isinstance(value, Message) else value):
                yield from _tensors(child)


def _external(model):
    return (t for t in _tensors(model) if data.uses_external_data(t))


def has_external_data(model):
    return next(_external(model), None) is not None


def read_header(source):
    """Read the protobuf only. An oversized protobuf already needs offline re-export with external data."""
    if isinstance(source, onnx.ModelProto):
        return source
    if not isinstance(source, (str, Path)):
        raise ValueError("MISSING_INPUTS: supply an ONNX model")
    if Path(source).stat().st_size >= INLINE_LIMIT:
        raise ValueError("UNSUPPORTED_MODEL: ONNX file is too large, export weights as external data first")
    return onnx.load(str(source), load_external_data=False)


def _location(source, info):
    if not isinstance(source, (str, Path)):
        raise ValueError("MISSING_INPUTS: supply the ONNX path to resolve external data")
    base = Path(source).parent
    location = Path(info.location)
    if (not info.location or location.is_absolute() or ".." in location.parts
            or not (base / location).resolve().is_relative_to(base.resolve())):
        raise ValueError(f"Invalid external data location: {info.location!r}")
    return base / location


def external_data_paths(path):
    return {_location(path, data.ExternalDataInfo(t)) for t in _external(read_header(path))}


def _span(source, tensor):
    """Mirror ONNX's default read-to-EOF when length is absent, ignoring unused file prefixes."""
    info = data.ExternalDataInfo(tensor)
    path = _location(source, info)
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected a regular external tensor file: {info.location}")
    offset = info.offset or 0
    available = path.stat().st_size - offset
    length = available if info.length is None else info.length
    if available < 0 or length > available:
        raise ValueError(f"External data range out of bounds for {tensor.name!r}")
    return path, offset, length


def _expanded_size(source, model):
    size = model.ByteSize()
    for tensor in _external(model):
        size += _span(source, tensor)[2]
    return size


def is_large_model(source, model=None):
    if model is None and isinstance(source, (str, Path)) and Path(source).stat().st_size >= INLINE_LIMIT:
        return True
    return _expanded_size(source, read_header(source) if model is None else model) >= INLINE_LIMIT


def _hydrate(source, model):
    for tensor in _external(model):
        data.load_external_data_for_tensor(tensor, str(Path(source).parent))
        tensor.data_location = T.DEFAULT
        del tensor.external_data[:]
    return model


def read_model(source):
    """Preserve the eager API but refuse oversized models before any weight reads."""
    model = read_header(source)
    if is_large_model(source, model):
        raise ValueError("UNSUPPORTED_MODEL: in-memory planning requires a model below 2 GB")
    if has_external_data(model):
        return _hydrate(source, model)
    return model


def _read_chunks(path, offset, length):
    with path.open("rb") as stream:
        stream.seek(offset)
        while length:
            block = stream.read(min(length, _BLOCK_BYTES))
            if not block:
                raise ValueError(f"Unexpected end of external data: {path.name}")
            length -= len(block)
            yield block


def external_fingerprint(source, model):
    """Bind a disk-backed plan to metadata and exact referenced bytes, without expanding the graph."""
    digest = hashlib.sha256(model.SerializeToString(deterministic=True))
    for tensor in _external(model):
        span = _span(source, tensor)
        digest.update(span[2].to_bytes(8, "little"))
        for block in _read_chunks(*span):
            digest.update(block)
    return digest.hexdigest()


def _calibration_files(calibration):
    for item in calibration.get("input_parameters") or []:
        spec = item.get("preprocess_file")
        if spec and ":" in spec:
            yield Path(spec.rsplit(":", 1)[0])
        if item.get("data_list_path"):
            listing = Path(item["data_list_path"])
            yield listing
            if listing.is_file():
                with listing.open(encoding="utf-8") as stream:
                    for line in stream:
                        if line.strip():
                            yield listing.parent / line.strip()


def guard_calibration(cfg, outputs):
    """Only existing destinations can overwrite calibration inputs, including hard links."""
    def identity(path):
        info = os.stat(path)
        return info.st_dev, info.st_ino

    targets = {identity(p) for p in outputs if Path(p).is_file()}
    if targets:
        for item in _calibration_files(cfg.get("calibration_parameters", {})):
            if item.is_file() and identity(item) in targets:
                raise ValueError(f"Output aliases calibration input {item}")


def guard_outputs(source, outputs, *, config=None):
    """Check all paths before touching any of them, including aliases via symlinks and hardlinks."""
    protected = {Path(config)} if isinstance(config, (str, Path)) else set()
    if isinstance(source, (str, Path)):
        protected.update([Path(source), *external_data_paths(source)])
    for path in map(Path, outputs):
        if any(path.resolve() == p.resolve() or (path.exists() and p.exists() and path.samefile(p))
               for p in protected):
            raise ValueError("Output aliases the input configuration, model or its weights")
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Invalid output path: {path}")
        protected.add(path)


def _externalize(tensor, name, position, size):
    # set_external_data needs raw_data, even when the bytes have already been streamed out.
    tensor.raw_data = b""
    data.set_external_data(tensor, name, offset=position, length=size)
    tensor.ClearField("raw_data")


class _ExternalWeights:
    """One fresh staging file, shared by the INT8 encoder and the final graph packer."""

    def __init__(self, source, output, work):
        self.source = source
        self.output = output
        self.path = work / (output.name + ".data")
        self.codes = {}

    def store(self, tensor, blocks):
        with self.path.open("ab") as stream:
            start = stream.tell()
            for block in blocks:
                stream.write(block)
            _externalize(tensor, self.path.name, start, stream.tell() - start)

    def array(self, tensor):
        if not data.uses_external_data(tensor):
            return nh.to_array(tensor)
        source = self.path if tensor == self.codes.get(tensor.name) else self.source
        path, offset, length = _span(source, tensor)
        dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type)).newbyteorder("<")
        if not length or length != prod(tensor.dims) * dtype.itemsize:
            raise ValueError(f"External data length mismatch for {tensor.name!r}")
        return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=tuple(tensor.dims))

    @staticmethod
    def blocks(array):
        """Tile logical C-order rows, splitting even the innermost axis when necessary."""
        capacity = max(1, _BLOCK_BYTES // array.itemsize)
        split = array.ndim - 1
        while split and array.shape[split] <= capacity:
            capacity //= array.shape[split]
            split -= 1
        for outer in np.ndindex(array.shape[:split]):
            prefix = tuple(slice(i, i + 1) for i in outer)
            for start in range(0, array.shape[split], capacity):
                yield prefix + (slice(start, start + capacity),) + (slice(None),) * (array.ndim - 1 - split)

    def store_codes(self, name, shape, blocks):
        tensor = T(name=name, data_type=T.INT8, dims=shape)
        self.store(tensor, blocks)
        self.codes[name] = tensor
        return tensor

    def pack(self, model):
        for tensor in _tensors(model):
            # Attribute tensors need not have unique names. Only skip actual staged references.
            if tensor == self.codes.get(tensor.name):
                continue
            # Shape inference may read small scalars and vectors of any numeric dtype,
            # including FLOAT Resize scales and Range inputs, even through Constant nodes.
            if len(tensor.dims) <= 1 and prod(tensor.dims) <= 128:
                if data.uses_external_data(tensor) and _span(self.source, tensor)[2] <= 2048:
                    data.load_external_data_for_tensor(tensor, str(Path(self.source).parent))
                    tensor.data_location = T.DEFAULT
                    del tensor.external_data[:]
                if not data.uses_external_data(tensor):
                    continue
            if data.uses_external_data(tensor):
                self.store(tensor, _read_chunks(*_span(self.source, tensor)))
                continue
            # Keep small shape and index tensors available to ONNX shape inference.
            if tensor.data_type in (T.INT32, T.INT64, T.BOOL) and tensor.ByteSize() < 1024:
                continue
            if tensor.data_type == T.STRING or not prod(tensor.dims):
                continue
            if tensor.HasField("raw_data"):
                payload = tensor.raw_data
            else:
                # Typed repeated fields are also legal for ONNX numeric initializers.
                payload = nh.from_array(nh.to_array(tensor)).raw_data
                for field in ("float_data", "double_data", "int32_data", "int64_data", "uint64_data"):
                    tensor.ClearField(field)
            self.store(tensor, (payload,))


@contextmanager
def external_weights(source, output):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        yield _ExternalWeights(source, path, Path(tmp))


def _publish(staged, output, sidecar, attachments):
    """Publish the graph last. On error restore prior reports and remove only this run's new sidecar."""
    previous = {}
    installed = None
    try:
        if sidecar.exists():
            # A sidecar may also belong to another graph. Never overwrite or append to it.
            dest = output.parent / sidecar.name
            os.link(sidecar, dest)
            installed = dest
        for idx, (path, content) in enumerate(attachments.items()):
            temp = staged.parent / f"attachment-{idx}"
            temp.write_bytes(content)
            backup = None
            if path.exists():
                backup = staged.parent / f"previous-{idx}"
                os.replace(path, backup)
            previous[path] = backup
            os.replace(temp, path)
        os.replace(staged, output)
    except BaseException:
        for path, backup in previous.items():
            if backup is None:
                path.unlink(missing_ok=True)
            else:
                os.replace(backup, path)
        if installed:
            installed.unlink()
        raise
    return installed


def save_model(model, output, *, external_data="auto", source=None, config=None, attachments=None, external=None,
               full_check=True):
    """Check an immutable graph copy with its sidecar on disk, then commit its outputs."""
    if external is None:
        with external_weights(source, output) as staging:
            return save_model(model, output, external_data=external_data, source=source, config=config,
                              attachments=attachments, external=staging, full_check=full_check)
    path = Path(output)
    if path != external.output:
        raise ValueError("Staging directory belongs to another output")
    if isinstance(external_data, bool):
        external_data = "external" if external_data else "inline"
    if external_data not in ("auto", "inline", "external"):
        raise ValueError("Expected external_data to be auto, inline or external")
    metadata = {Path(k): v for k, v in (attachments or {}).items()}
    large = bool(external.codes) or is_large_model(source, model)
    if large and external_data == "inline":
        raise ValueError("UNSUPPORTED_MODEL: inline output exceeds the in-memory limit")
    split = large or external_data == "external"
    destinations = [path, *metadata]
    if split:
        destinations.append(path.parent / external.path.name)
    guard_outputs(source, destinations, config=config)
    if split:
        model = deepcopy(model)
        external.pack(model)
    elif has_external_data(model):
        model = _hydrate(source, deepcopy(model))
    if model.ByteSize() >= INLINE_LIMIT:
        raise ValueError("UNSUPPORTED_MODEL: graph metadata exceeds the protobuf limit even without external weights")
    staged = external.path.parent / "graph.onnx"
    staged.write_bytes(model.SerializeToString(deterministic=True))
    onnx.checker.check_model(str(staged), full_check=full_check)
    graph_bytes = staged.stat().st_size
    external_bytes = external.path.stat().st_size if external.path.exists() else 0
    sidecar = _publish(staged, path, external.path, metadata)
    return {"model": str(path), "external_data": str(sidecar) if sidecar is not None else None,
            "graph_bytes": graph_bytes, "external_bytes": external_bytes}


def repack_model(source, output, *, external_data="auto", config=None):
    """Copy external tensor spans lazily, or inline a small model for a single-file deployment."""
    return save_model(read_header(source), output, source=source, config=config, external_data=external_data)
