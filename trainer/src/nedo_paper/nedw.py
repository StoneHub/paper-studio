"""Exact reader, writer, validator, and manifest generator for `.nedw` v1/v2 weight files.

Binary layout matches `scottstts/NeDO-Web-Sim` (`nedo-web-sim@0.5.0`, `src/core/weights.ts`)
and `zhojyu/nedo` (`LearnedOptimizer`, Apache-2.0).

Header formats (all little-endian):
  - v1 (32 bytes, `<4sIIIIIfI`):
      0..4   magic = b"NEDW" (0x5744454E)
      4..8   u32 version = 1
      8..12  u32 dtype (0 = fp32, 1 = fp16)
      12..16 u32 width (96)
      16..20 u32 depth (1)
      20..24 u32 paramCount (113574)
      24..28 f32 initialScale (1e-4)
      28..32 u32 payloadCrc32 (IEEE 802.3 CRC32 of raw payload bytes)
  - v2 (64 bytes, `<4sIIIIIfIIIIIIIff`):
      0..32  same as v1 with version = 2
      32..36 u32 modelKind (0 = deformable-v1, 1 = rigid, 2 = deformable-local)
      36..40 u32 inputSize
      40..44 u32 vectorSize
      44..48 u32 scaleSize
      48..52 u32 historyWindow
      52..56 u32 scaleResponse (0 = original, 1 = log_reciprocal)
      56..60 f32 initialRotationalScale
      60..64 f32 scaleCarryRatio
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Literal, Mapping
import zlib

import numpy as np

NEDW_MAGIC = b"NEDW"
NEDW_HEADER_BYTES_V1 = 32
NEDW_HEADER_BYTES_V2 = 64

DTYPE_FP32 = 0
DTYPE_FP16 = 1

NEDO_WIDTH = 96
NEDO_DEPTH = 1
NEDO_INPUT_SIZE = 9
NEDO_VECTOR_SIZE = 3
NEDO_SCALE_SIZE = 3
NEDO_PARAM_COUNT = 113_574
NEDO_LAYER_NORM_EPS = 1e-5
NEDO_MIN_LOG_SCALE = -20.0

NEDO_RIGID_INPUT_SIZE = 42
NEDO_RIGID_WIDTH = 192
NEDO_RIGID_VECTOR_SIZE = 6
NEDO_RIGID_SCALE_SIZE = 2
NEDO_RIGID_HISTORY_WINDOW = 3
NEDO_RIGID_PARAM_COUNT = 455_048
NEDO_DEFORMABLE_LOCAL_PARAM_COUNT = 113_380

ModelKind = Literal["deformable-v1", "rigid", "deformable-local"]
ScaleResponse = Literal["original", "log_reciprocal"]
DTypeName = Literal["fp32", "fp16"]

MODEL_KIND_TO_CODE: dict[ModelKind, int] = {
    "deformable-v1": 0,
    "rigid": 1,
    "deformable-local": 2,
}
CODE_TO_MODEL_KIND: dict[int, ModelKind] = {v: k for k, v in MODEL_KIND_TO_CODE.items()}

SCALE_RESPONSE_TO_CODE: dict[ScaleResponse, int] = {
    "original": 0,
    "log_reciprocal": 1,
}
CODE_TO_SCALE_RESPONSE: dict[int, ScaleResponse] = {v: k for k, v in SCALE_RESPONSE_TO_CODE.items()}

_HEADER_V1_STRUCT = struct.Struct("<4sIIIIIfI")
_HEADER_V2_STRUCT = struct.Struct("<4sIIIIIfIIIIIIIff")
assert _HEADER_V1_STRUCT.size == NEDW_HEADER_BYTES_V1
assert _HEADER_V2_STRUCT.size == NEDW_HEADER_BYTES_V2


class WeightsFormatError(ValueError):
    """Raised when a `.nedw` buffer violates header, shape, finiteness, or CRC32 contracts."""


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    numel: int
    element_offset: int


def canonical_tensor_specs(
    input_size: int = NEDO_INPUT_SIZE,
    width: int = NEDO_WIDTH,
    vector_size: int = NEDO_VECTOR_SIZE,
    scale_size: int = NEDO_SCALE_SIZE,
) -> tuple[TensorSpec, ...]:
    """Canonical 24-tensor depth=1 NeDO layout (row-major [out_features, in_features])."""
    raw: list[tuple[str, tuple[int, ...]]] = [
        ("input_encoder.0.weight", (width, input_size)),
        ("input_encoder.0.bias", (width,)),
        ("input_encoder.2.weight", (width, width)),
        ("input_encoder.2.bias", (width,)),
        ("blocks.0.norm1.weight", (width,)),
        ("blocks.0.norm1.bias", (width,)),
        ("blocks.0.projection.weight", (width, width)),
        ("blocks.0.projection.bias", (width,)),
        ("blocks.0.norm2.weight", (width,)),
        ("blocks.0.norm2.bias", (width,)),
        ("blocks.0.mlp.0.weight", (4 * width, width)),
        ("blocks.0.mlp.0.bias", (4 * width,)),
        ("blocks.0.mlp.2.weight", (width, 4 * width)),
        ("blocks.0.mlp.2.bias", (width,)),
        ("output_norm.weight", (width,)),
        ("output_norm.bias", (width,)),
        ("direction_head.0.weight", (width, width)),
        ("direction_head.0.bias", (width,)),
        ("direction_head.2.weight", (vector_size, width)),
        ("direction_head.2.bias", (vector_size,)),
        ("scale_head.0.weight", (width, width)),
        ("scale_head.0.bias", (width,)),
        ("scale_head.2.weight", (scale_size, width)),
        ("scale_head.2.bias", (scale_size,)),
    ]
    specs: list[TensorSpec] = []
    offset = 0
    for name, shape in raw:
        numel = math.prod(shape)
        specs.append(TensorSpec(name=name, shape=shape, numel=numel, element_offset=offset))
        offset += numel
    return tuple(specs)


V1_TENSOR_SPECS: tuple[TensorSpec, ...] = canonical_tensor_specs()
assert sum(s.numel for s in V1_TENSOR_SPECS) == NEDO_PARAM_COUNT


def compute_weight_offsets(
    input_size: int = NEDO_INPUT_SIZE,
    width: int = NEDO_WIDTH,
    vector_size: int = NEDO_VECTOR_SIZE,
    scale_size: int = NEDO_SCALE_SIZE,
) -> dict[str, int]:
    """Return exact flat element offsets matching `computeNedoWeightOffsets` in `weights.ts`."""
    specs = canonical_tensor_specs(input_size, width, vector_size, scale_size)
    offsets = {spec.name: spec.element_offset for spec in specs}
    offsets["totalParams"] = sum(spec.numel for spec in specs)
    return offsets


@dataclass(frozen=True)
class NedwWeights:
    """Parsed `.nedw` v1 or v2 checkpoint with validated metadata and FP32/FP16 payloads."""

    version: int
    dtype: DTypeName
    model_kind: ModelKind
    input_size: int
    width: int
    depth: int
    vector_size: int
    scale_size: int
    history_window: int
    scale_response: ScaleResponse
    param_count: int
    initial_scale: float
    initial_rotational_scale: float
    scale_carry_ratio: float
    payload_crc32: int
    fp32: np.ndarray  # shape (param_count,), dtype float32
    fp16_bits: np.ndarray | None = None  # shape (param_count,), dtype uint16

    @property
    def tensor_specs(self) -> tuple[TensorSpec, ...]:
        return canonical_tensor_specs(
            input_size=self.input_size,
            width=self.width,
            vector_size=self.vector_size,
            scale_size=self.scale_size,
        )

    def to_state_dict(self) -> dict[str, np.ndarray]:
        """Unpack flat FP32 parameter vector into canonical PyTorch/NeDO tensor dict."""
        return unpack_flat_weights(self.fp32, self.tensor_specs)


def crc32_bytes(data: bytes | memoryview) -> int:
    """Standard IEEE 802.3 CRC32 (matches `crc32Bytes` in `weights.ts`)."""
    return zlib.crc32(data) & 0xFFFFFFFF


def encode_fp32_to_fp16_bits(values: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even FP32 -> FP16 uint16 little-endian bit patterns."""
    arr = np.asarray(values, dtype="<f4")
    if not np.all(np.isfinite(arr)):
        bad = int(np.flatnonzero(~np.isfinite(arr))[0])
        raise WeightsFormatError(f"Non-finite fp32 weight at index {bad}: {arr.flat[bad]}")
    fp16 = arr.astype("<f2")
    if not np.all(np.isfinite(fp16)):
        bad = int(np.flatnonzero(~np.isfinite(fp16))[0])
        raise WeightsFormatError(
            f"Weight overflowed fp16 at index {bad}: {arr.flat[bad]}"
        )
    return fp16.view("<u2").copy()


def decode_fp16_bits_to_fp32(bits: np.ndarray) -> np.ndarray:
    """Decode IEEE-754 uint16 bit patterns to float32 array."""
    u16 = np.asarray(bits, dtype="<u2")
    fp32 = u16.view("<f2").astype("<f4")
    if not np.all(np.isfinite(fp32)):
        bad = int(np.flatnonzero(~np.isfinite(fp32))[0])
        raise WeightsFormatError(f"Non-finite fp16 weight at index {bad}: 0x{int(u16.flat[bad]):04x}")
    return fp32


def pack_state_dict(
    state_dict: Mapping[str, np.ndarray],
    specs: tuple[TensorSpec, ...] = V1_TENSOR_SPECS,
) -> np.ndarray:
    """Flatten canonical tensor dict into a contiguous little-endian float32 1D array."""
    chunks: list[np.ndarray] = []
    missing = [spec.name for spec in specs if spec.name not in state_dict]
    if missing:
        raise WeightsFormatError(f"Missing required tensors: {missing}")
    for spec in specs:
        arr = np.asarray(state_dict[spec.name], dtype="<f4")
        if tuple(arr.shape) != spec.shape:
            raise WeightsFormatError(
                f"Tensor {spec.name!r} shape mismatch: got {tuple(arr.shape)}, expected {spec.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise WeightsFormatError(f"Non-finite values in tensor {spec.name!r}")
        chunks.append(np.ascontiguousarray(arr).reshape(-1))
    return np.concatenate(chunks, axis=0)


def unpack_flat_weights(
    flat: np.ndarray,
    specs: tuple[TensorSpec, ...] = V1_TENSOR_SPECS,
) -> dict[str, np.ndarray]:
    """Slice a flat 1D weight array into canonical named NumPy float32 tensors."""
    arr = np.asarray(flat, dtype=np.float32).reshape(-1)
    expected = sum(s.numel for s in specs)
    if arr.size != expected:
        raise WeightsFormatError(f"Flat weight length {arr.size} != expected {expected}")
    return {
        spec.name: arr[spec.element_offset : spec.element_offset + spec.numel].reshape(spec.shape).copy()
        for spec in specs
    }


def _validate_architecture(
    *,
    version: int,
    model_kind: ModelKind,
    input_size: int,
    width: int,
    depth: int,
    vector_size: int,
    scale_size: int,
    history_window: int,
    param_count: int,
    initial_scale: float,
    initial_rotational_scale: float,
    scale_carry_ratio: float,
) -> tuple[TensorSpec, ...]:
    if version not in (1, 2):
        raise WeightsFormatError(f"Unsupported NEDW version {version} (expected 1 or 2).")
    if depth != 1:
        raise WeightsFormatError(f"Unsupported NEDW depth={depth} (only depth=1 is supported).")
    if version == 1:
        if width != NEDO_WIDTH or param_count != NEDO_PARAM_COUNT:
            raise WeightsFormatError(
                f"Unsupported NEDW v1 architecture: width={width}, depth={depth}, params={param_count} "
                f"(expected width={NEDO_WIDTH}, depth={NEDO_DEPTH}, params={NEDO_PARAM_COUNT})."
            )
    else:
        if model_kind == "rigid":
            if (
                width != NEDO_RIGID_WIDTH
                or vector_size != NEDO_RIGID_VECTOR_SIZE
                or scale_size != NEDO_RIGID_SCALE_SIZE
                or history_window < 1
                or input_size != 6 + 12 * history_window
            ):
                raise WeightsFormatError(
                    f"Unsupported NeDORigid architecture: input={input_size}, width={width}, "
                    f"vec={vector_size}, scale={scale_size}, historyWindow={history_window}."
                )
            if not (math.isfinite(initial_rotational_scale) and initial_rotational_scale > 0.0):
                raise WeightsFormatError(
                    f"Invalid NeDORigid initialRotationalScale={initial_rotational_scale}."
                )
            if not (math.isfinite(scale_carry_ratio) and scale_carry_ratio >= 1.0):
                raise WeightsFormatError(
                    f"Invalid NeDORigid scaleCarryRatio={scale_carry_ratio}."
                )
        elif model_kind == "deformable-local":
            if (
                width != 96
                or input_size != 9
                or vector_size != 3
                or scale_size != 1
                or history_window != 1
            ):
                raise WeightsFormatError(
                    f"Unsupported NeDODeformable local architecture: input={input_size}, "
                    f"width={width}, vec={vector_size}, scale={scale_size}."
                )
        else:
            if (
                width != 96
                or input_size != 9
                or vector_size != 3
                or scale_size != 3
                or history_window != 1
            ):
                raise WeightsFormatError(
                    f"Unsupported NeDODeformable v1 architecture: input={input_size}, "
                    f"width={width}, vec={vector_size}, scale={scale_size}."
                )

    specs = canonical_tensor_specs(input_size, width, vector_size, scale_size)
    expected_params = sum(s.numel for s in specs)
    if param_count != expected_params:
        raise WeightsFormatError(
            f"NEDW paramCount mismatch: got {param_count}, architecture requires {expected_params}."
        )
    if not (math.isfinite(initial_scale) and initial_scale > 0.0):
        raise WeightsFormatError(f"Invalid NEDW initialScale={initial_scale}.")
    return specs


def parse_nedw_bytes(data: bytes | bytearray | memoryview) -> NedwWeights:
    """Parse and strictly validate a `.nedw` v1 or v2 binary buffer."""
    buf = memoryview(data)
    if len(buf) < NEDW_HEADER_BYTES_V1:
        raise WeightsFormatError(
            f"NEDW buffer too small ({len(buf)} bytes; expected at least {NEDW_HEADER_BYTES_V1})."
        )

    magic, version, dtype_code, width, depth, param_count, initial_scale, expected_crc = (
        _HEADER_V1_STRUCT.unpack_from(buf, 0)
    )
    if magic != NEDW_MAGIC:
        raise WeightsFormatError(f"Invalid NEDW header magic: {magic!r} (expected {NEDW_MAGIC!r}).")
    if version not in (1, 2):
        raise WeightsFormatError(f"Unsupported NEDW version {version} (expected 1 or 2).")
    if dtype_code not in (DTYPE_FP32, DTYPE_FP16):
        raise WeightsFormatError(
            f"Unsupported NEDW dtype code {dtype_code} (expected 0=fp32 or 1=fp16)."
        )
    dtype: DTypeName = "fp32" if dtype_code == DTYPE_FP32 else "fp16"

    header_bytes = NEDW_HEADER_BYTES_V1
    model_kind: ModelKind = "deformable-v1"
    input_size = NEDO_INPUT_SIZE
    vector_size = NEDO_VECTOR_SIZE
    scale_size = NEDO_SCALE_SIZE
    history_window = 1
    scale_response: ScaleResponse = "original"
    initial_rotational_scale = 0.0
    scale_carry_ratio = 0.0

    if version == 2:
        header_bytes = NEDW_HEADER_BYTES_V2
        if len(buf) < NEDW_HEADER_BYTES_V2:
            raise WeightsFormatError(
                f"NEDW v2 buffer too small ({len(buf)} bytes; expected at least {NEDW_HEADER_BYTES_V2})."
            )
        (
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            kind_code,
            input_size,
            vector_size,
            scale_size,
            history_window,
            resp_code,
            initial_rotational_scale,
            scale_carry_ratio,
        ) = _HEADER_V2_STRUCT.unpack_from(buf, 0)
        if kind_code not in CODE_TO_MODEL_KIND:
            raise WeightsFormatError(f"Unsupported NEDW v2 modelKind code {kind_code}.")
        model_kind = CODE_TO_MODEL_KIND[kind_code]
        if resp_code not in CODE_TO_SCALE_RESPONSE:
            raise WeightsFormatError(f"Unsupported NEDW v2 scaleResponse code {resp_code}.")
        scale_response = CODE_TO_SCALE_RESPONSE[resp_code]

    _validate_architecture(
        version=version,
        model_kind=model_kind,
        input_size=input_size,
        width=width,
        depth=depth,
        vector_size=vector_size,
        scale_size=scale_size,
        history_window=history_window,
        param_count=param_count,
        initial_scale=initial_scale,
        initial_rotational_scale=initial_rotational_scale,
        scale_carry_ratio=scale_carry_ratio,
    )

    elem_bytes = 4 if dtype == "fp32" else 2
    expected_length = header_bytes + param_count * elem_bytes
    if len(buf) != expected_length:
        raise WeightsFormatError(
            f"NEDW payload size mismatch: got {len(buf)} bytes, expected {expected_length}."
        )

    payload = buf[header_bytes:]
    actual_crc = crc32_bytes(payload)
    if actual_crc != expected_crc:
        raise WeightsFormatError(
            f"NEDW CRC32 checksum mismatch: got 0x{actual_crc:08x}, expected 0x{expected_crc:08x}."
        )

    if dtype == "fp32":
        fp32 = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True)
        if not np.all(np.isfinite(fp32)):
            bad = int(np.flatnonzero(~np.isfinite(fp32))[0])
            raise WeightsFormatError(f"Non-finite fp32 weight at index {bad}.")
        fp16_bits = None
    else:
        fp16_bits = np.frombuffer(payload, dtype="<u2").copy()
        fp32 = decode_fp16_bits_to_fp32(fp16_bits)

    return NedwWeights(
        version=version,
        dtype=dtype,
        model_kind=model_kind,
        input_size=input_size,
        width=width,
        depth=depth,
        vector_size=vector_size,
        scale_size=scale_size,
        history_window=history_window,
        scale_response=scale_response,
        param_count=param_count,
        initial_scale=float(initial_scale),
        initial_rotational_scale=float(initial_rotational_scale),
        scale_carry_ratio=float(scale_carry_ratio),
        payload_crc32=actual_crc,
        fp32=fp32,
        fp16_bits=fp16_bits,
    )


def serialize_nedw_bytes(
    weights: np.ndarray | Mapping[str, np.ndarray],
    *,
    dtype: DTypeName = "fp16",
    version: int = 1,
    model_kind: ModelKind = "deformable-v1",
    input_size: int = NEDO_INPUT_SIZE,
    width: int = NEDO_WIDTH,
    depth: int = NEDO_DEPTH,
    vector_size: int = NEDO_VECTOR_SIZE,
    scale_size: int = NEDO_SCALE_SIZE,
    history_window: int = 1,
    scale_response: ScaleResponse = "original",
    initial_scale: float = 1e-4,
    initial_rotational_scale: float = 0.0,
    scale_carry_ratio: float = 0.0,
) -> bytes:
    """Serialize flat array or canonical state_dict to `.nedw` v1 or v2 binary bytes."""
    specs = canonical_tensor_specs(input_size, width, vector_size, scale_size)
    param_count = sum(s.numel for s in specs)
    _validate_architecture(
        version=version,
        model_kind=model_kind,
        input_size=input_size,
        width=width,
        depth=depth,
        vector_size=vector_size,
        scale_size=scale_size,
        history_window=history_window,
        param_count=param_count,
        initial_scale=initial_scale,
        initial_rotational_scale=initial_rotational_scale,
        scale_carry_ratio=scale_carry_ratio,
    )

    if isinstance(weights, Mapping):
        flat = pack_state_dict(weights, specs)
    else:
        flat = np.asarray(weights, dtype="<f4").reshape(-1)
        if flat.size != param_count:
            raise WeightsFormatError(
                f"Weight array size {flat.size} != architecture paramCount {param_count}."
            )
        if not np.all(np.isfinite(flat)):
            bad = int(np.flatnonzero(~np.isfinite(flat))[0])
            raise WeightsFormatError(f"Non-finite weight at index {bad}.")

    if dtype == "fp32":
        dtype_code = DTYPE_FP32
        payload = np.ascontiguousarray(flat, dtype="<f4").tobytes()
    elif dtype == "fp16":
        dtype_code = DTYPE_FP16
        payload = np.ascontiguousarray(encode_fp32_to_fp16_bits(flat), dtype="<u2").tobytes()
    else:
        raise WeightsFormatError(f"Unsupported dtype {dtype!r} (expected 'fp32' or 'fp16').")

    crc = crc32_bytes(payload)
    if version == 1:
        header = _HEADER_V1_STRUCT.pack(
            NEDW_MAGIC,
            1,
            dtype_code,
            width,
            depth,
            param_count,
            float(initial_scale),
            crc,
        )
    else:
        header = _HEADER_V2_STRUCT.pack(
            NEDW_MAGIC,
            2,
            dtype_code,
            width,
            depth,
            param_count,
            float(initial_scale),
            crc,
            MODEL_KIND_TO_CODE[model_kind],
            input_size,
            vector_size,
            scale_size,
            history_window,
            SCALE_RESPONSE_TO_CODE[scale_response],
            float(initial_rotational_scale),
            float(scale_carry_ratio),
        )
    return header + payload


def read_nedw(path: str | Path) -> NedwWeights:
    """Read and validate a `.nedw` file from disk."""
    return parse_nedw_bytes(Path(path).read_bytes())


def write_nedw(
    path: str | Path,
    weights: np.ndarray | Mapping[str, np.ndarray],
    **kwargs,
) -> Path:
    """Write a validated `.nedw` file to disk and return its Path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = serialize_nedw_bytes(weights, **kwargs)
    out_path.write_bytes(blob)
    return out_path


def export_nedw_bundle(
    weights: np.ndarray | Mapping[str, np.ndarray],
    out_dir: str | Path,
    stem: str,
    *,
    version: int = 1,
    model_kind: ModelKind = "deformable-v1",
    input_size: int = NEDO_INPUT_SIZE,
    width: int = NEDO_WIDTH,
    depth: int = NEDO_DEPTH,
    vector_size: int = NEDO_VECTOR_SIZE,
    scale_size: int = NEDO_SCALE_SIZE,
    history_window: int = 1,
    scale_response: ScaleResponse = "original",
    initial_scale: float = 1e-4,
    initial_rotational_scale: float = 0.0,
    scale_carry_ratio: float = 0.0,
    metadata: dict | None = None,
) -> dict:
    """Write `<stem>.fp32.nedw`, `<stem>.fp16.nedw`, and `<stem>.manifest.json`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    common = dict(
        version=version,
        model_kind=model_kind,
        input_size=input_size,
        width=width,
        depth=depth,
        vector_size=vector_size,
        scale_size=scale_size,
        history_window=history_window,
        scale_response=scale_response,
        initial_scale=initial_scale,
        initial_rotational_scale=initial_rotational_scale,
        scale_carry_ratio=scale_carry_ratio,
    )
    fp32_bytes = serialize_nedw_bytes(weights, dtype="fp32", **common)
    fp16_bytes = serialize_nedw_bytes(weights, dtype="fp16", **common)

    fp32_path = out / f"{stem}.fp32.nedw"
    fp16_path = out / f"{stem}.fp16.nedw"
    manifest_path = out / f"{stem}.manifest.json"
    fp32_path.write_bytes(fp32_bytes)
    fp16_path.write_bytes(fp16_bytes)

    header_bytes = NEDW_HEADER_BYTES_V1 if version == 1 else NEDW_HEADER_BYTES_V2
    specs = canonical_tensor_specs(input_size, width, vector_size, scale_size)
    manifest = {
        "format": "NEDW",
        "version": version,
        "checkpoint": stem,
        "license": "Apache-2.0",
        "network": {
            "modelKind": model_kind,
            "inputSize": input_size,
            "width": width,
            "depth": depth,
            "vectorSize": vector_size,
            "scaleSize": scale_size,
            "historyWindow": history_window,
            "scaleResponse": scale_response,
            "initialScale": initial_scale,
            "paramCount": sum(s.numel for s in specs),
            "layerNormEps": NEDO_LAYER_NORM_EPS,
            "minLogScale": NEDO_MIN_LOG_SCALE,
        },
        "artifacts": {
            "fp32": {
                "file": fp32_path.name,
                "byteLength": len(fp32_bytes),
                "sha256": hashlib.sha256(fp32_bytes).hexdigest(),
                "payloadCrc32": crc32_bytes(fp32_bytes[header_bytes:]),
            },
            "fp16": {
                "file": fp16_path.name,
                "byteLength": len(fp16_bytes),
                "sha256": hashlib.sha256(fp16_bytes).hexdigest(),
                "payloadCrc32": crc32_bytes(fp16_bytes[header_bytes:]),
            },
        },
        "tensors": [
            {
                "name": s.name,
                "shape": list(s.shape),
                "numel": s.numel,
                "elementOffset": s.element_offset,
                "fp32ByteOffset": header_bytes + s.element_offset * 4,
                "fp16ByteOffset": header_bytes + s.element_offset * 2,
            }
            for s in specs
        ],
    }
    if metadata:
        manifest["metadata"] = metadata
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
