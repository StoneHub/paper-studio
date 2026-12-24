"""Round-trip and validation tests for `.nedw` v1/v2 weights against stock nedo-2026-12-05."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from nedo_paper.nedw import (
    NEDO_DEFORMABLE_LOCAL_PARAM_COUNT,
    NEDO_PARAM_COUNT,
    NEDO_RIGID_PARAM_COUNT,
    NEDW_HEADER_BYTES_V1,
    NEDW_HEADER_BYTES_V2,
    WeightsFormatError,
    canonical_tensor_specs,
    compute_weight_offsets,
    export_nedw_bundle,
    parse_nedw_bytes,
    read_nedw,
    serialize_nedw_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = REPO_ROOT / "assets" / "weights"
STOCK_FP32 = WEIGHTS_DIR / "nedo-2026-12-05.fp32.nedw"
STOCK_FP16 = WEIGHTS_DIR / "nedo-2026-12-05.fp16.nedw"
STOCK_MANIFEST = WEIGHTS_DIR / "nedo-2026-12-05.manifest.json"


def test_canonical_offsets_match_manifest_and_web_sim():
    manifest = json.loads(STOCK_MANIFEST.read_text())
    specs = canonical_tensor_specs()
    offsets = compute_weight_offsets()

    assert offsets["totalParams"] == NEDO_PARAM_COUNT == 113_574
    assert len(specs) == len(manifest["tensors"]) == 24
    for spec, entry in zip(specs, manifest["tensors"]):
        assert spec.name == entry["name"]
        assert list(spec.shape) == entry["shape"]
        assert spec.numel == entry["numel"]
        assert spec.element_offset == entry["elementOffset"]
        assert NEDW_HEADER_BYTES_V1 + spec.element_offset * 4 == entry["fp32ByteOffset"]
        assert NEDW_HEADER_BYTES_V1 + spec.element_offset * 2 == entry["fp16ByteOffset"]

    assert compute_weight_offsets(9, 96, 3, 1)["totalParams"] == NEDO_DEFORMABLE_LOCAL_PARAM_COUNT
    assert compute_weight_offsets(42, 192, 6, 2)["totalParams"] == NEDO_RIGID_PARAM_COUNT


def test_stock_fp32_bit_exact_roundtrip():
    manifest = json.loads(STOCK_MANIFEST.read_text())
    raw = STOCK_FP32.read_bytes()
    assert len(raw) == manifest["artifacts"]["fp32"]["byteLength"] == 454_328
    assert hashlib.sha256(raw).hexdigest() == manifest["artifacts"]["fp32"]["sha256"]

    parsed = read_nedw(STOCK_FP32)
    assert parsed.version == 1
    assert parsed.dtype == "fp32"
    assert parsed.width == 96
    assert parsed.depth == 1
    assert parsed.param_count == NEDO_PARAM_COUNT
    assert parsed.initial_scale == pytest.approx(1e-4, rel=1e-6)
    assert parsed.payload_crc32 == manifest["artifacts"]["fp32"]["payloadCrc32"]

    # Round-trip via unpacked state_dict -> bytes must be bit-identical
    state = parsed.to_state_dict()
    reserialized = serialize_nedw_bytes(
        state,
        dtype="fp32",
        version=1,
        initial_scale=parsed.initial_scale,
    )
    assert reserialized == raw


def test_stock_fp16_bit_exact_roundtrip_and_fp32_to_fp16_conversion():
    manifest = json.loads(STOCK_MANIFEST.read_text())
    raw_fp16 = STOCK_FP16.read_bytes()
    assert len(raw_fp16) == manifest["artifacts"]["fp16"]["byteLength"] == 227_180
    assert hashlib.sha256(raw_fp16).hexdigest() == manifest["artifacts"]["fp16"]["sha256"]

    parsed_fp16 = read_nedw(STOCK_FP16)
    assert parsed_fp16.version == 1
    assert parsed_fp16.dtype == "fp16"
    assert parsed_fp16.payload_crc32 == manifest["artifacts"]["fp16"]["payloadCrc32"]
    assert parsed_fp16.fp16_bits is not None

    # Converting stock FP32 -> FP16 via our serializer must match stock FP16 bit-for-bit!
    parsed_fp32 = read_nedw(STOCK_FP32)
    converted_fp16 = serialize_nedw_bytes(
        parsed_fp32.to_state_dict(),
        dtype="fp16",
        version=1,
        initial_scale=parsed_fp32.initial_scale,
    )
    assert converted_fp16 == raw_fp16
    assert hashlib.sha256(converted_fp16).hexdigest() == manifest["artifacts"]["fp16"]["sha256"]

    # Re-serializing decoded FP16 -> FP16 must also be bit-identical
    roundtrip_fp16 = serialize_nedw_bytes(
        parsed_fp16.fp32,
        dtype="fp16",
        version=1,
        initial_scale=parsed_fp16.initial_scale,
    )
    assert roundtrip_fp16 == raw_fp16


def test_nedw_v2_roundtrip_deformable_v1_and_local():
    stock = read_nedw(STOCK_FP32)
    blob_v2 = serialize_nedw_bytes(
        stock.fp32,
        dtype="fp16",
        version=2,
        model_kind="deformable-v1",
        initial_scale=1e-4,
    )
    assert len(blob_v2) == NEDW_HEADER_BYTES_V2 + NEDO_PARAM_COUNT * 2
    parsed = parse_nedw_bytes(blob_v2)
    assert parsed.version == 2
    assert parsed.model_kind == "deformable-v1"
    assert parsed.dtype == "fp16"
    assert parsed.input_size == 9
    assert parsed.vector_size == 3
    assert parsed.scale_size == 3

    rng = np.random.default_rng(7)
    local_weights = rng.normal(0.0, 0.05, size=NEDO_DEFORMABLE_LOCAL_PARAM_COUNT).astype(np.float32)
    blob_local = serialize_nedw_bytes(
        local_weights,
        dtype="fp32",
        version=2,
        model_kind="deformable-local",
        scale_size=1,
    )
    parsed_local = parse_nedw_bytes(blob_local)
    assert parsed_local.model_kind == "deformable-local"
    assert parsed_local.param_count == NEDO_DEFORMABLE_LOCAL_PARAM_COUNT
    np.testing.assert_array_equal(parsed_local.fp32, local_weights)


def test_export_bundle(tmp_path: Path):
    stock = read_nedw(STOCK_FP32)
    manifest = export_nedw_bundle(
        stock.to_state_dict(),
        tmp_path,
        "paper-test",
        version=1,
        metadata={"gsm": 90},
    )
    assert (tmp_path / "paper-test.fp32.nedw").exists()
    assert (tmp_path / "paper-test.fp16.nedw").exists()
    assert (tmp_path / "paper-test.manifest.json").exists()
    assert manifest["artifacts"]["fp32"]["byteLength"] == 454_328
    assert manifest["artifacts"]["fp16"]["byteLength"] == 227_180
    assert manifest["metadata"] == {"gsm": 90}


def test_corrupted_crc_and_bad_headers_rejected():
    raw = bytearray(STOCK_FP16.read_bytes())
    raw[-1] ^= 0xFF
    with pytest.raises(WeightsFormatError, match="CRC32"):
        parse_nedw_bytes(raw)

    bad_magic = bytearray(STOCK_FP16.read_bytes())
    bad_magic[0:4] = b"NOPE"
    with pytest.raises(WeightsFormatError, match="magic"):
        parse_nedw_bytes(bad_magic)

    bad_ver = bytearray(STOCK_FP16.read_bytes())
    struct.pack_into("<I", bad_ver, 4, 99)
    with pytest.raises(WeightsFormatError, match="version"):
        parse_nedw_bytes(bad_ver)

    with pytest.raises(WeightsFormatError, match="Non-finite"):
        bad_arr = np.zeros(NEDO_PARAM_COUNT, dtype=np.float32)
        bad_arr[42] = np.nan
        serialize_nedw_bytes(bad_arr, dtype="fp32")
