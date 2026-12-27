#!/usr/bin/env python3
"""
Generate deterministic Python Zarr interoperability fixtures for Consus.

This script materializes small Zarr v2 and v3 stores on the local filesystem
using zarr-python and NumPy. The generated fixtures are intended for Rust-side
integration tests that validate:

- metadata parsing
- chunk key layout
- codec interoperability
- full-array reads
- partial selection reads

Fixture design constraints:
- deterministic values
- small repository footprint
- explicit dtype/chunk/codec coverage
- no hidden randomness
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import zarr
from numcodecs import GZip
from zarr.codecs import BytesCodec, Crc32cCodec, GzipCodec, ShardingCodec

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "generated"


def reset_output_root() -> None:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


def this_generator() -> dict[str, object]:
    return {
        "script": "generate_fixtures.py",
        "zarr_version": getattr(zarr, "__version__", "unknown"),
        "numpy_version": np.__version__,
    }


def write_manifest(
    generator: dict[str, object], entries: list[dict[str, object]]
) -> None:
    manifest_path = OUTPUT_ROOT / "manifest.json"
    manifest = {"generator": generator, "fixtures": entries}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def int32_grid(shape: tuple[int, ...]) -> np.ndarray:
    total = int(np.prod(shape, dtype=np.int64))
    return np.arange(total, dtype=np.int32).reshape(shape)


def float64_grid(shape: tuple[int, ...]) -> np.ndarray:
    total = int(np.prod(shape, dtype=np.int64))
    base = np.arange(total, dtype=np.float64).reshape(shape)
    return (base * 0.5) - 7.0


def create_v2_uncompressed_i4() -> dict[str, object]:
    fixture_name = "v2_uncompressed_i4"
    store_path = OUTPUT_ROOT / fixture_name
    data = int32_grid((4, 6))

    arr = zarr.open(
        store=str(store_path),
        mode="w",
        zarr_format=2,
        shape=data.shape,
        chunks=(2, 3),
        dtype="<i4",
        compressor=None,
        fill_value=-1,
        order="C",
    )
    arr[:] = data

    return {
        "name": fixture_name,
        "zarr_format": 2,
        "dtype": "<i4",
        "shape": list(data.shape),
        "chunks": [2, 3],
        "fill_value": -1,
        "codec": "none",
        "order": "C",
        "expected": {
            "full": data.reshape(-1).tolist(),
            "selection_rows_1_4_cols_2_6": data[1:4, 2:6].reshape(-1).tolist(),
            "selection_strided": data[::2, 1::2].reshape(-1).tolist(),
        },
    }


def create_v2_gzip_f8() -> dict[str, object]:
    fixture_name = "v2_gzip_f8"
    store_path = OUTPUT_ROOT / fixture_name
    data = float64_grid((5, 4))

    arr = zarr.open(
        store=str(store_path),
        mode="w",
        zarr_format=2,
        shape=data.shape,
        chunks=(2, 2),
        dtype="<f8",
        compressor=GZip(level=1),
        fill_value=0.0,
        order="C",
    )
    arr[:] = data

    return {
        "name": fixture_name,
        "zarr_format": 2,
        "dtype": "<f8",
        "shape": list(data.shape),
        "chunks": [2, 2],
        "fill_value": 0.0,
        "codec": "gzip",
        "codec_configuration": {"level": 1},
        "order": "C",
        "expected": {
            "full": data.reshape(-1).tolist(),
            "selection_rows_1_5_cols_0_4_step_2_2": data[1:5:2, 0:4:2]
            .reshape(-1)
            .tolist(),
        },
    }


def create_v3_uncompressed_i4() -> dict[str, object]:
    fixture_name = "v3_uncompressed_i4"
    store_path = OUTPUT_ROOT / fixture_name
    data = int32_grid((3, 5))

    arr = zarr.open(
        store=str(store_path),
        mode="w",
        zarr_format=3,
        shape=data.shape,
        chunks=(2, 2),
        dtype="int32",
        fill_value=0,
        order="C",
    )
    arr[:] = data

    return {
        "name": fixture_name,
        "zarr_format": 3,
        "dtype": "int32",
        "shape": list(data.shape),
        "chunks": [2, 2],
        "fill_value": 0,
        "codec": "bytes",
        "order": "C",
        "expected": {
            "full": data.reshape(-1).tolist(),
            "selection_rows_0_3_cols_1_5": data[:, 1:5].reshape(-1).tolist(),
            "selection_strided": data[::2, ::2].reshape(-1).tolist(),
        },
    }


def create_v3_gzip_f8() -> dict[str, object]:
    fixture_name = "v3_gzip_f8"
    store_path = OUTPUT_ROOT / fixture_name
    data = float64_grid((4, 4))

    arr = zarr.open(
        store=str(store_path),
        mode="w",
        zarr_format=3,
        shape=data.shape,
        chunks=(2, 2),
        dtype="float64",
        codecs=(
            zarr.codecs.BytesCodec(endian="little"),
            zarr.codecs.GzipCodec(level=1),
        ),
        fill_value=0.0,
        order="C",
    )
    arr[:] = data

    return {
        "name": fixture_name,
        "zarr_format": 3,
        "dtype": "float64",
        "shape": list(data.shape),
        "chunks": [2, 2],
        "fill_value": 0.0,
        "codec": "bytes+gzip",
        "codec_configuration": {
            "bytes": {"endian": "little"},
            "gzip": {"level": 1},
        },
        "order": "C",
        "expected": {
            "full": data.reshape(-1).tolist(),
            "selection_rows_1_4_cols_1_4": data[1:4, 1:4].reshape(-1).tolist(),
            "selection_strided": data[0:4:2, 0:4:2].reshape(-1).tolist(),
        },
    }


def json_values(data: np.ndarray) -> list[object]:
    """The values as a list. JSON has no number for NaN, so that is its name."""
    return ["NaN" if value != value else value for value in data.reshape(-1).tolist()]


def create_v3_with(
    fixture_name: str, data: np.ndarray, fill_value: object, **options: object
) -> dict[str, object]:
    """An array with what `zarr.create_array` has for the options left out."""
    arr = zarr.create_array(
        store=str(OUTPUT_ROOT / fixture_name),
        zarr_format=3,
        shape=data.shape,
        dtype=data.dtype,
        fill_value=fill_value,
        **options,
    )
    arr[:] = data
    return {
        "name": fixture_name,
        "zarr_format": 3,
        "dtype": data.dtype.name,
        "shape": list(data.shape),
        "chunks": list(arr.shards or arr.chunks),
        "inner_chunks": list(arr.chunks),
        "fill_value": fill_value,
        "zarr_version": zarr.__version__,
        "expected": {
            "full": json_values(data),
            "selection_strided": json_values(data[1::2, ::3]),
        },
    }


def create_v3_sharded_f8() -> dict[str, object]:
    data = float64_grid((5, 7))
    # Inner chunks of nothing but the fill value are not in their shard.
    data[:2, 2:4] = 0.0
    return create_v3_with(
        "v3_sharded_f8", data, 0.0, chunks=(2, 2), shards=(4, 4)
    )


def create_v3_sharded_nan_f8() -> dict[str, object]:
    # One shard has one of its four inner chunks, and the other three are not stored.
    data = np.full((5, 7), np.nan)
    data[1, 1] = 1.5
    return create_v3_with(
        "v3_sharded_nan_f8", data, "NaN", chunks=(2, 2), shards=(4, 4)
    )


def create_v3_sharded_index_start_i2() -> dict[str, object]:
    sharding = ShardingCodec(
        chunk_shape=(2, 3),
        codecs=[BytesCodec(endian="big"), GzipCodec(level=1)],
        index_codecs=[BytesCodec(endian="big"), Crc32cCodec()],
        index_location="start",
    )
    return create_v3_with(
        "v3_sharded_index_start_i2",
        int32_grid((5, 7)).astype(np.int16) - 9,
        -1,
        chunks=(4, 6),
        serializer=sharding,
        compressors=None,
        filters=None,
    )


def create_v3_sharded_bool() -> dict[str, object]:
    return create_v3_with(
        "v3_sharded_bool",
        int32_grid((4, 5)) % 3 == 0,
        False,
        chunks=(2, 2),
        shards=(4, 4),
    )


def create_v3_i1() -> dict[str, object]:
    return create_v3_with(
        "v3_i1", int32_grid((3, 5)).astype(np.int8) - 7, 0, chunks=(2, 2)
    )


CREATORS = [
    create_v2_uncompressed_i4,
    create_v2_gzip_f8,
    create_v3_uncompressed_i4,
    create_v3_gzip_f8,
    create_v3_sharded_f8,
    create_v3_sharded_nan_f8,
    create_v3_sharded_index_start_i2,
    create_v3_sharded_bool,
    create_v3_i1,
]


def main() -> None:
    """Generate the fixtures named on the command line, or all of them."""
    names = sys.argv[1:]
    creators = {creator.__name__.removeprefix("create_"): creator for creator in CREATORS}
    if unknown := set(names) - set(creators):
        sys.exit(f"no such fixture: {', '.join(sorted(unknown))}")

    kept = {}
    generator = this_generator()
    if names:
        manifest = json.loads((OUTPUT_ROOT / "manifest.json").read_text("utf-8"))
        # It made the fixtures that stay; an entry can have a version of its own.
        generator = manifest["generator"]
        kept = {entry["name"]: entry for entry in manifest["fixtures"]}
        for name in names:
            shutil.rmtree(OUTPUT_ROOT / name, ignore_errors=True)
    else:
        reset_output_root()

    made = {name: creators[name]() for name in names or creators}
    entries = kept | made
    write_manifest(generator, [entries[name] for name in creators if name in entries])

    print(f"Generated {len(made)} fixtures in {OUTPUT_ROOT}")
    for name in made:
        print(f"- {name}")


if __name__ == "__main__":
    main()
