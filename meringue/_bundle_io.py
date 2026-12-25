"""Build and load versioned, Python-native MERINGUE data bundles (schema v1)."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import mmread

__all__ = ["SCHEMA_VERSION", "build_bundle", "load_bundle", "bundle_sha256"]

SCHEMA_VERSION = 1


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_bundle(source_dir: str | Path, output: str | Path) -> Path:
    """Package a semantic R export directory into a deterministic ZIP bundle.

    Parameters
    ----------
    source_dir : str | Path
        Directory containing ``metadata.json`` and exported components.
    output : str | Path
        Destination ``.zip`` file.

    Returns
    -------
    Path
        Path to the completed bundle.
    """
    source = Path(source_dir)
    output = Path(output)
    metadata_bytes = (source / "metadata.json").read_bytes()
    metadata = json.loads(metadata_bytes)
    if metadata["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema version: {metadata['schema_version']}")

    files = sorted(path for path in source.rglob("*") if path.is_file())
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in files:
            rel = path.relative_to(source).as_posix()
            data = path.read_bytes()
            if path.suffix in {".csv", ".mtx"}:
                data = gzip.compress(data, compresslevel=6, mtime=0)
            info = zipfile.ZipInfo(rel if rel == "metadata.json" else rel + ".gz", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    return output


def _read_bytes(archive: zipfile.ZipFile, rel: str) -> bytes:
    try:
        data = archive.read(rel + ".gz")
    except KeyError:
        data = archive.read(rel)
    if rel.endswith((".csv", ".mtx")):
        return gzip.decompress(data)
    return data


def _read_csv(archive: zipfile.ZipFile, rel: str, na_token: str, **kwargs: Any) -> pd.DataFrame:
    data = _read_bytes(archive, rel)
    return pd.read_csv(
        io.BytesIO(data), keep_default_na=False, na_values=[na_token],
        **kwargs,
    )


def _load_schema(archive: zipfile.ZipFile, schema: dict[str, Any]) -> Any:
    kind = schema["kind"]
    if kind == "list":
        return {entry["name"]: _load_schema(archive, entry["schema"]) for entry in schema["entries"]}

    rel = schema["file"]
    if kind == "sparse_matrix":
        matrix = mmread(io.BytesIO(_read_bytes(archive, rel)), spmatrix=True).tocsr()
        if matrix.shape != (schema["n_rows"], schema["n_columns"]):
            raise ValueError(f"Sparse shape mismatch for {rel}: {matrix.shape}")
        sidecar = schema.get("nonfinite")
        if sidecar:
            entries = _read_csv(archive, sidecar["file"], "", dtype={"row": "int64", "column": "int64", "kind": object})
            if len(entries) != sidecar["n_entries"]:
                raise ValueError(f"Sparse nonfinite count mismatch for {rel}")
            values = entries["kind"].map({"na": np.nan, "inf": np.inf, "-inf": -np.inf})
            if not entries["kind"].isin(["na", "inf", "-inf"]).all():
                raise ValueError(f"Unknown sparse nonfinite kind for {rel}")
            matrix = matrix.tolil()
            matrix[entries["row"].to_numpy() - 1, entries["column"].to_numpy() - 1] = values.to_numpy()
            matrix = matrix.tocsr()
        return pd.DataFrame.sparse.from_spmatrix(matrix)
    if kind in {"matrix", "data_frame"}:
        index_column = schema["index_column"]
        dtype = {index_column: object} if index_column else {}
        if kind == "data_frame":
            dtype.update({column["name"]: object for column in schema["columns"] if column["kind"] == "factor"})
        frame = _read_csv(archive, rel, schema["na_token"], dtype=dtype)
        if index_column:
            frame = frame.set_index(index_column)
            frame.index.name = None
        elif kind == "data_frame":
            # R data frames always have row names; compact row names are the
            # decimal strings 1..n and remain valid character-index keys.
            frame.index = pd.Index([str(i) for i in range(1, len(frame) + 1)], name=None)
        expected = (schema["n_rows"], schema["n_columns"])
        if frame.shape != expected:
            raise ValueError(f"Table shape mismatch for {rel}: {frame.shape} != {expected}")
        if kind == "data_frame":
            for column in schema["columns"]:
                name = column["name"]
                if column["kind"] == "factor":
                    frame[name] = pd.Categorical(frame[name], categories=column["levels"], ordered=column["ordered"])
                else:
                    dtype_name = column["dtype"]
                    if dtype_name == "boolean":
                        frame[name] = frame[name].astype("boolean")
                    else:
                        frame[name] = frame[name].astype(dtype_name)
        return frame
    if kind == "vector":
        frame = _read_csv(archive, rel, schema["na_token"], dtype={"value": object})
        if len(frame) != schema["n_rows"]:
            raise ValueError(f"Vector length mismatch for {rel}")
        values = frame["value"]
        if schema["vector_kind"] == "factor":
            values = pd.Categorical(values, categories=schema["levels"], ordered=schema["ordered"])
            series = pd.Series(values, dtype=values.dtype)
        else:
            dtype_name = schema["dtype"]
            series = values.astype("boolean" if dtype_name == "boolean" else dtype_name)
        # Names are exported in metadata because writing them as CSV columns would
        # change the R vector's values. The metadata loader restores them below.
        return series
    raise ValueError(f"Unknown component kind: {kind}")


def _restore_names(value: Any, schema: dict[str, Any]) -> Any:
    """Restore identifiers saved alongside semantic values in metadata."""
    if schema["kind"] == "list":
        for entry in schema["entries"]:
            _restore_names(value[entry["name"]], entry["schema"])
        return value
    if schema["kind"] == "sparse_matrix":
        value.index = pd.Index(schema["row_ids"], name=None)
        value.columns = pd.Index(schema["column_ids"], name=None)
    elif schema["kind"] == "vector":
        if schema.get("name_ids"):
            value.index = pd.Index(schema["name_ids"], name=None)
    return value


def load_bundle(path: str | Path) -> dict[str, Any] | Any:
    """Load a bundle into dictionaries, DataFrames, categorical Series, and sparse DataFrames.

    Parameters
    ----------
    path : str | Path
        Bundle ZIP path.

    Returns
    -------
    dict[str, Any] | Any
        Reconstructed Python-native data. Sparse R matrices become DataFrames
        backed by SciPy sparse columns, preserving row and column identifiers.
    """
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        if metadata["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema version: {metadata['schema_version']}")
        schema = metadata["schema"]
        if schema["kind"] == "list":
            value = _load_schema(archive, schema)
            _restore_names(value, schema)
        else:
            value = _load_schema(archive, schema)
            _restore_names(value, schema)
    return value


def bundle_sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of a bundle without loading its contents."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path = build_bundle(args.source_dir, args.output)
    print(f"{path}\t{bundle_sha256(path)}")


if __name__ == "__main__":
    main()
