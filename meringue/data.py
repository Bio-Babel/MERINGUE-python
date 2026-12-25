"""Python-native data loaders for MERINGUE's semantic bundle assets."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

from ._bundle_io import load_bundle
from ._download import resolve_data_path

__all__ = ["load_bundled_dataset", "load_staged_dataset"]


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name or Path(name).name != name or name.endswith(".zip"):
        raise ValueError("Dataset name must be a nonempty bundle stem without path separators or '.zip'")
    return name


def load_bundled_dataset(name: str) -> dict[str, Any] | Any:
    """Load a bundled schema-v1 dataset from package resources.

    Parameters
    ----------
    name : str
        Bundle stem, such as ``'purkinje'`` or ``'reduced_datasets'``.

    Returns
    -------
    dict[str, Any] | Any
        Python-native dictionaries, DataFrames, sparse DataFrames, or Series.
    """
    name = _validate_name(name)
    resource = resources.files("meringue").joinpath("resources", name + ".zip")
    with resources.as_file(resource) as path:
        return load_bundle(path)


def load_staged_dataset(name: str) -> dict[str, Any] | Any:
    """Load a remote dataset through the generated three-tier resolver.

    Parameters
    ----------
    name : str
        Bundle stem declared in ``data_assets.yaml``.

    Returns
    -------
    dict[str, Any] | Any
        Reconstructed Python-native dataset.
    """
    return load_bundle(resolve_data_path(_validate_name(name) + ".zip"))
