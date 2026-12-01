"""Download TCGA benchmark cohorts and restore the supplement's expression inputs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import h5py
import pandas as pd

SCHEMA = "tcga-benchmark-hdf5-v1"
DEFAULT_MANIFEST_URL = (
    "https://github.com/Omics-Data-Synthesis/SyNG-BTS/releases/download/"
    "data-tcga-benchmark-v1.0/manifest.json"
)
VALID_MODALITIES = ("mirna", "rnaseq")


def tcga_cache_dir() -> Path:
    """Return the TCGA cache root under SYNG_BTS_CACHE_DIR or ~/.cache/syng-bts."""
    return (
        Path(os.environ.get("SYNG_BTS_CACHE_DIR", Path.home() / ".cache/syng-bts"))
        / "tcga"
    )


def clear_tcga_cache() -> None:
    """Remove downloaded benchmark manifests and assets from the active cache."""
    target = tcga_cache_dir() / SCHEMA
    if target.exists():
        shutil.rmtree(target)


@contextmanager
def _temporary_file(directory: Path) -> Iterator[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _manifest(url: str, *, force: bool = False) -> tuple[dict, Path]:
    # Each immutable release or mirror gets an independent offline cache.
    directory = tcga_cache_dir() / SCHEMA / hashlib.sha256(url.encode()).hexdigest()
    path = directory / "manifest.json"
    cached = path.is_file() and not force
    if cached:
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
    data = json.loads(payload)
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"Expected a {SCHEMA} manifest at {url}")
    if not data.get("release") or not isinstance(data.get("datasets"), list):
        raise ValueError(f"Missing release or dataset inventory in {url}")
    files = set()
    identities = set()
    for entry in data["datasets"]:
        name = entry["file"]
        identity = (entry["dataset_id"], entry["modality"])
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+\.h5", name)
            or not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])
            or entry["size_bytes"] <= 0
            or entry["modality"] not in VALID_MODALITIES
            or identity in identities
            or name in files
        ):
            raise ValueError(f"Invalid or duplicate asset in {url}: {name}")
        identities.add(identity)
        files.add(name)
    if not cached:
        with _temporary_file(directory) as tmp:
            tmp.write_bytes(payload)
            tmp.replace(path)
    return data, directory


def _validate_modality(modality: str) -> None:
    if modality not in VALID_MODALITIES:
        raise ValueError(
            f"Unknown modality {modality!r}. Choose from {VALID_MODALITIES}."
        )


def list_tcga_datasets(
    *, short: bool = False, modality: str = "mirna", manifest_url: str | None = None
) -> list[str]:
    """List full dataset IDs, or short cohort codes, for one modality."""
    _validate_modality(modality)
    data, _ = _manifest(manifest_url or DEFAULT_MANIFEST_URL)
    field_name = "cohort" if short else "dataset_id"
    return sorted(
        {e[field_name] for e in data["datasets"] if e["modality"] == modality}
    )


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asset(entry: dict, url: str, directory: Path, force: bool = False) -> Path:
    path = directory / entry["file"]
    if path.exists() and not force:
        if (
            path.stat().st_size == entry["size_bytes"]
            and _digest(path) == entry["sha256"]
        ):
            return path
        raise ValueError(f"Checksum mismatch for {path}. Use force=True to redownload.")
    source = urljoin(url, entry["file"])
    with _temporary_file(directory) as tmp:
        for _ in range(2):
            deadline = time.monotonic() + 3600
            with (
                urllib.request.urlopen(source, timeout=60) as response,
                tmp.open("wb") as out,
            ):
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Download exceeded one hour: {source}")
                    out.write(chunk)
            if (
                tmp.stat().st_size == entry["size_bytes"]
                and _digest(tmp) == entry["sha256"]
            ):
                tmp.replace(path)
                return path
    raise ValueError(f"Checksum mismatch after retry for {source}")


@dataclass(frozen=True, repr=False)
class Subset:
    """Expression (samples × markers), aligned group values, and source metadata."""

    expression: pd.DataFrame
    groups: pd.Series | None
    metadata: dict[str, Any]


def _subset(group: h5py.Group) -> Subset:
    index = (
        pd.Index(group["sample_ids"].asstr()[:], name="Sample")
        if "sample_ids" in group
        else None
    )
    frame = pd.DataFrame(
        group["expression"][:], columns=group["markers"].asstr()[:], index=index
    )
    labels = (
        pd.Series(group["groups"][:], index=frame.index, name="groups")
        if "groups" in group
        else None
    )
    metadata = dict(group.attrs)
    if "AE_head_num" in metadata:
        metadata["AE_head_num"] = int(metadata["AE_head_num"])
    return Subset(frame, labels, metadata)


Config = tuple[str, str, str, int | None]


@dataclass
class TCGADataset:
    """One benchmark cohort. Configuration keys are (normalization, model, off_aug, AE_head_num)."""

    name: str
    modality: str
    cancer_type: str
    clinical_variable: str
    raw: Subset = field(repr=False)
    processed: dict[str, Subset] = field(repr=False)
    synthetic: dict[Config, Subset] = field(repr=False)

    @property
    def configurations(self) -> list[Config]:
        """List the available generated configurations for this cohort."""
        return list(self.synthetic)

    @property
    def group_labels(self) -> list:
        """Return the observed empirical group values."""
        groups = self.real()[1]
        return [] if groups is None else groups.dropna().unique().tolist()

    def real(
        self, normalization: str = "DESeq"
    ) -> tuple[pd.DataFrame, pd.Series | None]:
        """Select a stage 03 empirical matrix. The raw-count table is available as raw."""
        key = "raw" if normalization == "raw_norm" else normalization
        if key not in self.processed:
            raise ValueError(
                f"Unknown normalization {key!r}. Choose from {list(self.processed)}."
            )
        sub = self.processed[key]
        return sub.expression, sub.groups

    def synth(
        self,
        normalization: str = "DESeq",
        model: str | None = None,
        off_aug: str | None = None,
        *,
        AE_head_num: int | None = None,
    ) -> tuple[pd.DataFrame, pd.Series | None]:
        """Select a generated matrix. The default uses the lowest available KL weight."""
        norm = "raw" if normalization == "raw_norm" else normalization
        candidates = [
            key
            for key in self.synthetic
            if key[0] == norm and key[2] == (off_aug or "none")
        ]
        if model is None and candidates:
            model = min(
                (key[1] for key in candidates), key=lambda m: int(m.rsplit("-", 1)[1])
            )
        if model is not None:
            candidates = [
                key for key in candidates if key[1] == model.replace("_", "-")
            ]
        if AE_head_num is not None:
            candidates = [key for key in candidates if key[3] == AE_head_num]
        if len(candidates) != 1:
            raise ValueError(f"Select one configuration from {self.configurations}")
        sub = self.synthetic[candidates[0]]
        return sub.expression, sub.groups


def _check_identity(h5: h5py.File, entry: dict) -> None:
    if h5.attrs.get("schema") != SCHEMA or any(
        h5.attrs.get(k) != entry[k] for k in ("dataset_id", "cohort", "modality")
    ):
        raise ValueError(
            f"HDF5 schema or dataset identity disagrees with manifest: {entry['file']}"
        )


def _tables(h5: h5py.File) -> Iterator[h5py.Group]:
    yield from h5["processed"].values()
    for norm in h5["generated"].values():
        for model in norm.values():
            yield from model.values()


def load_tcga_dataset(
    name: str,
    *,
    force: bool = False,
    modality: str = "mirna",
    manifest_url: str | None = None,
) -> TCGADataset:
    """Load one cohort by full ID or short code, verifying its size and SHA-256."""
    url = manifest_url or DEFAULT_MANIFEST_URL
    _validate_modality(modality)
    data, directory = _manifest(url, force=force)
    entries = [e for e in data["datasets"] if e["modality"] == modality]
    matches = [e for e in entries if name in (e["cohort"], e["dataset_id"])]
    if len(matches) != 1:
        raise ValueError(
            f"Select a {modality} dataset from {[e['dataset_id'] for e in entries]}"
        )
    entry = matches[0]
    with h5py.File(_asset(entry, url, directory, force), "r") as h5:
        _check_identity(h5, entry)
        processed = {}
        synthetic = {}
        for group in _tables(h5):
            sub = _subset(group)
            attrs = sub.metadata
            norm = attrs["normalization"]
            if "model" in attrs:
                key = (norm, attrs["model"], attrs["off_aug"], attrs.get("AE_head_num"))
                if key in synthetic:
                    raise ValueError(f"Duplicate configuration {key}")
                synthetic[key] = sub
            else:
                processed[norm] = sub
        return TCGADataset(
            entry["dataset_id"],
            modality,
            entry["cohort"],
            entry["clinical_variable"],
            _subset(h5["raw"]),
            processed,
            synthetic,
        )


def materialize_tcga_inputs(
    destination: str | Path, *, manifest_url: str | None = None
) -> int:
    """Restore all stage 03/04 CSVs below a supplement root. Reuse identical existing files.

    A conflicting existing file raises FileExistsError. Completed files can be
    reused after an interruption. Returns the number of restored or verified tables.
    """
    url = manifest_url or DEFAULT_MANIFEST_URL
    manifest, directory = _manifest(url)
    root = Path(destination).resolve()
    count = 0
    for entry in manifest["datasets"]:
        with h5py.File(_asset(entry, url, directory), "r") as h5:
            _check_identity(h5, entry)
            for group in _tables(h5):
                source = Path(group.attrs["source"])
                target = (root / source).resolve()
                if (
                    source.is_absolute()
                    or ".." in source.parts
                    or source.parts[:2]
                    not in {("data", "processed"), ("data", "generated")}
                    or source.suffix != ".csv"
                    or not target.is_relative_to(root)
                ):
                    raise ValueError(f"Invalid export path: {source}")
                payload = group["csv"][:].tobytes()
                if not target.exists():
                    with _temporary_file(target.parent) as tmp:
                        tmp.write_bytes(payload)
                        try:
                            os.link(tmp, target)
                        except FileExistsError:
                            pass  # A concurrent export may have finished first.
                        else:
                            count += 1
                            continue
                if target.read_bytes() != payload:
                    raise FileExistsError(
                        f"Different contents already exist at {target}"
                    )
                count += 1
    return count
