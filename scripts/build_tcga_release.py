"""Build the paper's TCGA release from the supplement's expression tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SCHEMA = "tcga-benchmark-hdf5-v1"
TAG = "data-tcga-benchmark-v1.0"
TEXT = h5py.string_dtype()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(
            csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ",")
        )


def settings(root: Path, name: str) -> dict[str, str]:
    return {r["param"]: r["value"] for r in rows(root / "config" / f"{name}.tsv")}


def write_matrix(group: h5py.Group, frame: pd.DataFrame) -> None:
    group.create_dataset(
        "expression",
        data=frame.to_numpy(),
        shuffle=True,
        compression="gzip",
        compression_opts=4,
    )
    group.create_dataset("markers", data=list(frame.columns), dtype=TEXT)


def write_raw(h5: h5py.File, root: Path, ds: dict, cfg: dict) -> None:
    base = root / cfg["raw_dir"] / ds["modality"]
    name = f"TCGA-{ds['cohort']}"
    counts = pd.read_csv(base / f"{name}.csv", index_col=0).T
    barcodes = pd.read_csv(base / f"{name}.samples.csv")["barcode"]
    if not counts.index.is_unique or sorted(counts.index) != sorted(barcodes):
        raise ValueError(f"{name}: sample inventory disagrees with raw counts")
    group = h5.create_group("raw")
    group.attrs["source"] = (base / f"{name}.csv").relative_to(root).as_posix()
    write_matrix(group, counts)
    group.create_dataset("sample_ids", data=counts.index.tolist(), dtype=TEXT)
    if ds["grouping"] != "none":
        path = root / cfg["grouped_dir"] / f"{ds['dataset_id']}.csv"
        labels = pd.read_csv(path).set_index("Sample")["groups"]
        if not labels.index.is_unique or set(labels.index) != set(counts.index):
            raise ValueError(f"{path}: group and count barcodes differ")
        group.create_dataset("groups", data=labels.loc[counts.index].to_numpy())


def write_table(group: h5py.Group, root: Path, path: Path) -> tuple[int, int]:
    payload = (root / path).read_bytes()
    table = pd.read_csv(io.BytesIO(payload))
    if "Sample" in table:
        group.create_dataset(
            "sample_ids", data=table.pop("Sample").tolist(), dtype=TEXT
        )
    if "groups" in table:
        group.create_dataset("groups", data=table.pop("groups").to_numpy())
    write_matrix(group, table.astype("float64"))
    # The default pandas C parser need not recover its input binary64 from a
    # newly formatted decimal. Retain the source serialization for exact export.
    group.attrs["source"] = path.as_posix()
    group.create_dataset(
        "csv",
        data=np.frombuffer(payload, dtype="u1"),
        chunks=True,
        compression="gzip",
        compression_opts=4,
    )
    return table.shape


def build_asset(
    root: Path,
    out: Path,
    ds: dict,
    config: dict,
    norms: list,
    models: list,
    augmentations: list,
    preprocess: dict,
) -> dict:
    key = ds["dataset_id"]
    filename = f"{ds['modality']}-{key}.h5"
    entry = {
        k: ds[k]
        for k in ("dataset_id", "cohort", "modality", "clinical_variable", "grouping")
    }
    with h5py.File(out / filename, "x", track_order=False) as h5:
        h5.attrs.update(entry)
        h5.attrs["schema"] = SCHEMA
        write_raw(h5, root, ds, preprocess)
        configs = []
        for norm in norms:
            label = norm["label"]
            sub = h5.create_group(f"processed/{label}")
            sub.attrs["normalization"] = label
            shape = write_table(
                sub, root, Path(config["filtered_dir"]) / (key + norm["suffix"])
            )
            for model in models:
                for aug in augmentations:
                    off = aug["off_aug"] or "none"
                    head = aug["AE_head_num"]
                    tag = f"offaug_{off}" + (f"_{head}" if head else "")
                    path = (
                        Path(config["output_dir"])
                        / key
                        / label
                        / model
                        / tag
                        / "generated.csv"
                    )
                    group = h5.create_group(f"generated/{label}/{model}/{tag}")
                    attrs = {"normalization": label, "model": model, "off_aug": off}
                    if head:
                        attrs["AE_head_num"] = int(head)
                    group.attrs.update(attrs)
                    generated = write_table(group, root, path)
                    if generated != (int(config["new_size"]), shape[1]):
                        raise ValueError(
                            f"{path}: unexpected generated shape {generated}"
                        )
                    configs.append(attrs)
        entry.update(
            file=filename,
            configurations=configs,
            raw_shape=list(h5["raw/expression"].shape),
        )
    h = hashlib.sha256()
    with (out / filename).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    entry.update(size_bytes=(out / filename).stat().st_size, sha256=h.hexdigest())
    return entry


def build(root: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cfg = settings(root, "generate")
    pre = settings(root, "preprocess")
    datasets, norms, models, augmentations = [
        rows(root / "config" / f"{name}.tsv")
        for name in (
            "datasets",
            "generate_norms",
            "generate_models",
            "generate_off_aug",
        )
    ]
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "release"
        stage.mkdir()
        entries = []
        for ds in datasets:
            profile = (ds["modality"], ds["grouping"])
            selected_models = [
                row["model"]
                for row in models
                if (row["modality"], row["grouping"]) == profile
            ]
            selected_aug = [
                row
                for row in augmentations
                if (row["modality"], row["grouping"]) == profile
            ]
            if not selected_models or not selected_aug:
                raise ValueError(f"Missing generation settings for {profile}")
            entry = build_asset(
                root,
                stage,
                ds,
                cfg,
                norms,
                selected_models,
                selected_aug,
                pre,
            )
            entries.append(entry)
            print(entry["file"], entry["size_bytes"], flush=True)
        manifest = {"release": TAG, "schema": SCHEMA, "datasets": entries}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.supplement.resolve(), args.output)
