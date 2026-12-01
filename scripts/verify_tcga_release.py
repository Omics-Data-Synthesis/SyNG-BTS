"""Audit a staged release against the study inputs, result identities and readers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import runpy
import subprocess
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


def records(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(
            csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ",")
        )


def same_inventory(actual: list, expected: list, name: str) -> None:
    missing = Counter(expected) - Counter(actual)
    extra = Counter(actual) - Counter(expected)
    if missing or extra:
        raise ValueError(f"{name}: missing={missing}, extra={extra}")


def table_digest(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_numpy(dtype="<f8").tobytes()).hexdigest()


def compare_table(root: Path, path: Path, subset: tuple, digests: dict) -> None:
    expr, groups = subset
    source = pd.read_csv(root / path)
    if "Sample" in source:
        expected_index = pd.Index(source.pop("Sample"), name="Sample")
    else:
        expected_index = source.index
    if "groups" in source:
        expected = source.pop("groups").set_axis(expected_index)
        pd.testing.assert_series_equal(
            groups, expected, check_exact=True, obj=str(path)
        )
    elif groups is not None:
        raise ValueError(f"Unexpected groups at {path}")
    expected_frame = source.astype("float64").set_axis(expected_index)
    pd.testing.assert_frame_equal(expr, expected_frame, check_exact=True, obj=str(path))
    digests[str(path)] = table_digest(expr)


def study_reader_check(root: Path, work: Path) -> dict:
    """Run in the supplement's own environment, importing its actual readers."""
    stage5 = runpy.run_path(str(root / "workflow/05_fidelity/run.py"))["load_table"]
    stage6 = runpy.run_path(str(root / "workflow/06_synthesize/run.py"))[
        "load_features_groups"
    ]
    digests = json.loads((work / "matrix-digests.json").read_text())
    exported = work / "export"
    same_inventory(
        [str(p.relative_to(exported)) for p in exported.rglob("*.csv")],
        list(digests),
        "exported CSV files",
    )
    counts = Counter()
    for path, digest in digests.items():
        original, restored = root / path, exported / path
        if original.read_bytes() != restored.read_bytes():
            raise ValueError(f"Serialization differs: {path}")
        for reader, stage in ((stage5, "stage05"), (stage6, "stage06")):
            a, ag = reader(original)
            b, bg = reader(restored)
            if a is None:
                assert b is None and ag is None and bg is None, path
                counts[stage + "_ungrouped_skips"] += 1
                continue
            pd.testing.assert_frame_equal(a, b, check_exact=True, obj=path)
            if ag is None:
                assert bg is None, path
            else:
                pd.testing.assert_series_equal(ag, bg, check_exact=True, obj=path)
            assert table_digest(b) == digest, (
                f"{stage}: loaded binary64 values differ at {path}"
            )
            counts[stage + "_matrices"] += 1
    return dict(counts)


def verify(root: Path, manifest_path: Path, work: Path) -> None:
    from syng_bts import list_tcga_datasets, load_tcga_dataset, materialize_tcga_inputs

    work.mkdir(parents=True, exist_ok=False)
    os.environ["SYNG_BTS_CACHE_DIR"] = str(work / "cache")
    url = manifest_path.as_uri()
    manifest = json.loads(manifest_path.read_bytes())
    datasets = records(root / "config/datasets.tsv")
    norms = records(root / "config/generate_norms.tsv")
    models = records(root / "config/generate_models.tsv")
    augs = records(root / "config/generate_off_aug.tsv")
    entries = {e["dataset_id"]: e for e in manifest["datasets"]}
    same_inventory(
        [e["dataset_id"] for e in manifest["datasets"]],
        [d["dataset_id"] for d in datasets],
        "datasets",
    )
    same_inventory(
        [p.name for p in manifest_path.parent.iterdir()],
        [e["file"] for e in entries.values()] + [manifest_path.name],
        "release files",
    )
    train = records(root / "results/training_time.csv")
    fidelity = records(root / "results/fidelity.csv")
    archive = json.loads((root / "results/learning_curve_fits.json").read_bytes())[
        "jobs"
    ]
    keys = ("dataset_id", "modality", "norm", "model", "off_aug", "AE_head_num")
    train_by_key = {tuple(row[k] for k in keys): row for row in train}
    study_keys = []
    archive_keys = []
    digests = {}
    counts = Counter()
    for modality in ("mirna", "rnaseq"):
        same_inventory(
            list_tcga_datasets(short=True, modality=modality, manifest_url=url),
            [d["cohort"] for d in datasets if d["modality"] == modality],
            "cohort codes",
        )
    for ds in datasets:
        key, modality = ds["dataset_id"], ds["modality"]
        entry = entries[key]
        dataset = load_tcga_dataset(ds["cohort"], modality=modality, manifest_url=url)
        assert (
            dataset.name == key and dataset.clinical_variable == ds["clinical_variable"]
        ), key
        raw = pd.read_csv(
            root / f"data/raw/{modality}/TCGA-{ds['cohort']}.csv", index_col=0
        ).T
        raw.index.name = "Sample"
        pd.testing.assert_frame_equal(raw, dataset.raw.expression, check_exact=True)
        if ds["grouping"] == "binary":
            labels = pd.read_csv(root / f"data/processed/grouped/{key}.csv").set_index(
                "Sample"
            )["groups"]
            pd.testing.assert_series_equal(
                dataset.raw.groups, labels.loc[raw.index], check_exact=True
            )
        else:
            assert dataset.raw.groups is None
        # Reverse the filtered raw normalization at the observed barcodes and
        # markers to check that the stage 01 count source matches stage 03.
        filtered, filtered_groups = dataset.real("raw")
        np.testing.assert_array_equal(
            np.rint(np.exp2(filtered.to_numpy()) - 1),
            raw.loc[filtered.index, filtered.columns].to_numpy(),
            err_msg=key,
        )
        if filtered_groups is not None:
            pd.testing.assert_series_equal(
                dataset.raw.groups.loc[filtered.index],
                filtered_groups,
                check_dtype=False,
                check_exact=True,
                obj=key,
            )
        assert entry["raw_shape"] == list(raw.shape), key
        counts["raw"] += 1
        configs = []
        for n in norms:
            norm = n["label"]
            real = Path("data/processed/filtered") / (key + n["suffix"])
            empirical = dataset.real(norm)
            compare_table(root, real, empirical, digests)
            counts["processed"] += 1
            for m in models:
                for a in augs:
                    if any(
                        r[k] != ds[k] for r in (a, m) for k in ("modality", "grouping")
                    ):
                        continue
                    model, off, head = (
                        m["model"],
                        a["off_aug"] or "none",
                        a["AE_head_num"],
                    )
                    conf = (norm, model, off, int(head) if head else None)
                    configs.append(conf)
                    job = (key, modality, norm, model, off, head)
                    study_keys.append(job)
                    training = train_by_key[job]
                    assert training["status"] == "ok"
                    path = Path(training["output"]) / "generated.csv"
                    if ds["grouping"] == "binary":
                        archive_keys.append(
                            (job[:-1], real.as_posix(), path.as_posix())
                        )
                    subset = dataset.synth(norm, model, off, AE_head_num=conf[-1])
                    expected_shape = (1000, int(training["n_features"]))
                    assert (
                        subset[0].shape == expected_shape
                        and int(training["n_generated"]) == 1000
                    ), path
                    assert empirical[0].shape == (
                        int(training["n_real_samples"]),
                        expected_shape[1],
                    ), real
                    assert (
                        dataset.synthetic[conf].metadata["source"] == path.as_posix()
                    ), path
                    compare_table(root, path, subset, digests)
                    counts[modality + "_generated"] += 1
        same_inventory(dataset.configurations, configs, key)
        same_inventory(
            [
                (c["normalization"], c["model"], c["off_aug"], c.get("AE_head_num"))
                for c in entry["configurations"]
            ],
            configs,
            key + " manifest",
        )
        same_inventory(
            list(dataset.processed),
            [n["label"] for n in norms],
            key + " normalizations",
        )
        del dataset
        print("Verified", key, flush=True)
    same_inventory(
        [tuple(row[k] for k in keys) for row in train], study_keys, "training"
    )
    same_inventory(
        [(tuple(row[k] for k in keys), int(row["draw"])) for row in fidelity],
        [(key, draw) for key in study_keys for draw in range(1, 6)],
        "fidelity draws",
    )
    archived = []
    for job in archive:
        identity = job["identity"]
        paths = []
        for kind in ("real_input", "generated_input"):
            record = identity[kind]
            rel = "data/" + record["path"].rsplit("/data/", 1)[1]
            assert (root / rel).stat().st_size == record["size"], rel
            paths.append(rel)
        archived.append((tuple(identity["keys"][k] for k in keys[:-1]), *paths))
    same_inventory(archived, archive_keys, "learning-curve jobs and AE-head paths")
    source_paths = list((root / "data/processed/filtered").glob("*.csv"))
    source_paths.extend((root / "data/generated").rglob("generated.csv"))
    same_inventory(
        [str(p.relative_to(root)) for p in source_paths], list(digests), "source CSVs"
    )
    expected = {
        "raw": 29,
        "processed": 87,
        "mirna_generated": 216,
        "rnaseq_generated": 63,
    }
    assert counts == expected, counts
    (work / "matrix-digests.json").write_text(json.dumps(digests, indent=2))
    with patch(
        "urllib.request.urlopen", side_effect=AssertionError("Offline cache miss")
    ):
        assert materialize_tcga_inputs(work / "export", manifest_url=url) == 366
        assert (
            len(
                load_tcga_dataset(
                    "COAD", modality="rnaseq", manifest_url=url
                ).configurations
            )
            == 18
        )
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        UV_CACHE_DIR=str(work / "uv-cache"),
        MPLCONFIGDIR=str(work / "matplotlib"),
        NUMBA_CACHE_DIR=str(work / "numba"),
    )
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(root),
            "--locked",
            "--no-sync",
            "python",
            str(Path(__file__).resolve()),
            str(root),
            str(manifest_path),
            str(work),
            "--readers",
        ],
        env=env,
        check=True,
    )
    report = {
        **counts,
        "training_jobs": len(train),
        "fidelity_draws": len(fidelity),
        "learning_curve_jobs": len(archive),
        "byte_identical_csvs": len(digests),
        **json.loads((work / "reader-results.json").read_text()),
        "missing": 0,
        "extra": 0,
        "discrepancies": 0,
    }
    (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run the audit with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("supplement", "manifest", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--readers", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.readers:
        result = study_reader_check(args.supplement, args.work)
        (args.work / "reader-results.json").write_text(json.dumps(result))
    else:
        verify(args.supplement.resolve(), args.manifest.resolve(), args.work.resolve())
