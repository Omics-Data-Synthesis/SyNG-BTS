"""Exercise the unified builder, public API, cache and supplement export."""

import hashlib
import io
import json

import pandas as pd
import pytest

from scripts import build_tcga_release as builder
from syng_bts import (
    clear_tcga_cache,
    list_tcga_datasets,
    load_tcga_dataset,
    materialize_tcga_inputs,
    tcga,
    tcga_cache_dir,
)


@pytest.fixture
def benchmark(tmp_path, monkeypatch):
    root = tmp_path / "supplement"
    cfg = root / "config"
    cfg.mkdir(parents=True)
    (cfg / "datasets.tsv").write_text(
        "dataset_id\tcohort\tmodality\tgrouping\tclinical_variable\n"
        "COAD_group\tCOAD\tmirna\tbinary\tgroup\n"
        "RNA_COAD_group\tCOAD\trnaseq\tbinary\tgroup\n"
        "RNA_READ\tREAD\trnaseq\tnone\t\n"
    )
    (cfg / "generate.tsv").write_text(
        "param\tvalue\nfiltered_dir\tdata/processed/filtered\noutput_dir\tdata/generated\nnew_size\t3\n"
    )
    (cfg / "preprocess.tsv").write_text(
        "param\tvalue\nraw_dir\tdata/raw\ngrouped_dir\tdata/grouped\n"
    )
    (cfg / "generate_norms.tsv").write_text(
        "label\tsuffix\nDESeq\t_filtered_DESeq.csv\n"
    )
    (cfg / "generate_models.tsv").write_text(
        "modality\tgrouping\tmodel\nmirna\tbinary\tCVAE1-50\nmirna\tbinary\tCVAE1-5\n"
        "rnaseq\tbinary\tCVAE1-50\nrnaseq\tnone\tVAE1-50\n"
    )
    (cfg / "generate_off_aug.tsv").write_text(
        "modality\tgrouping\toff_aug\tAE_head_num\nmirna\tbinary\t\t\n"
        "rnaseq\tbinary\t\t\nrnaseq\tbinary\tAE_head\t2\nrnaseq\tnone\t\t\n"
    )

    def write(path, data):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(data)

    for ds in builder.rows(cfg / "datasets.tsv"):
        key, mod, cohort = ds["dataset_id"], ds["modality"], ds["cohort"]
        raw = root / "data/raw" / mod
        write(raw / f"TCGA-{cohort}.csv", ",B,A,C\nx.1,2,3,4\ny-2,5,6,7\n")
        write(raw / f"TCGA-{cohort}.samples.csv", "barcode\nA\nB\nC\n")
        grouped = ds["grouping"] == "binary"
        if grouped:
            write(
                root / "data/grouped" / (key + ".csv"), "Sample,groups\nA,0\nB,1\nC,\n"
            )
        emp = pd.DataFrame(
            {"y-2": [1.2345678901234567, 2.0], "x.1": [2.0, 0.0], "Sample": ["B", "A"]}
        )
        if grouped:
            emp["groups"] = [1, 0]
        write(
            root / f"data/processed/filtered/{key}_filtered_DESeq.csv",
            emp.to_csv(index=False),
        )
        gen = emp.drop(columns="Sample").iloc[[1, 0, 1]].copy()
        for m in builder.rows(cfg / "generate_models.tsv"):
            for a in builder.rows(cfg / "generate_off_aug.tsv"):
                if all(
                    row["modality"] == mod and row["grouping"] == ds["grouping"]
                    for row in (m, a)
                ):
                    tag = "offaug_AE_head_2" if a["off_aug"] else "offaug_none"
                    write(
                        root
                        / "data/generated"
                        / key
                        / "DESeq"
                        / m["model"]
                        / tag
                        / "generated.csv",
                        gen.to_csv(index=False),
                    )
    assets = tmp_path / "assets"
    builder.build(root, assets)
    monkeypatch.setattr(
        tcga, "DEFAULT_MANIFEST_URL", (assets / "manifest.json").as_uri()
    )
    monkeypatch.setenv("SYNG_BTS_CACHE_DIR", str(tmp_path / "cache"))
    return assets, root


def test_public_selection(benchmark):
    assert list_tcga_datasets(short=True) == ["COAD"]
    assert list_tcga_datasets(modality="rnaseq") == ["RNA_COAD_group", "RNA_READ"]
    mirna = load_tcga_dataset("COAD")
    assert mirna.real()[0].index.tolist() == ["B", "A"]
    assert mirna.raw.expression.index.tolist() == ["B", "A", "C"]
    assert mirna.raw.groups.iloc[:2].tolist() == [1, 0]
    assert pd.isna(mirna.raw.groups.iloc[2])
    x, groups = mirna.synth("DESeq", "CVAE1-50")
    assert x.columns.tolist() == ["y-2", "x.1"]
    assert x.dtypes.eq("float64").all()
    assert groups.tolist() == [0, 1, 0]
    assert mirna.synth()[0] is mirna.synth(model="CVAE1_5")[0]
    rna = load_tcga_dataset("COAD", modality="rnaseq")
    assert rna.name == "RNA_COAD_group"
    assert rna.synth(off_aug="AE_head", AE_head_num=2)[0].shape == (3, 2)
    with pytest.raises(ValueError, match="configuration"):
        rna.synth(off_aug="AE_head", AE_head_num=3)
    read = load_tcga_dataset("READ", modality="rnaseq")
    assert read.real()[1] is read.synth()[1] is read.raw.groups is None
    with pytest.raises(ValueError, match="configuration"):
        read.synth(off_aug="AE_head")
    with pytest.raises(ValueError, match="normalization"):
        read.real("missing")
    with pytest.raises(ValueError, match="dataset"):
        load_tcga_dataset("READ")
    with pytest.raises(ValueError, match="modality"):
        list_tcga_datasets(modality="unknown")


def test_export_and_offline_cache(benchmark, tmp_path, monkeypatch):
    _, source = benchmark
    old = tcga_cache_dir() / "mirna/1.0/old.h5"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"old data")
    load_tcga_dataset("COAD")
    assert len(list(tcga_cache_dir().rglob("*.h5"))) == 2
    dest = tmp_path / "export"
    assert materialize_tcga_inputs(dest) == 8

    def offline(*args, **kwargs):
        pytest.fail("unexpected network request")

    monkeypatch.setattr("urllib.request.urlopen", offline)
    assert materialize_tcga_inputs(dest) == 8
    assert len(load_tcga_dataset("COAD").configurations) == 2
    for p in dest.rglob("*.csv"):
        assert p.read_bytes() == (source / p.relative_to(dest)).read_bytes()
    target = next(dest.rglob("generated.csv"))
    target.write_text("local edits")
    with pytest.raises(FileExistsError):
        materialize_tcga_inputs(dest)
    assert target.read_text() == "local edits"
    clear_tcga_cache()
    assert old.read_bytes() == b"old data"


def test_bad_download_never_replaces_valid_asset(benchmark, network_stub):
    assets, _ = benchmark
    url = "https://example.test/data/manifest.json"
    payload = (assets / "manifest.json").read_bytes()
    entry = json.loads(payload)["datasets"][0]
    h5_url = url.replace("manifest.json", entry["file"])
    network_stub.serve(url, payload)
    network_stub.serve(h5_url, (assets / entry["file"]).read_bytes())
    load_tcga_dataset("COAD", manifest_url=url)
    network_stub.serve(h5_url, bytes(entry["size_bytes"]))
    with pytest.raises(ValueError, match="Checksum mismatch after retry"):
        load_tcga_dataset("COAD", manifest_url=url, force=True)
    assert network_stub.calls.count(h5_url) == 3
    path = next(tcga_cache_dir().rglob("*.h5"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    path.write_bytes(bytes(entry["size_bytes"]))
    with pytest.raises(ValueError, match="force=True"):
        load_tcga_dataset("COAD", manifest_url=url)


def test_manifest_rejects_old_schema_and_unsafe_filename(benchmark, tmp_path):
    assets, _ = benchmark
    path = tmp_path / "other.json"
    path.write_text('{"version":"1.0","datasets":[]}')
    with pytest.raises(ValueError, match="manifest"):
        list_tcga_datasets(manifest_url=path.as_uri())
    data = json.loads((assets / "manifest.json").read_bytes())
    data["datasets"][0]["file"] = "../a.h5"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid"):
        list_tcga_datasets(manifest_url=path.as_uri())


def test_first_bad_transfer_is_retried(benchmark, monkeypatch):
    assets, _ = benchmark
    from urllib.request import urlopen

    calls = []

    def first_bad(url, **kwargs):
        if url.endswith(".h5"):
            calls.append(url)
            if len(calls) == 1:
                return io.BytesIO(b"interrupted transfer")
        return urlopen(url, **kwargs)

    monkeypatch.setattr("urllib.request.urlopen", first_bad)
    ds = load_tcga_dataset("COAD", manifest_url=(assets / "manifest.json").as_uri())
    assert ds.name == "COAD_group" and len(calls) == 2


def test_hdf5_identity_checked_before_exposing_data(benchmark):
    import h5py

    assets, _ = benchmark
    manifest = assets / "manifest.json"
    data = json.loads(manifest.read_bytes())
    entry = data["datasets"][0]
    path = assets / entry["file"]
    with h5py.File(path, "r+") as h5:
        h5.attrs["schema"] = "1.0"
    entry.update(
        size_bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="schema"):
        load_tcga_dataset("COAD")


def test_materialize_resumes_after_interrupted_download(
    benchmark, tmp_path, monkeypatch
):
    from urllib.request import urlopen

    assets, source = benchmark
    entries = json.loads((assets / "manifest.json").read_bytes())["datasets"]
    dest = tmp_path / "restored"
    interrupted = (assets / entries[1]["file"]).as_uri()
    with monkeypatch.context() as m:

        def disconnect(url, **kwargs):
            if url == interrupted:
                raise ConnectionResetError("transfer interrupted")
            return urlopen(url, **kwargs)

        m.setattr("urllib.request.urlopen", disconnect)
        with pytest.raises(ConnectionResetError):
            materialize_tcga_inputs(dest)

    completed = {p: p.stat().st_mtime_ns for p in dest.rglob("*.csv")}
    assert len(completed) == 3
    assert {p.name for p in tcga_cache_dir().rglob("*") if p.is_file()} == {
        "manifest.json",
        entries[0]["file"],
    }
    assert materialize_tcga_inputs(dest) == 8
    for p, stamp in completed.items():
        assert p.stat().st_mtime_ns == stamp
    for p in dest.rglob("*.csv"):
        assert p.read_bytes() == (source / p.relative_to(dest)).read_bytes()


def test_concurrent_materialization(benchmark, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    _, source = benchmark
    dest = tmp_path / "concurrent"
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(materialize_tcga_inputs, [dest, dest])) == [8, 8]
    files = [p for p in dest.rglob("*") if p.is_file()]
    assert len(files) == 8
    for path in files:
        assert path.read_bytes() == (source / path.relative_to(dest)).read_bytes()


def test_force_repairs_cache_and_preserves_groups(benchmark):
    ds = load_tcga_dataset("COAD")
    assert ds.group_labels == [1, 0]
    asset = next(tcga_cache_dir().rglob("*.h5"))
    asset.write_bytes(b"damaged download")
    with pytest.raises(ValueError, match="force=True"):
        load_tcga_dataset("COAD")
    repaired = load_tcga_dataset("COAD", force=True)
    pd.testing.assert_frame_equal(ds.real()[0], repaired.real()[0], check_exact=True)
    assert repaired.group_labels == ds.group_labels
    assert load_tcga_dataset("READ", modality="rnaseq").group_labels == []
