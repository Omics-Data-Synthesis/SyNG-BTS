"""Published benchmark smoke tests. Run after the data release is online."""

import pytest

from syng_bts import list_tcga_datasets, load_tcga_dataset


@pytest.mark.real_data
@pytest.mark.parametrize(("modality", "size"), [("mirna", 24), ("rnaseq", 5)])
def test_published_datasets(modality, size):
    names = list_tcga_datasets(modality=modality)
    assert len(names) == size
    for name in names:
        ds = load_tcga_dataset(name, modality=modality)
        for norm, model, off, head in ds.configurations:
            x, groups = ds.synth(norm, model, off, AE_head_num=head)
            assert x.shape == (1000, ds.real(norm)[0].shape[1])
            assert (groups is None) == (ds.real(norm)[1] is None)
