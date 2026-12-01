TCGA benchmark datasets
=======================

The paper's expression-data release contains 29 cohort–modality assets. Each asset
combines the empirical counts, three stage 03 expression matrices and the stage 04
profiles used for fidelity and learning-curve analysis. The supplement provides
the study configuration, analysis code, figures and numerical results.
See the `data release <https://github.com/Omics-Data-Synthesis/SyNG-BTS/releases/tag/data-tcga-benchmark-v1.0>`_
and the `supplement <https://github.com/Omics-Data-Synthesis/SyNG-BTS-TCGA-Supplement>`_.

Load one cohort
---------------

.. code-block:: python

   from syng_bts import list_tcga_datasets, load_tcga_dataset

   list_tcga_datasets(short=True)                    # 24 miRNA-seq cohorts
   list_tcga_datasets(short=True, modality="rnaseq") # 5 RNA-seq cohorts
   mirna = load_tcga_dataset("COAD")
   empirical, labels = mirna.real("TC")
   generated, labels = mirna.synth("TC", "CVAE1-50")

   rna = load_tcga_dataset("COAD", modality="rnaseq")
   print(rna.configurations)
   generated, labels = rna.synth("DESeq", "CVAE1-100", "AE_head", AE_head_num=2)

Each call to ``real`` or ``synth`` returns a samples-by-markers DataFrame and
an aligned Series of the source group values. Empirical rows carry TCGA aliquot
barcodes. Generated rows have a positional index because stage 04 did not assign
sample identifiers. The one-group RNA-seq datasets return ``None`` for groups.
The release preserves missing group values in raw data and the original marker
names, order and expression scale. The benchmark tables have no train/test
split field.

``ds.raw.expression`` contains stage 01 counts before filtering. For binary
datasets ``ds.raw.groups`` contains stage 02 groups joined by aliquot barcode.
``ds.real("raw")`` selects the filtered, log2(count + 1) empirical matrix.
``"TC"`` and ``"DESeq"`` select the log-transformed total-count and median-of-ratios
normalizations. Processed and generated expression use float64. Use
``apply_log=False`` when passing these matrices to an analysis that otherwise
applies a log transform.

=========================  ========  =========================  ======================
Datasets                   Matrices  Models per normalization   Offline augmentation
=========================  ========  =========================  ======================
24 miRNA-seq               216       CVAE1-5, -10, -50          none
RNA-seq COAD, SKCM         36        CVAE1-50, -100, -200       none or AE head (2)
RNA-seq LAML, PAAD, READ   27        VAE1-50, -100, -200        none
=========================  ========  =========================  ======================

Each generated matrix has 1,000 rows. ``ds.configurations`` lists the available
``(normalization, model, off_aug, AE_head_num)`` keys for ``ds.synthetic``.
``ds.processed[norm]`` and ``ds.synthetic[key]`` expose the expression, labels
and source metadata. ``ds.synth()`` defaults to DESeq, no offline augmentation
and the lowest available KL weight. The selection methods also accept the
earlier ``raw_norm`` spelling and underscored model names for available models.

Restore inputs for stages 05 and 06
-----------------------------------

Install SyNG-BTS 3.8.0 in a separate environment for downloading. Give the
exporter the **supplement checkout root**. It creates the following directories
and returns the number of verified or written tables.

.. code-block:: python

   from syng_bts import materialize_tcga_inputs

   n = materialize_tcga_inputs("/path/to/SyNG-BTS-TCGA-Supplement")
   assert n == 366

* ``data/processed/filtered/<dataset_id>_filtered{,_TC,_DESeq}.csv``
* ``data/generated/<dataset_id>/<normalization>/<model>/offaug_<setting>/generated.csv``

The 366 exports reproduce the original CSV bytes, including group encodings,
headers and decimal text. Existing identical files are reused. Conflicting
files raise ``FileExistsError``. Rerun the same call to resume an interrupted
export. Use a fresh checkout when running the analyses from scratch. From the
supplement root, use its locked Python and R environments as described in its
workflow guide.

.. code-block:: bash

   uv run --locked workflow/05_fidelity/run.py
   uv run --locked workflow/06_synthesize/run.py

Cache, mirrors and file format
------------------------------

Listing downloads only ``manifest.json``. Loading downloads one asset. Both
operations reuse a local cache under ``~/.cache/syng-bts/tcga/``. Set
``SYNG_BTS_CACHE_DIR`` to change the parent of ``tcga/``. The benchmark schema
and manifest URL identify the cache namespace. All three functions accept
``manifest_url``, including a local ``Path("manifest.json").resolve().as_uri()``.
A mirror should use a distinct, immutable URL per release.

The loader checks file size and SHA-256 on download and on cache reuse. A
failed download checksum triggers one retry. Pass ``force=True`` to
``load_tcga_dataset`` to repair a damaged cached asset. ``clear_tcga_cache()``
removes the unified benchmark cache. Earlier release caches have their own
directories.

The **tcga-benchmark-hdf5-v1** format stores each matrix as ``expression``
with ordered ``markers``, optional ``sample_ids`` and optional ``groups``.
The groups are ``/raw``, ``/processed/<normalization>`` and
``/generated/<normalization>/<model>/offaug_<setting>``. Each benchmark
group also contains a compressed ``csv`` byte array and a supplement-relative
``source`` attribute. The original decimals allow the supplement's default CSV
parser to recover exactly the floating-point values used in the analysis.
The manifest records dataset and cohort identity, modality, group design,
configurations, raw dimensions, asset filename, byte size and SHA-256.

Building and auditing a candidate
---------------------------------

From the package source checkout, pass the populated supplement root, then an
unused output directory. The builder reads the cohort, normalization, model and
augmentation tables under ``config/``. The verifier requires the supplement's
completed result archives, its installed locked environment and ``uv``. Give
it a fresh work directory for its cache, restored CSVs and numerical report.

.. code-block:: bash

   .venv/bin/python scripts/build_tcga_release.py ../SyNG-BTS-TCGA-Supplement full_data/candidate
   OMP_NUM_THREADS=1 .venv/bin/python -m scripts.verify_tcga_release \
       ../SyNG-BTS-TCGA-Supplement full_data/candidate/manifest.json full_data/audit

.. toctree::
   :hidden:

   notebooks/tcga_quickstart
