API Reference
=============

This page documents the complete public API of SyNG-BTS.

.. contents:: Table of Contents
   :local:
   :depth: 2

Experiment Functions
--------------------

These are the main entry points for training generative models and
producing synthetic data. All three functions accept data as a pandas
DataFrame, a CSV file path, or a bundled dataset name, and return rich
result objects.

generate
~~~~~~~~

.. autofunction:: syng_bts.generate

pilot_study
~~~~~~~~~~~

.. autofunction:: syng_bts.pilot_study

transfer
~~~~~~~~

.. autofunction:: syng_bts.transfer

Result Objects
--------------

Experiment functions return result objects that carry generated data,
loss logs, reconstructed data, and model state as attributes.

SyngResult
~~~~~~~~~~

.. autoclass:: syng_bts.SyngResult
   :members:
   :exclude-members: __init__, generated_data, loss, reconstructed_data, original_data, model_state, metadata, original_groups, generated_groups, reconstructed_groups

PilotResult
~~~~~~~~~~~

.. autoclass:: syng_bts.PilotResult
   :members:
   :exclude-members: __init__, runs, metadata, original_data
   :no-index:

Evaluation Functions
--------------------

Functions for evaluating and visualizing generated data.

heatmap_eval
~~~~~~~~~~~~

.. autofunction:: syng_bts.heatmap_eval

UMAP_eval
~~~~~~~~~

.. autofunction:: syng_bts.UMAP_eval

evaluation
~~~~~~~~~~

.. autofunction:: syng_bts.evaluation

marker_marginal_summaries
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: syng_bts.marker_marginal_summaries

source_ari
~~~~~~~~~~

.. autofunction:: syng_bts.source_ari

See :ref:`numerical-fidelity` for a runnable comparison.

Sample-Size Evaluation (SyntheSize)
-----------------------------------

Classifier-based sample-size evaluation using inverse power-law learning
curves. See :doc:`synthesize` for full usage guide.

evaluate_sample_sizes
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: syng_bts.evaluate_sample_sizes

fit_sample_sizes
~~~~~~~~~~~~~~~~

.. autofunction:: syng_bts.fit_sample_sizes

LearningCurveFit
~~~~~~~~~~~~~~~~

.. autoclass:: syng_bts.LearningCurveFit
   :members:
   :exclude-members: __init__

plot_sample_sizes
~~~~~~~~~~~~~~~~~

.. autofunction:: syng_bts.plot_sample_sizes

Data Utilities
--------------

Functions for loading and managing datasets.

resolve_data
~~~~~~~~~~~~

.. autofunction:: syng_bts.resolve_data

list_bundled_datasets
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: syng_bts.list_bundled_datasets

TCGA Datasets
-------------

The TCGA loader provides the paper's empirical and generated expression data
for 24 miRNA and five RNA-seq cohorts. See :doc:`tcga` for dataset selection and
stage 03/04 export, and :doc:`notebooks/tcga_quickstart` for a runnable example.

materialize_tcga_inputs
~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: syng_bts.materialize_tcga_inputs

load_tcga_dataset
~~~~~~~~~~~~~~~~~

.. autofunction:: syng_bts.load_tcga_dataset

list_tcga_datasets
~~~~~~~~~~~~~~~~~~

.. autofunction:: syng_bts.list_tcga_datasets

tcga_cache_dir
~~~~~~~~~~~~~~

.. autofunction:: syng_bts.tcga_cache_dir

clear_tcga_cache
~~~~~~~~~~~~~~~~

.. autofunction:: syng_bts.clear_tcga_cache

TCGADataset
~~~~~~~~~~~

.. autoclass:: syng_bts.TCGADataset
   :members:
   :exclude-members: __init__

Subset
~~~~~~

.. autoclass:: syng_bts.Subset
   :members:
   :no-index:

Model Classes
-------------

Advanced users can access the model classes directly.

.. note::
   These classes are for advanced usage. Most users should use the
   experiment functions (``generate``, ``pilot_study``, ``transfer``)
   which handle model creation and training automatically.

AE (Autoencoder)
~~~~~~~~~~~~~~~~

.. autoclass:: syng_bts.AE
   :members:
   :undoc-members:
   :show-inheritance:

VAE (Variational Autoencoder)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syng_bts.VAE
   :members:
   :undoc-members:
   :show-inheritance:

CVAE (Conditional VAE)
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syng_bts.CVAE
   :members:
   :undoc-members:
   :show-inheritance:

GAN (Generative Adversarial Network)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: syng_bts.GAN
   :members:
   :undoc-members:
   :show-inheritance:

Package Information
-------------------

Version and metadata information.

.. py:data:: syng_bts.__version__

   The current version of SyNG-BTS.

.. py:data:: syng_bts.__author__

   The package authors.

.. py:data:: syng_bts.__license__

   The package license (AGPL-3.0).
