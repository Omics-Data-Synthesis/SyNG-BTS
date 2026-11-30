Evaluation Functions
====================

This page documents the evaluation and visualization functions in SyNG-BTS.

.. contents:: Table of Contents
   :local:
   :depth: 2

Overview
--------

SyNG-BTS provides multiple ways to evaluate generated data:

**On result objects** (recommended):

- ``result.plot_loss()`` — dict of per-column training loss figures
- ``result.plot_heatmap()`` — heatmap of generated or reconstructed data

**Standalone functions** for comparing real vs. generated data:

- :func:`~syng_bts.marker_marginal_summaries` — marker means, variability and concordance
- :func:`~syng_bts.source_ari` — agreement between Ward clusters and profile source
- :func:`~syng_bts.heatmap_eval` — side-by-side heatmap comparison
- :func:`~syng_bts.UMAP_eval` — 2D UMAP scatter plot comparison
- :func:`~syng_bts.evaluation` — combined heatmap + UMAP pipeline

.. _numerical-fidelity:

Numerical Fidelity
------------------

Choose an empirical reference and pass it alongside the generated profiles.
Both frames must contain only markers, with samples in rows. Column names
align the markers. The two sources can have different numbers of rows.

.. code-block:: python

   from syng_bts import generate, marker_marginal_summaries, resolve_data, source_ari

   real_data, _ = resolve_data("SKCMPositive_4")
   result = generate(data=real_data, model="VAE1-10", new_size=32, epoch=2)

   marginals = marker_marginal_summaries(real_data, result.generated_data, apply_log=True)
   print(marginals["summary"]["medae_mean"])  # median absolute mean error across markers
   print(marginals["per_marker"]["delta_sd"])  # generated minus empirical sample SD

   clustering = source_ari(real_data, result.generated_data, apply_log=True)
   print(clustering["source_ari"], clustering["n_clusters"])

Here both inputs are on the count scale, and the functions evaluate
log₂(1 + x). For nonnegative data already on the desired scale, pass
``apply_log=False``. Each supplied profile counts once. For a size-matched
comparison, select the generated rows before calling the functions.
Ward clustering stores pairwise distances, so memory use grows quadratically
with the pooled sample count.

A source ARI of 1 indicates perfect separation by source. Zero is the
chance-adjusted baseline, and a negative score indicates below-chance agreement.
A near-zero or negative score alone cannot establish distributional equivalence.
A one-cluster cut yields NaN.

Result Object Plotting
----------------------

The simplest way to visualize results is through the
:class:`~syng_bts.SyngResult` methods:

.. code-block:: python

   from syng_bts import generate

   result = generate(data="SKCMPositive_4", model="VAE1-10", epoch=500)

   # Training loss (one figure per loss column)
   figs = result.plot_loss(running_average_window=50)

   # Heatmap of generated data
   fig_heat = result.plot_heatmap(which="generated")

   # Heatmap of reconstructed data (AE/VAE/CVAE only)
   fig_recon = result.plot_heatmap(which="reconstructed")

For pilot studies, plot all runs at once:

.. code-block:: python

   from syng_bts import pilot_study

   pilot = pilot_study(data="SKCMPositive_4", pilot_size=[50, 100], model="VAE1-10")

   # All runs overlaid, one figure per loss column (default)
   figs = pilot.plot_loss()                       # style="overlay_runs" (default)

   # Per-run dicts of per-column figures
   figs = pilot.plot_loss(style="per_run")

   # Mean ± std across runs
   figs = pilot.plot_loss(style="mean_band")

.. _heatmap:

Heatmap Evaluation
------------------

Compare real and generated data with heatmaps.

.. autofunction:: syng_bts.heatmap_eval
   :no-index:

Examples
~~~~~~~~

**Example 1: Visualize only real data**

.. code-block:: python

   from syng_bts import resolve_data, heatmap_eval

   real_data, _groups = resolve_data("SKCMPositive_4")
   fig = heatmap_eval(real_data=real_data.head(50))

**Example 2: Compare real and generated data**

.. code-block:: python

   from syng_bts import generate, resolve_data, heatmap_eval

   result = generate(data="SKCMPositive_4", model="VAE1-10", epoch=5)
   real_data, _groups = resolve_data("SKCMPositive_4")

   fig = heatmap_eval(
       real_data=real_data.head(50),
       generated_data=result.generated_data.head(50),
   )

.. _umap:

UMAP Visualization
------------------

Visualize real and generated data distributions using UMAP.

.. autofunction:: syng_bts.UMAP_eval
   :no-index:

Examples
~~~~~~~~

**Example 1: Compare real and generated data**

.. code-block:: python

   from syng_bts import generate, resolve_data, UMAP_eval

   result = generate(data="SKCMPositive_4", model="VAE1-10", epoch=500)
   real_data, _groups = resolve_data("SKCMPositive_4")

   fig = UMAP_eval(
       real_data=real_data,
       generated_data=result.generated_data,
       random_seed=42,
   )

**Example 2: UMAP with group labels**

.. code-block:: python

   import pandas as pd
   from syng_bts import resolve_data, UMAP_eval

   real_data, _groups = resolve_data("SKCMPositive_4")

   groups_real = pd.Series(["Group A", "Group B"] * (len(real_data) // 2))

   fig = UMAP_eval(
       real_data=real_data,
       groups_real=groups_real,
       random_seed=42,
       legend_pos="best",
   )

.. _evaluation:

Comprehensive Evaluation
------------------------

Run combined heatmap + UMAP evaluation in a single call.

.. autofunction:: syng_bts.evaluation
   :no-index:

Example
~~~~~~~

The ``evaluation`` function accepts DataFrames, file paths, or bundled dataset
names (via ``resolve_data``) and returns a dict of figures:

.. code-block:: python

   from syng_bts import generate, evaluation

   result = generate(data="SKCMPositive_4", model="VAE1-10", epoch=5)

   figs = evaluation(
       real_data="SKCMPositive_4",
       generated_data=result.generated_data,
       n_samples=200,
   )
   figs["heatmap"].savefig("heatmap.png")
   figs["umap"].savefig("umap.png")

Evaluation Workflow
-------------------

A typical end-to-end workflow:

.. code-block:: python

   from syng_bts import generate, resolve_data, heatmap_eval, UMAP_eval

   # Step 1: Generate synthetic data
   result = generate(
       data="SKCMPositive_4",
       model="VAE1-10",
       new_size=500,
       batch_frac=0.1,
       learning_rate=0.0005,
   )

   # Step 2: Load original data for comparison
   real_data, _groups = resolve_data("SKCMPositive_4")

   # Step 3: Visualize training loss (one figure per loss column)
   figs_loss = result.plot_loss()

   # Step 4: Compare with UMAP
   fig_umap = UMAP_eval(
       real_data=real_data,
       generated_data=result.generated_data,
       random_seed=42,
   )

   # Step 5: Compare with heatmap
   fig_heatmap = heatmap_eval(
       real_data=real_data.head(50),
       generated_data=result.generated_data.head(50),
   )

See :doc:`methods` for more information on running experiments.
