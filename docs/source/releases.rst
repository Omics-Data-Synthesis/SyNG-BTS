Release Notes
=============

3.8.0
-------------------------

* Load the paper's 279 generated matrices, 87 processed empirical matrices
  and 29 raw-count matrices from the unified TCGA benchmark release.
* Inspect dataset-specific configurations with ``ds.configurations`` and
  select the miRNA 1:50 models or the binary RNA-seq two-iteration AE head.
* Restore the exact inputs to supplement stages 05 and 06 with
  :func:`~syng_bts.materialize_tcga_inputs`.

3.6.1
-----

Improve numerical stability of SyntheSize confidence intervals using the analytic
Jacobian and scaled QR factorization. Intervals may change, while fitted curves
and the public API remain unchanged.

3.6.0
-----

* Add :func:`~syng_bts.fit_sample_sizes` and :class:`~syng_bts.LearningCurveFit`
  for reusable parameters, covariance, predictions, confidence intervals and
  fit/interval statuses, with JSON-compatible export.
* Make :func:`~syng_bts.plot_sample_sizes` use the same numerical implementation,
  preserving its public signature and weighted fitting method.
* Reject malformed or non-finite inputs explicitly. Retain valid curves when
  confidence intervals cannot be estimated.

See :doc:`synthesize` for usage, result fields and uncertainty assumptions.
