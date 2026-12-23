"""
Tests for core experiment functions including integration training tests.

Tests cover:
- generate() returns SyngResult with correct structure
- pilot_study() returns PilotResult with correct runs dict
- transfer() pre-trains, fine-tunes, and returns SyngResult (single-run only)
- Internal helpers: _build_loss_df, _parse_model_spec, _compute_new_size
- Column names preservation, output_dir persistence
- Legacy names are removed
"""

import inspect
import warnings
from contextlib import nullcontext

import pandas as pd
import pytest
import torch

from syng_bts import generate, pilot_study, transfer
from syng_bts.core import (
    _build_loss_df,
    _compute_new_size,
    _parse_model_spec,
    _resolve_early_stopping_config,
)
from syng_bts.data_utils import resolve_data
from syng_bts.helper_training import TrainedModel
from syng_bts.result import PilotResult, SyngResult

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NUM_FEATURES = 50
FAST_EPOCHS = 2
BATCH_FRAC = 0.5
LR = 0.001


# =========================================================================
# Import tests
# =========================================================================
class TestExperimentImports:
    """Test experiment functions are importable and legacy names are removed."""

    def test_generate_import(self):
        from syng_bts import generate

        assert generate is not None
        assert callable(generate)

    def test_pilot_study_import(self):
        from syng_bts import pilot_study

        assert pilot_study is not None
        assert callable(pilot_study)

    def test_transfer_import(self):
        from syng_bts import transfer

        assert transfer is not None
        assert callable(transfer)

    def test_legacy_names_not_importable(self):
        """Legacy function names should not be importable."""
        with pytest.raises(ImportError):
            from syng_bts import PilotExperiment  # noqa: F401

        with pytest.raises(ImportError):
            from syng_bts import ApplyExperiment  # noqa: F401

        with pytest.raises(ImportError):
            from syng_bts import TransferExperiment  # noqa: F401

    def test_helper_training_module_exists(self):
        from syng_bts import helper_training

        assert helper_training is not None

    def test_helper_utils_module_exists(self):
        from syng_bts import helper_utils

        assert helper_utils is not None

    def test_helper_models_module_exists(self):
        from syng_bts import helper_models

        assert helper_models is not None

    def test_generate_signature_removes_save_model(self):
        sig = inspect.signature(generate)
        assert "save_model" not in sig.parameters

    def test_generate_signature_removes_pre_model(self):
        """generate() no longer exposes a pre_model parameter."""
        sig = inspect.signature(generate)
        assert "pre_model" not in sig.parameters

    def test_pilot_study_signature_removes_pre_model(self):
        """pilot_study() no longer exposes a pre_model parameter."""
        sig = inspect.signature(pilot_study)
        assert "pre_model" not in sig.parameters


# =========================================================================
# _parse_model_spec
# =========================================================================
class TestParseModelSpec:
    """Unit tests for _parse_model_spec."""

    @pytest.mark.parametrize(
        "spec, expected",
        [
            ("VAE1-10", ("VAE", 1, 10)),
            ("AE1-1", ("AE", 1, 1)),
            ("CVAE1-20", ("CVAE", 1, 20)),
            ("GAN", ("GAN", 1, 1)),
            ("maf", ("maf", 1, 1)),
            ("VAE2-5", ("VAE", 2, 5)),
            ("CVAE3-10", ("CVAE", 3, 10)),
            ("VAE1-0.5", ("VAE", 1, 0.5)),
            ("CVAE0.5-2.5", ("CVAE", 0.5, 2.5)),
            ("VAE10-1", ("VAE", 10, 1)),
            ("VAE1+10", ("VAE", 1, 10)),
            ("maf-split-glow", ("maf-split-glow", 1, 1)),
        ],
    )
    def test_parse_model_spec(self, spec, expected):
        assert _parse_model_spec(spec) == expected

    @pytest.mark.parametrize("spec", ["VAE1-1e-3", "CVAE1-0.5x", "VAE1-", "VAE1--2"])
    def test_invalid_weights(self, spec):
        with pytest.raises(ValueError, match="Invalid model specification"):
            _parse_model_spec(spec)


# =========================================================================
# _build_loss_df
# =========================================================================
class TestBuildLossDf:
    """Unit tests for _build_loss_df across all model families."""

    @pytest.mark.parametrize(
        "log, modelname, expected_columns, expected_len",
        [
            (
                {
                    "val_kl_loss_per_batch": [1.0, 0.5],
                    "val_reconstruction_loss_per_batch": [2.0, 1.5],
                },
                "VAE",
                ["kl", "recons"],
                2,
            ),
            (
                {
                    "train_loss_per_batch": [100.0, 90.0],
                    "val_loss_per_batch": [110.0, 95.0],
                },
                "AE",
                ["train_loss", "val_loss"],
                2,
            ),
            (
                {
                    "train_kl_loss_per_batch": [1.0],
                    "train_reconstruction_loss_per_batch": [2.0],
                },
                "CVAE",
                ["kl", "recons"],
                1,
            ),
            (
                {
                    "train_discriminator_loss_per_batch": [3.0, 2.5],
                    "train_generator_loss_per_batch": [1.0, 0.8],
                },
                "GAN",
                ["discriminator", "generator"],
                2,
            ),
            (
                {
                    "train_discriminator_loss_per_batch": [3.0],
                    "train_generator_loss_per_batch": [1.0],
                },
                "WGAN",
                ["discriminator", "generator"],
                1,
            ),
            (
                {
                    "train_discriminator_loss_per_batch": [3.0],
                    "train_generator_loss_per_batch": [1.0],
                },
                "WGANGP",
                ["discriminator", "generator"],
                1,
            ),
            ({"train_loss_per_epoch": [10.0, 9.0, 8.0]}, "maf", ["train_loss"], 3),
            ({"train_loss_per_epoch": [5.0, 4.0]}, "realnvp", ["train_loss"], 2),
            ({"train_loss_per_epoch": [5.0]}, "glow", ["train_loss"], 1),
        ],
    )
    def test_build_loss_df(self, log, modelname, expected_columns, expected_len):
        df = _build_loss_df(log, modelname)
        assert list(df.columns) == expected_columns
        assert len(df) == expected_len


# =========================================================================
# Log2 sanity checks (_prepare_data validation)
# =========================================================================
class TestLog2SanityChecks:
    """Test validation of log2 preprocessing to prevent double-logging."""

    def test_negative_values_with_apply_log_raises(self):
        """Negative values should raise ValueError when apply_log=True."""
        import pandas as pd

        df_with_negatives = pd.DataFrame({"x": [1, 2, -1], "y": [3, 4, 5]})
        with pytest.raises(ValueError, match="negative values"):
            generate(df_with_negatives, apply_log=True, epoch=1, verbose="silent")

    @pytest.mark.parametrize(
        "model", ["AE", "VAE1-10", "CVAE1-10", "GAN", "WGAN", "WGANGP"]
    )
    def test_negative_input_warns_for_relu_outputs(self, sample_data, model):
        with pytest.warns(UserWarning, match="cannot reproduce negative values"):
            generate(sample_data - 5, model=model, apply_log=False, epoch=1, new_size=5)

    def test_negative_input_no_relu_warning_for_flow(self, sample_data):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", ".*negative values", UserWarning)
            generate(sample_data - 5, model="maf", apply_log=False, epoch=1, new_size=5)

    def test_negative_input_warns_once_across_pilot_draws(self, sample_data):
        with pytest.warns(UserWarning, match="negative values") as caught:
            pilot_study(
                sample_data - 5, [10], n_draws=2, apply_log=False, epoch=1, model="AE"
            )
        assert len(caught) == 1

    @pytest.mark.parametrize("source_shift, target_shift", [(5, 0), (0, 5), (5, 5)])
    def test_transfer_checks_both_inputs(self, sample_data, source_shift, target_shift):
        with pytest.warns(UserWarning, match="negative values") as caught:
            transfer(
                sample_data - source_shift,
                sample_data - target_shift,
                apply_log=False,
                epoch=1,
                new_size=5,
            )
        assert len(caught) == 1

    def test_non_integer_values_with_apply_log_warns(self):
        """Non-integer values should warn when apply_log=True."""
        import pandas as pd

        df_non_int = pd.DataFrame(
            {
                "x": [1.5, 2.3, 3.7, 4.1, 5.2, 6.8, 7.9, 8.4, 9.1, 10.5],
                "y": [4.2, 5.1, 6.9, 7.3, 8.6, 9.2, 10.1, 11.4, 12.7, 13.5],
            }
        )
        with pytest.warns(UserWarning, match="non-integer values"):
            generate(df_non_int, apply_log=True, epoch=1, verbose="silent", model="AE")

    def test_integer_values_with_apply_log_no_warning(self):
        """Integer values should not warn when apply_log=True."""
        import warnings

        import pandas as pd

        df_int = pd.DataFrame(
            {
                "x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                "y": [4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            # Should not raise a UserWarning
            result = generate(
                df_int, apply_log=True, epoch=1, verbose="silent", model="AE"
            )
            assert result is not None

    def test_apply_log_false_allows_non_integers(self):
        """apply_log=False should allow non-integer values without warning."""
        import warnings

        import pandas as pd

        df_non_int = pd.DataFrame(
            {
                "x": [1.5, 2.3, 3.7, 4.1, 5.2, 6.8, 7.9, 8.4, 9.1, 10.5],
                "y": [4.2, 5.1, 6.9, 7.3, 8.6, 9.2, 10.1, 11.4, 12.7, 13.5],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            # Should not raise any UserWarning
            result = generate(
                df_non_int, apply_log=False, epoch=1, verbose="silent", model="AE"
            )
            assert result is not None


# =========================================================================
# Result schema verification
# =========================================================================
class TestResultSchema:
    """Verify result structure contracts documented in result_structure.md.

    Each test trains a model for 2 epochs and checks that the returned
    SyngResult has the correct loss columns, generated shape, and
    reconstruction presence/absence for that model family.
    """

    def test_ae_schema(self, sample_data):
        """AE: loss=[train_loss, val_loss], has reconstruction, columns match."""
        result = generate(
            data=sample_data,
            model="AE",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, SyngResult)
        # Loss columns
        assert list(result.loss.columns) == ["train_loss", "val_loss"]
        assert len(result.loss) > 0
        # Generated shape and column names
        assert result.generated_data.shape == (5, NUM_FEATURES)
        assert list(result.generated_data.columns) == list(sample_data.columns)
        # Reconstruction present
        assert result.reconstructed_data is not None
        assert result.reconstructed_data.shape[1] == NUM_FEATURES
        # Metadata
        assert result.metadata["modelname"] == "AE"

    def test_vae_schema(self, sample_data):
        """VAE: loss=[kl, recons], has reconstruction, columns match."""
        result = generate(
            data=sample_data,
            model="VAE1-10",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, SyngResult)
        assert list(result.loss.columns) == ["kl", "recons"]
        assert len(result.loss) > 0
        assert result.generated_data.shape == (5, NUM_FEATURES)
        assert list(result.generated_data.columns) == list(sample_data.columns)
        assert result.reconstructed_data is not None
        assert result.reconstructed_data.shape[1] == NUM_FEATURES
        assert result.metadata["modelname"] == "VAE"
        assert result.metadata["kl_weight"] == 10

    def test_gan_schema(self, sample_data):
        """GAN: loss=[discriminator, generator], no reconstruction."""
        result = generate(
            data=sample_data,
            model="GAN",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, SyngResult)
        assert list(result.loss.columns) == ["discriminator", "generator"]
        assert len(result.loss) > 0
        assert result.generated_data.shape == (5, NUM_FEATURES)
        assert list(result.generated_data.columns) == list(sample_data.columns)
        assert result.reconstructed_data is None
        assert result.metadata["modelname"] == "GAN"

    def test_flow_schema(self, sample_data):
        """Flow (maf): loss=[train_loss], no reconstruction."""
        result = generate(
            data=sample_data,
            model="maf",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, SyngResult)
        assert list(result.loss.columns) == ["train_loss"]
        assert len(result.loss) > 0
        assert result.generated_data.shape == (5, NUM_FEATURES)
        assert list(result.generated_data.columns) == list(sample_data.columns)
        assert result.reconstructed_data is None
        assert result.metadata["modelname"] == "maf"

    def test_metadata_keys_present(self, sample_data):
        """All standard metadata keys populated for a basic generate() call."""
        result = generate(
            data=sample_data,
            model="VAE1-10",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        expected_keys = {
            "model",
            "modelname",
            "dataname",
            "num_epochs",
            "epochs_trained",
            "seed",
            "kl_weight",
            "input_shape",
        }
        assert expected_keys.issubset(result.metadata.keys()), (
            f"Missing metadata keys: {expected_keys - result.metadata.keys()}"
        )
        assert result.metadata["input_shape"] == (20, NUM_FEATURES)

    def test_model_state_present(self, sample_data):
        """model_state is a non-empty dict after training."""
        result = generate(
            data=sample_data,
            model="VAE1-10",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result.model_state, dict)
        assert len(result.model_state) > 0

    def test_column_order_preservation(self, sample_data):
        """Column order is preserved across all DataFrames (original, generated, reconstructed).

        This test verifies that column order is maintained throughout the entire
        data pipeline, from input through tensor operations to final DataFrames.
        """
        # Use AE model which produces reconstruction, and apply_log to test inverse transform
        result = generate(
            data=sample_data,
            model="AE",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            apply_log=True,  # Test inverse transform path
        )

        # Get expected column order from input
        expected_cols = list(sample_data.columns)

        # Verify original_data preserves column order
        assert result.original_data is not None
        assert list(result.original_data.columns) == expected_cols, (
            "original_data column order differs from input"
        )

        # Verify generated_data preserves column order
        assert list(result.generated_data.columns) == expected_cols, (
            "generated_data column order differs from input"
        )

        # Verify reconstructed_data preserves column order
        assert result.reconstructed_data is not None
        assert list(result.reconstructed_data.columns) == expected_cols, (
            "reconstructed_data column order differs from input"
        )

        # Verify all three match each other
        assert list(result.generated_data.columns) == list(result.original_data.columns)
        assert list(result.reconstructed_data.columns) == list(
            result.original_data.columns
        )

    def test_pilot_result_schema(self, sample_data):
        """PilotResult.runs has correct keys and each value is a SyngResult."""
        result = pilot_study(
            data=sample_data,
            pilot_size=[10],
            model="VAE1-10",
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, PilotResult)
        assert len(result.runs) == 5
        for (psize, draw), run in result.runs.items():
            assert psize == 10
            assert 1 <= draw <= 5
            assert isinstance(run, SyngResult)
            assert list(run.loss.columns) == ["kl", "recons"]
            assert list(run.generated_data.columns) == list(sample_data.columns)


# =========================================================================
# Early stopping logic
# =========================================================================
class TestResolveEarlyStoppingConfig:
    """Unit tests for _resolve_early_stopping_config() helper function.

    Directly tests the four-way interaction between epoch and
    early_stop_patience parameters without training models.
    """

    @pytest.mark.parametrize(
        "call_kwargs, expected",
        [
            (
                # epoch + early_stop_patience → early_stop=True, num_epochs=epoch
                {
                    "epoch": 500,
                    "early_stop_patience": 2,
                    "default_max_epochs": 1000,
                    "default_patience": 30,
                },
                (500, True, 2),
            ),
            (
                # epoch only → early_stop=False, num_epochs=epoch
                {
                    "epoch": 500,
                    "early_stop_patience": None,
                    "default_max_epochs": 1000,
                    "default_patience": 30,
                },
                (500, False, 30),
            ),
            (
                # early_stop_patience only → early_stop=True, num_epochs=default_max
                {
                    "epoch": None,
                    "early_stop_patience": 2,
                    "default_max_epochs": 1000,
                    "default_patience": 30,
                },
                (1000, True, 2),
            ),
            (
                # neither → early_stop=True, num_epochs=default_max, patience=default
                {
                    "epoch": None,
                    "early_stop_patience": None,
                    "default_max_epochs": 1000,
                    "default_patience": 30,
                },
                (1000, True, 30),
            ),
            (
                # custom defaults respected
                {
                    "epoch": None,
                    "early_stop_patience": None,
                    "default_max_epochs": 500,
                    "default_patience": 15,
                },
                (500, True, 15),
            ),
        ],
        ids=["both", "epoch_only", "patience_only", "neither", "custom_defaults"],
    )
    def test_resolve_early_stopping_config_happy(self, call_kwargs, expected):
        """Happy-path combinations return correct (num_epochs, early_stop, early_stop_num)."""
        num_epochs, early_stop, early_stop_num = _resolve_early_stopping_config(
            **call_kwargs
        )
        assert (num_epochs, early_stop, early_stop_num) == expected

    @pytest.mark.parametrize(
        "call_kwargs, exc_type, match",
        [
            (
                {
                    "epoch": 0,
                    "early_stop_patience": 5,
                    "default_max_epochs": 1000,
                    "default_patience": 30,
                },
                ValueError,
                "epoch must be a positive integer",
            ),
            (
                {
                    "epoch": -1,
                    "early_stop_patience": None,
                    "default_max_epochs": 1000,
                    "default_patience": 30,
                },
                ValueError,
                "epoch must be a positive integer",
            ),
            (
                {
                    "epoch": None,
                    "early_stop_patience": 0,
                    "default_max_epochs": 1000,
                    "default_patience": 30,
                },
                ValueError,
                "early_stop_patience must be a positive integer",
            ),
            (
                {
                    "epoch": 1.5,
                    "early_stop_patience": None,
                    "default_max_epochs": 1000,
                    "default_patience": 30,
                },
                ValueError,
                "epoch must be a positive integer",
            ),
        ],
        ids=["epoch_zero", "epoch_negative", "patience_zero", "epoch_non_integer"],
    )
    def test_resolve_early_stopping_config_raises(self, call_kwargs, exc_type, match):
        """Invalid inputs raise the expected exception."""
        with pytest.raises(exc_type, match=match):
            _resolve_early_stopping_config(**call_kwargs)


# =========================================================================
# _compute_new_size
# =========================================================================
class TestComputeNewSize:
    """Unit tests for _compute_new_size."""

    def test_single_group(self):
        labels = torch.zeros(20)
        assert _compute_new_size(labels, 20, 500) == 500

    def test_list_with_groups(self):
        labels = torch.tensor([0.0] * 12 + [1.0] * 8)
        assert _compute_new_size(labels, 20, [300, 200]) == [300, 200]

    def test_rounding_indivisible(self):
        """When new_size cannot be evenly split, total still equals new_size."""
        labels = torch.tensor([0.0] * 7 + [1.0] * 3)
        with pytest.warns(UserWarning, match="preserves the original class ratio"):
            result = _compute_new_size(labels, 10, 11)
        assert isinstance(result, list)
        assert sum(result) == 11  # total preserved exactly
        # 7/10 * 11 = 7.7 → round → 8; 11 - 8 = 3
        assert result == [8, 3]

    def test_unbalanced_two_groups(self):
        labels = torch.tensor([0.0] * 12 + [1.0] * 8)
        with pytest.warns(UserWarning, match="preserves the original class ratio"):
            result = _compute_new_size(labels, 20, 500)
        assert result == [300, 200]

    def test_balanced_two_groups(self):
        labels = torch.tensor([0.0] * 10 + [1.0] * 10)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _compute_new_size(labels, 20, 500)

        assert result == [250, 250]
        assert not any(
            "preserves the original class ratio" in str(w.message) for w in caught
        )

    # Raise-test variants — labels differ per row, so each is passed directly.
    _TWO_GROUP_LABELS = torch.tensor([0.0] * 12 + [1.0] * 8)
    _SINGLE_GROUP_LABELS = torch.zeros(20)

    @pytest.mark.parametrize(
        "labels_spec, new_size, exc_type, match",
        [
            ("single", [100, 200], ValueError, "requires grouped data"),
            ("two", [100, 200, 300], ValueError, "list length"),
            ("two", True, TypeError, r"must be an int or list\[int\]"),
            ("two", -1, ValueError, "must be non-negative"),
            ("two", [100, 100.5], TypeError, "list values must be integers"),
            ("two", [100, -1], ValueError, "list values must be non-negative"),
        ],
        ids=[
            "list_without_groups",
            "list_wrong_length",
            "int_bool",
            "int_negative",
            "list_non_integer",
            "list_negative",
        ],
    )
    def test_compute_new_size_raises(self, labels_spec, new_size, exc_type, match):
        """Invalid inputs raise the expected exception."""
        labels = (
            self._SINGLE_GROUP_LABELS
            if labels_spec == "single"
            else self._TWO_GROUP_LABELS
        )
        with pytest.raises(exc_type, match=match):
            _compute_new_size(labels, len(labels), new_size)


# =========================================================================
# generate()
# =========================================================================
class TestGenerate:
    """Integration tests for generate() — fast config (2 epochs)."""

    def test_no_files_without_output_dir(self, sample_data, temp_dir):
        """generate() without output_dir should not write files."""
        before = set(temp_dir.rglob("*"))
        generate(
            data=sample_data,
            model="VAE1-10",
            new_size=10,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        after = set(temp_dir.rglob("*"))
        assert before == after

    def test_saves_with_output_dir(self, sample_data, temp_dir):
        """generate() with output_dir should persist files."""
        generate(
            data=sample_data,
            model="VAE1-10",
            new_size=10,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            output_dir=str(temp_dir),
        )
        files = list(temp_dir.rglob("*.csv"))
        assert len(files) > 0, "Expected CSV files in output_dir"

    @pytest.mark.parametrize("source", ["csv", "bundled", "dataframe"])
    def test_generate_accepts_input_sources(self, sample_csv_file, source):
        """generate() accepts a CSV path, a bundled-dataset name, or a DataFrame."""
        if source == "csv":
            data = sample_csv_file
        elif source == "bundled":
            data = "SKCMPositive_4"
        else:  # dataframe
            data, _groups = resolve_data("SKCMPositive_4")
        result = generate(
            data=data,
            model="VAE1-10",
            new_size=10,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, SyngResult)
        assert len(result.generated_data) == 10
        assert result.generated_data.shape[1] > 0

    @pytest.mark.parametrize(
        "model, expected_recon, expected_kl",
        [("VAE1-10", 1, 10), ("VAE2-5", 2, 5), ("VAE1-0.5", 1, 0.5)],
    )
    def test_metadata_recon_and_kl_weights(
        self, sample_data, model, expected_recon, expected_kl
    ):
        """modelname + reconstruction/kl weights are recorded in metadata."""
        result = generate(
            data=sample_data,
            model=model,
            new_size=10,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert result.metadata["modelname"] == "VAE"
        assert result.metadata["reconstruction_term_weight"] == expected_recon
        assert result.metadata["kl_weight"] == expected_kl

    def test_epochs_trained_metadata_within_bounds(self, sample_data):
        result = generate(
            data=sample_data,
            model="VAE1-10",
            new_size=10,
            epoch=6,
            early_stop_patience=1,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert result.metadata["epochs_trained"] > 0
        assert result.metadata["epochs_trained"] <= result.metadata["num_epochs"]

    def test_epochs_trained_uses_training_output_value(self, sample_data, monkeypatch):
        import torch.nn as nn

        import syng_bts.core as exp
        from syng_bts.core import TrainingContext

        fake_model = nn.Linear(NUM_FEATURES, NUM_FEATURES)

        def fake_orchestrate(*args, **kwargs):
            trained = TrainedModel(
                model=fake_model,
                model_state=fake_model.state_dict(),
                arch_params={
                    "family": "ae",
                    "modelname": "AE",
                    "num_features": NUM_FEATURES,
                    "latent_size": 64,
                },
                log_dict={
                    "train_loss_per_batch": [1.0],
                    "val_loss_per_batch": [1.0],
                },
                epochs_trained=2,
            )
            ctx = TrainingContext(
                random_seed=123,
                val_ratio=0.2,
                batch_size=1,
                num_epochs=8,
                early_stop=False,
                early_stop_num=30,
                rawdata=torch.zeros((10, NUM_FEATURES)),
                rawlabels=torch.zeros(10),
            )
            return trained, ctx

        def fake_infer(trained, *, new_size, ctx, cap=False):
            gen = torch.zeros((5, NUM_FEATURES), dtype=torch.float32)
            recon = torch.zeros((10, NUM_FEATURES), dtype=torch.float32)
            return gen, recon

        monkeypatch.setattr(exp, "orchestrate_training", fake_orchestrate)
        monkeypatch.setattr(exp, "_infer_from_trained", fake_infer)

        result = generate(
            data=sample_data,
            model="AE",
            new_size=5,
            epoch=8,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )

        assert result.metadata["num_epochs"] == 8
        assert result.metadata["epochs_trained"] == 2

    def test_early_stop_default(self, sample_data):
        """epoch=None enables early stopping with patience."""
        result = generate(
            data=sample_data,
            model="VAE1-10",
            new_size=5,
            epoch=None,
            early_stop_patience=2,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, SyngResult)

    def test_unsupported_model_raises(self, sample_data):
        with pytest.raises(ValueError, match="Unsupported model"):
            generate(
                data=sample_data,
                model="UNKNOWN",
                new_size=5,
                epoch=FAST_EPOCHS,
                batch_frac=BATCH_FRAC,
                learning_rate=LR,
            )

    def test_generate_rejects_metadata_columns(self, sample_data):
        """generate() rejects user DataFrames with metadata-like columns."""
        bad = sample_data.copy()
        bad["groups"] = 0

        with pytest.raises(ValueError, match="metadata column"):
            generate(
                data=bad,
                model="VAE1-10",
                new_size=5,
                epoch=FAST_EPOCHS,
                batch_frac=BATCH_FRAC,
                learning_rate=LR,
            )

    def test_generate_rejects_non_numeric_columns(self, sample_data):
        """generate() rejects user DataFrames with non-numeric columns."""
        bad = sample_data.copy()
        bad["sample_name"] = "A"

        with pytest.raises(ValueError, match="non-numeric"):
            generate(
                data=bad,
                model="VAE1-10",
                new_size=5,
                epoch=FAST_EPOCHS,
                batch_frac=BATCH_FRAC,
                learning_rate=LR,
            )

    def test_generate_rejects_non_binary_groups(self, sample_data):
        """generate() enforces binary-group scope in v3.1."""
        groups = pd.Series(["A", "B", "C", "A", "B"] * 4)

        with pytest.raises(ValueError, match="supports only binary groups"):
            generate(
                data=sample_data,
                groups=groups,
                model="VAE1-10",
                new_size=5,
                epoch=FAST_EPOCHS,
                batch_frac=BATCH_FRAC,
                learning_rate=LR,
            )

    def test_save_writes_to_disk(self, sample_data, temp_dir):
        """SyngResult.save() writes correct files to output_dir."""
        result = generate(
            data=sample_data,
            model="VAE1-10",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        paths = result.save(temp_dir)
        assert "generated" in paths
        assert paths["generated"].exists()
        # Roundtrip: saved CSV should match generated_data
        df_back = pd.read_csv(paths["generated"])
        pd.testing.assert_frame_equal(
            df_back, result.generated_data, atol=1e-6, check_dtype=False
        )

    def test_cvae_generated_data_feature_only(self, sample_data):
        """CVAE generated_data is feature-only; labels in metadata."""
        groups = pd.Series([0] * 10 + [1] * 10)
        result = generate(
            data=sample_data,
            model="CVAE1-10",
            new_size=10,
            groups=groups,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        # generated_data should match original columns (no label)
        assert list(result.generated_data.columns) == list(sample_data.columns)
        assert "label" not in result.generated_data.columns
        # Labels stored in metadata
        assert result.metadata["generated_labels"] is not None
        assert len(result.metadata["generated_labels"]) == len(result.generated_data)
        # Non-CVAE models have None labels
        result2 = generate(
            data=sample_data,
            model="VAE1-10",
            new_size=10,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert result2.metadata["generated_labels"] is None

    @pytest.mark.parametrize(
        "new_size, expected_counts",
        [(50, {0: 30, 1: 20}), ([60, 40], {0: 60, 1: 40})],
    )
    def test_generate_vae_grouped_group_counts(
        self, sample_data, new_size, expected_counts
    ):
        """Non-CVAE grouped generation maps new_size to per-group counts (total implied)."""
        groups = pd.Series([0] * 12 + [1] * 8)
        warning_context = (
            pytest.warns(UserWarning, match="preserves the original class ratio")
            if isinstance(new_size, int)
            else nullcontext()
        )
        with warning_context:
            result = generate(
                data=sample_data,
                model="VAE1-10",
                new_size=new_size,
                groups=groups,
                epoch=FAST_EPOCHS,
                batch_frac=BATCH_FRAC,
                learning_rate=LR,
            )
        counts = result.generated_groups.value_counts()
        assert counts.loc[0] == expected_counts[0]
        assert counts.loc[1] == expected_counts[1]
        assert len(result.generated_data) == sum(expected_counts.values())

    @pytest.mark.parametrize("new_size", [100, [60, 40]])
    def test_generate_cvae_grouped_total_row_count(self, sample_data, new_size):
        """CVAE grouped generation returns the requested total row count."""
        groups = pd.Series([0] * 12 + [1] * 8)
        warning_context = (
            pytest.warns(UserWarning, match="preserves the original class ratio")
            if isinstance(new_size, int)
            else nullcontext()
        )
        with warning_context:
            result = generate(
                data=sample_data,
                model="CVAE1-10",
                new_size=new_size,
                groups=groups,
                epoch=FAST_EPOCHS,
                batch_frac=BATCH_FRAC,
                learning_rate=LR,
            )
        expected_total = new_size if isinstance(new_size, int) else sum(new_size)
        assert len(result.generated_data) == expected_total


# =========================================================================
# pilot_study()
# =========================================================================
class TestPilotStudy:
    """Integration tests for pilot_study()."""

    def test_pilot_study_rejects_metadata_columns(self, sample_data):
        """pilot_study() rejects user DataFrames with metadata-like columns."""
        bad = sample_data.copy()
        bad["samples"] = "TCGA-XX"

        with pytest.raises(ValueError, match="metadata column"):
            pilot_study(
                data=bad,
                pilot_size=[10],
                model="VAE1-10",
                epoch=FAST_EPOCHS,
                batch_frac=BATCH_FRAC,
                learning_rate=LR,
            )

    def test_pilot_run_metadata(self, sample_data):
        """Each run records pilot_size, draw, pilot_indices, and bounded epochs_trained."""
        result = pilot_study(
            data=sample_data,
            pilot_size=[10],
            model="VAE1-10",
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        for (psize, draw), run in result.runs.items():
            assert run.metadata["pilot_size"] == psize
            assert run.metadata["draw"] == draw
            assert isinstance(run.metadata["pilot_indices"], list)
            assert len(run.metadata["pilot_indices"]) == psize
            assert 0 < run.metadata["epochs_trained"] <= run.metadata["num_epochs"]

    def test_cvae_generated_data_excludes_label_column(self, sample_data):
        """CVAE generated_data is feature-only; labels in metadata."""
        result = pilot_study(
            data=sample_data,
            pilot_size=[10],
            model="CVAE1-10",
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        for run in result.runs.values():
            # generated_data should match original columns (no label)
            assert list(run.generated_data.columns) == list(sample_data.columns)
            assert "label" not in run.generated_data.columns
            # Labels stored in metadata
            assert "generated_labels" in run.metadata
            assert run.metadata["generated_labels"] is not None
            assert len(run.metadata["generated_labels"]) == len(run.generated_data)

    def test_saves_with_output_dir(self, sample_data, temp_dir):
        pilot_study(
            data=sample_data,
            pilot_size=[10],
            model="VAE1-10",
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            output_dir=str(temp_dir),
        )
        files = list(temp_dir.rglob("*.csv"))
        assert len(files) > 0

    def test_pilot_study_with_bundled_data(self):
        """pilot_study() works with a bundled dataset."""
        result = pilot_study(
            data="SKCMPositive_4",
            pilot_size=[10],
            model="VAE1-10",
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, PilotResult)
        assert len(result.runs) == 5

    def test_explicit_groups_override_bundled_groups(self):
        """Explicit groups take precedence over bundled groups."""
        grouped_df, _ = resolve_data("BRCASubtypeSel")
        groups_all_zero = pd.Series(["class0"] * len(grouped_df))

        result = pilot_study(
            data="BRCASubtypeSel",
            groups=groups_all_zero,
            pilot_size=[8],
            model="VAE1-10",
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )

        for run in result.runs.values():
            assert run.metadata["pilot_size"] == 8

    def test_pilot_study_rejects_non_binary_groups(self, sample_data):
        """pilot_study() enforces binary-group scope in v3.1."""
        groups = pd.Series(["A", "B", "C", "A", "B"] * 4)

        with pytest.raises(ValueError, match="supports only binary groups"):
            pilot_study(
                data=sample_data,
                groups=groups,
                pilot_size=[10],
                model="VAE1-10",
                epoch=FAST_EPOCHS,
                batch_frac=BATCH_FRAC,
                learning_rate=LR,
            )

    @pytest.mark.parametrize(
        "pilot_size, n_draws, expected_count, expected_keys",
        [
            ([8, 12], None, 10, None),
            ([10], 3, 3, None),
            ([8, 12], 2, 4, {(8, 1), (8, 2), (12, 1), (12, 2)}),
            ([10], 1, 1, {(10, 1)}),
        ],
    )
    def test_pilot_run_count(
        self, sample_data, pilot_size, n_draws, expected_count, expected_keys
    ):
        """pilot_size × n_draws determines the run count and keys."""
        kwargs = {} if n_draws is None else {"n_draws": n_draws}
        result = pilot_study(
            data=sample_data,
            pilot_size=pilot_size,
            model="VAE1-10",
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            **kwargs,
        )
        assert len(result.runs) == expected_count
        for (size, _), run in result.runs.items():
            assert len(run.generated_data) == size * (n_draws or 5)
        if expected_keys is not None:
            assert set(result.runs.keys()) == expected_keys

    @pytest.mark.parametrize(
        "n_draws, new_size, expected",
        [
            (2, None, {"B": 8, "A": 8}),
            (1, 20, {"B": 10, "A": 10}),
            (2, 20, {"B": 10, "A": 10}),
            (2, [3, 7], {"B": 3, "A": 7}),
        ],
    )
    def test_grouped_pilot_new_size(self, sample_data, n_draws, new_size, expected):
        result = pilot_study(
            data=sample_data,
            groups=pd.Series(["B"] * 12 + ["A"] * 8),
            pilot_size=[8],
            n_draws=n_draws,
            new_size=new_size,
            model="CVAE1-10",
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
        )
        assert len(result.runs) == n_draws
        for run in result.runs.values():
            assert run.generated_groups.value_counts().to_dict() == expected

    def test_pilot_new_size_uses_pilot_labels(self, sample_data, monkeypatch):
        """pilot_study computes grouped new_size from pilot-draw labels."""
        import torch.nn as nn

        import syng_bts.core as exp
        from syng_bts.core import TrainingContext

        fake_model = nn.Linear(NUM_FEATURES, NUM_FEATURES)
        groups = pd.Series([0] * 12 + [1] * 8)

        def fake_orchestrate(*args, **kwargs):
            rawdata = kwargs["rawdata"]
            rawlabels = kwargs["rawlabels"]
            trained = TrainedModel(
                model=fake_model,
                model_state=fake_model.state_dict(),
                arch_params={
                    "family": "ae",
                    "modelname": "AE",
                    "num_features": NUM_FEATURES,
                    "latent_size": 64,
                },
                log_dict={
                    "train_loss_per_batch": [1.0],
                    "val_loss_per_batch": [1.0],
                },
                epochs_trained=1,
            )
            ctx = TrainingContext(
                random_seed=123,
                val_ratio=0.2,
                batch_size=1,
                num_epochs=2,
                early_stop=False,
                early_stop_num=30,
                rawdata=rawdata,
                rawlabels=rawlabels,
            )
            return trained, ctx

        def fake_infer(trained, *, new_size, ctx, cap=False):
            n = int(new_size) if isinstance(new_size, int) else int(sum(new_size))
            gen = torch.zeros((n, NUM_FEATURES), dtype=torch.float32)
            recon = torch.zeros((10, NUM_FEATURES), dtype=torch.float32)
            return gen, recon

        def checking_compute(orilabels, n_samples, new_size):
            # If this uses full-dataset labels, these assertions fail.
            assert int(orilabels.shape[0]) == 16
            assert n_samples == 16
            return new_size

        monkeypatch.setattr(exp, "orchestrate_training", fake_orchestrate)
        monkeypatch.setattr(exp, "_infer_from_trained", fake_infer)
        monkeypatch.setattr(exp, "_compute_new_size", checking_compute)

        result = pilot_study(
            data=sample_data,
            groups=groups,
            pilot_size=[8],
            n_draws=1,
            model="VAE1-10",
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )

        assert isinstance(result, PilotResult)

    @pytest.mark.parametrize("n_draws", [0, -1, 1.5, True])
    def test_n_draws_invalid_raises(self, sample_data, n_draws):
        """pilot_study() validates n_draws as a positive integer."""
        with pytest.raises(ValueError, match="must be a positive integer"):
            pilot_study(
                data=sample_data,
                pilot_size=[10],
                n_draws=n_draws,
                model="VAE1-10",
                epoch=FAST_EPOCHS,
                batch_frac=BATCH_FRAC,
                learning_rate=LR,
            )


# =========================================================================
# transfer()
# =========================================================================
class TestTransfer:
    """Integration tests for transfer()."""

    def test_returns_syng_result(self, sample_data):
        """transfer() always returns SyngResult (single-run only)."""
        result = transfer(
            source_data=sample_data,
            target_data=sample_data,
            model="VAE1-10",
            new_size=10,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, SyngResult)

    def test_no_pilot_size_parameter(self):
        """transfer() no longer accepts pilot_size or n_draws parameters."""
        sig = inspect.signature(transfer)
        assert "pilot_size" not in sig.parameters
        assert "n_draws" not in sig.parameters
        assert "source_size" not in sig.parameters

    def test_transfer_without_output_dir_returns_result(self, sample_data):
        """transfer() without output_dir still returns a valid result."""
        result = transfer(
            source_data=sample_data,
            target_data=sample_data,
            model="VAE1-10",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, SyngResult)

    def test_saves_with_output_dir(self, sample_data, temp_dir):
        transfer(
            source_data=sample_data,
            target_data=sample_data,
            model="VAE1-10",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            output_dir=str(temp_dir),
        )
        # Saves target-phase outputs directly to output_dir
        assert any(temp_dir.iterdir())
        assert not (temp_dir / "Transfer").exists()

    def test_transfer_with_bundled_data(self):
        """transfer() works with bundled dataset names."""
        result = transfer(
            source_data="BRCA",
            target_data="PRAD",
            model="VAE1-10",
            new_size=10,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )
        assert isinstance(result, SyngResult)

    def test_transfer_forwards_groups_and_apply_log(self, sample_data, monkeypatch):
        """transfer() forwards groups and apply_log to data preparation."""
        import torch.nn as nn

        import syng_bts.core as exp
        from syng_bts.core import TrainingContext

        prep_calls: list[dict[str, object]] = []
        original_prepare = exp._prepare_data

        def tracking_prepare(**kwargs):
            prep_calls.append(kwargs)
            return original_prepare(**kwargs)

        fake_model = nn.Linear(NUM_FEATURES, NUM_FEATURES)

        def fake_orchestrate(**kwargs):
            trained = TrainedModel(
                model=fake_model,
                model_state=fake_model.state_dict(),
                arch_params={
                    "family": "ae",
                    "modelname": "AE",
                    "num_features": NUM_FEATURES,
                    "latent_size": 64,
                },
                log_dict={
                    "train_loss_per_batch": [1.0],
                    "val_loss_per_batch": [1.0],
                },
                epochs_trained=1,
            )
            ctx = TrainingContext(
                random_seed=123,
                val_ratio=0.2,
                batch_size=1,
                num_epochs=1,
                early_stop=False,
                early_stop_num=30,
                rawdata=torch.zeros((10, NUM_FEATURES)),
                rawlabels=torch.zeros(10),
            )
            return trained, ctx

        def fake_infer(trained, *, new_size, ctx, cap=False):
            return torch.zeros((5, NUM_FEATURES)), None

        monkeypatch.setattr(exp, "_prepare_data", tracking_prepare)
        monkeypatch.setattr(exp, "orchestrate_training", fake_orchestrate)
        monkeypatch.setattr(exp, "_infer_from_trained", fake_infer)

        source_groups = pd.Series([0] * len(sample_data))
        target_groups = pd.Series([0] * len(sample_data))

        result = transfer(
            source_data=sample_data,
            target_data=sample_data,
            source_groups=source_groups,
            target_groups=target_groups,
            apply_log=False,
            model="AE",
            new_size=5,
            epoch=1,
        )

        assert isinstance(result, SyngResult)
        # Two _prepare_data calls: source and target
        assert len(prep_calls) == 2
        assert prep_calls[0]["groups"] is source_groups
        assert prep_calls[1]["groups"] is target_groups
        assert prep_calls[0]["apply_log"] is False
        assert prep_calls[1]["apply_log"] is False

    def test_transfer_does_not_call_public_generate_or_pilot_study(
        self, sample_data, monkeypatch
    ):
        """transfer() uses direct internal orchestration, not public APIs."""
        import syng_bts.core as exp

        def fail_generate(*args, **kwargs):
            raise AssertionError("transfer() should not call public generate()")

        def fail_pilot_study(*args, **kwargs):
            raise AssertionError("transfer() should not call public pilot_study()")

        monkeypatch.setattr(exp, "generate", fail_generate)
        monkeypatch.setattr(exp, "pilot_study", fail_pilot_study)

        result = transfer(
            source_data=sample_data,
            target_data=sample_data,
            model="AE",
            new_size=5,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
        )

        assert isinstance(result, SyngResult)

    def test_transfer_passes_source_model_state_to_target(
        self, sample_data, monkeypatch
    ):
        """transfer() passes source model_state to target training."""
        import torch.nn as nn

        import syng_bts.core as exp
        from syng_bts.core import TrainingContext

        orchestrate_calls: list[dict[str, object]] = []
        fake_model = nn.Linear(NUM_FEATURES, NUM_FEATURES)

        def tracking_orchestrate(**kwargs):
            orchestrate_calls.append(kwargs)
            trained = TrainedModel(
                model=fake_model,
                model_state=fake_model.state_dict(),
                arch_params={
                    "family": "ae",
                    "modelname": "AE",
                    "num_features": NUM_FEATURES,
                    "latent_size": 64,
                },
                log_dict={
                    "train_loss_per_batch": [1.0],
                    "val_loss_per_batch": [1.0],
                },
                epochs_trained=1,
            )
            ctx = TrainingContext(
                random_seed=123,
                val_ratio=0.2,
                batch_size=1,
                num_epochs=1,
                early_stop=False,
                early_stop_num=30,
                rawdata=torch.zeros((10, NUM_FEATURES)),
                rawlabels=torch.zeros(10),
            )
            return trained, ctx

        def fake_infer(trained, *, new_size, ctx, cap=False):
            return torch.zeros((5, NUM_FEATURES)), None

        monkeypatch.setattr(exp, "orchestrate_training", tracking_orchestrate)
        monkeypatch.setattr(exp, "_infer_from_trained", fake_infer)

        transfer(
            source_data=sample_data,
            target_data=sample_data,
            model="AE",
            new_size=5,
            epoch=1,
        )

        # Two orchestrate_training calls: source (no model_state)
        # and target (with source model_state)
        assert len(orchestrate_calls) == 2
        assert orchestrate_calls[0].get("model_state") is None
        assert orchestrate_calls[1].get("model_state") is not None


# =========================================================================
# Slow integration tests
# =========================================================================
@pytest.mark.slow
class TestSlowTraining:
    """Integration tests for training with larger data or more epochs.

    These tests are marked as slow because they use more resources.
    Run with: pytest -m slow
    """

    def test_generate_vae_training(
        self, temp_dir, sample_csv_file, small_training_config
    ):
        """Test generate() trains VAE and returns correct result."""
        config = small_training_config

        result = generate(
            data=sample_csv_file,
            apply_log=False,
            new_size=10,
            model="VAE1-10",
            batch_frac=config["batch_frac"],
            learning_rate=config["learning_rate"],
            epoch=config["epoch"],
            random_seed=config["random_seed"],
            output_dir=temp_dir,
        )

        assert isinstance(result, SyngResult)
        assert isinstance(result.generated_data, pd.DataFrame)
        assert len(result.generated_data) == 10
        # Verify output files were created
        assert temp_dir.exists()

    def test_generate_creates_output(self, temp_dir, sample_csv_file):
        """Test that generate() creates output when output_dir is set."""
        output_dir = temp_dir / "test_output"

        result = generate(
            data=sample_csv_file,
            apply_log=False,
            new_size=5,
            model="VAE1-10",
            batch_frac=0.5,
            learning_rate=0.001,
            epoch=2,
            random_seed=42,
            output_dir=output_dir,
        )

        assert isinstance(result, SyngResult)
        assert output_dir.exists()
        assert output_dir.is_dir()


# =========================================================================
# Group propagation tests
# =========================================================================


class TestGroupPropagation:
    """Test that group info is threaded through generate/pilot/transfer."""

    def test_generate_no_groups_result_has_none(self, sample_data):
        """generate() without groups produces None group attributes."""
        result = generate(
            data=sample_data,
            model="VAE1-10",
            apply_log=False,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            random_seed=42,
        )
        assert result.original_groups is None
        assert result.generated_groups is None
        assert result.reconstructed_groups is None
        assert result.metadata.get("group_mapping") is None

    def test_generate_with_groups_populates_original_groups(self, sample_data):
        """generate() with explicit groups populates original_groups."""
        import numpy as np

        groups = np.array(["X"] * 10 + ["Y"] * 10)
        result = generate(
            data=sample_data,
            groups=groups,
            model="VAE1-10",
            apply_log=False,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            random_seed=42,
        )
        assert result.original_groups is not None
        assert len(result.original_groups) == 20
        assert set(result.original_groups.unique()) == {"X", "Y"}

    def test_generate_with_groups_stores_group_mapping(self, sample_data):
        """generate() stores group_mapping in metadata."""
        import numpy as np

        groups = np.array(["X"] * 10 + ["Y"] * 10)
        result = generate(
            data=sample_data,
            groups=groups,
            model="VAE1-10",
            apply_log=False,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            random_seed=42,
        )
        mapping = result.metadata.get("group_mapping")
        assert mapping is not None
        # Base group (groups[0] = "X") maps to label 0
        assert mapping[0] == "X"
        assert mapping[1] == "Y"

    def test_generate_cvae_with_groups_populates_generated_groups(self, sample_data):
        """CVAE generate() with groups produces generated_groups."""
        import numpy as np

        groups = np.array(["X"] * 10 + ["Y"] * 10)
        result = generate(
            data=sample_data,
            groups=groups,
            model="CVAE1-10",
            apply_log=False,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            random_seed=42,
        )
        assert result.generated_groups is not None
        assert len(result.generated_groups) == result.generated_data.shape[0]
        assert set(result.generated_groups.unique()).issubset({"X", "Y"})

    def test_prepare_data_group_mapping_consistency(self):
        """group_mapping preserves create_labels base-group convention."""
        import numpy as np

        from syng_bts.core import _prepare_data

        df = pd.DataFrame(np.random.rand(10, 5), columns=[f"g{i}" for i in range(5)])
        groups = np.array(["B", "B", "B", "B", "B", "A", "A", "A", "A", "A"])

        prep = _prepare_data(data=df, name=None, groups=groups, apply_log=False)

        # Base group = groups[0] = "B" → label 0
        assert prep.group_mapping is not None
        assert prep.group_mapping[0] == "B"
        assert prep.group_mapping[1] == "A"

    def test_generate_ae_with_groups_strips_blur_label(self, sample_data):
        """AE with groups: blur label column is stripped from generated data."""
        import numpy as np

        groups = np.array(["X"] * 10 + ["Y"] * 10)
        result = generate(
            data=sample_data,
            groups=groups,
            model="AE1-1",
            apply_log=False,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            random_seed=42,
        )
        # Generated data should have same number of columns as input
        assert result.generated_data.shape[1] == sample_data.shape[1]
        assert list(result.generated_data.columns) == list(sample_data.columns)

    @pytest.mark.slow
    def test_generate_bundled_brca_groups_populated(self):
        """generate() with BRCASubtypeSel_test (bundled groups) populates groups."""
        result = generate(
            data="BRCASubtypeSel_test",
            model="VAE1-10",
            apply_log=True,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            random_seed=42,
        )
        assert result.original_groups is not None
        assert len(result.original_groups) == result.original_data.shape[0]

    @pytest.mark.slow
    def test_generate_cvae_bundled_brca_original_groups_match_input(self):
        """CVAE generate() preserves bundled input groups in original_groups."""
        _, input_groups = resolve_data("BRCASubtypeSel_test")
        assert input_groups is not None

        result = generate(
            data="BRCASubtypeSel_test",
            model="CVAE1-10",
            apply_log=True,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            random_seed=42,
        )

        assert result.original_groups is not None
        assert len(result.original_groups) == len(input_groups)
        assert result.original_groups.tolist() == input_groups.tolist()


# =========================================================================
# CVAE Wide Network Integration
# =========================================================================
class TestCVAEWideNetwork:
    """Integration tests for the CVAE_wide_network parameter."""

    def test_generate_cvae_wide_network(self, sample_data):
        """generate() with CVAE_wide_network=True produces a valid result."""
        groups = pd.Series([0] * 10 + [1] * 10)
        result = generate(
            data=sample_data,
            model="CVAE1-10",
            new_size=10,
            groups=groups,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            CVAE_wide_network=True,
        )
        assert isinstance(result, SyngResult)
        assert result.generated_data.shape == (10, sample_data.shape[1])
        assert result.metadata["arch_params"]["wide_network"] is True

    def test_generate_cvae_standard_network_metadata(self, sample_data):
        """generate() with CVAE_wide_network=False stores False in arch_params."""
        groups = pd.Series([0] * 10 + [1] * 10)
        result = generate(
            data=sample_data,
            model="CVAE1-10",
            new_size=10,
            groups=groups,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            CVAE_wide_network=False,
        )
        assert result.metadata["arch_params"]["wide_network"] is False

    def test_generate_non_cvae_wide_network_ignored(self, sample_data):
        """CVAE_wide_network is accepted but ignored for non-CVAE models."""
        result = generate(
            data=sample_data,
            model="VAE1-10",
            new_size=10,
            epoch=FAST_EPOCHS,
            batch_frac=BATCH_FRAC,
            learning_rate=LR,
            CVAE_wide_network=True,
        )
        assert isinstance(result, SyngResult)
        assert "wide_network" not in result.metadata["arch_params"]
