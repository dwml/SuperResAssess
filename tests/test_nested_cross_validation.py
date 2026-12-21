import pandas as pd
import pytest

from superresassess.assessment.enums import AssessmentEnum
from superresassess.data import DataLoaderConfig, CroppedDataLoaderConfig
from superresassess.experiments import ExperimentConfiguration
import superresassess.nested_cross_validation as ncv
from superresassess.nested_cross_validation import NestedCrossValidation
from superresassess.model import LitReCNN

N_INTERNAL_IMAGES = 20
SEED = 2024
TRAINING_DATALOADER_CONFIG = CroppedDataLoaderConfig(
    seed=SEED,
    dict_keys=("img", "lab"),
    batch_size=32,
    num_workers=41,
    roi_size=(32, 32, 32),
    samples_per_image=200,
    limit_train_batches=20,
)
VALIDATION_DATALOADER_CONFIG = DataLoaderConfig(
    seed=SEED,
    dict_keys=("img", "lab"),
    batch_size=1,
    num_workers=41,
)
TESTING_DATALOADER_CONFIG = DataLoaderConfig(
    seed=SEED,
    dict_keys=("img", "lab"),
    batch_size=1,
    num_workers=41,
)


@pytest.fixture
def assessment_config(tmp_path):
    return ExperimentConfiguration(
        assessment_method=AssessmentEnum("k_fold_cross_validation"),
        train_val_test_ratio=(0.6, 0.2, 0.2),
        log_path=tmp_path,
        learning_rate=1e-3,
        max_epochs=2,
        training_dataloader_config=TRAINING_DATALOADER_CONFIG,
        validation_dataloader_config=VALIDATION_DATALOADER_CONFIG,
        testing_dataloader_config=TESTING_DATALOADER_CONFIG,
        n_internal_images=N_INTERNAL_IMAGES,
        experiment_id="00001",
        seed=SEED,
    )


class TestNestedCrossValidation:
    @pytest.fixture
    def nested(
        self,
        mock_recnn_config,
        mock_data_with_external,
        assessment_config,
    ):
        return NestedCrossValidation(
            LitReCNN,
            mock_recnn_config,
            mock_data_with_external,
            assessment_config,
        )

    def test_nested_cross_validation(self, nested):
        nested.assess()
        assert nested


class _RecordingFold:
    """Stands in for Fold: records the epoch limits of every training call."""

    def __init__(self, fold):
        self.log_path = fold.log_path
        self.experiment_id = fold.experiment_id
        self.min_epochs = fold.min_epochs
        self.max_epochs = fold.max_epochs
        self.version = None
        self.inner_calls = []
        self.refit_calls = []

    def train_and_validate_model(self, train_data, validation_data):
        self.inner_calls.append((self.version, self.min_epochs, self.max_epochs))
        return None, None

    def train_model(self, train_data, checkpoint_path):
        self.refit_calls.append((self.version, self.min_epochs, self.max_epochs))


class TestNestedEpochLimits:
    """The epoch count fixed for one outer refit must not cap the next inner
    loop, and the final refit must use the median of the outer epoch counts."""

    # Best epoch (0-based, as in metrics.csv) of each inner run.
    INNER_BEST = {
        f"assessment{ii}_{jj}": epoch
        for ii, outer in enumerate(
            [[38, 40, 41, 39], [50, 52, 49, 51], [30, 29, 31, 28],
             [44, 45, 43, 46], [35, 36, 34, 37]]
        )
        for jj, epoch in enumerate(outer)
    }
    # Median of each outer fold's inner best epochs, 1-based and truncated.
    OUTER_EPOCHS = [40, 51, 30, 45, 36]
    # Median of OUTER_EPOCHS; deliberately differs from the last fold's 36.
    FINAL_EPOCHS = 40

    @pytest.fixture
    def nested(
        self,
        mock_recnn_config,
        mock_data_with_external,
        assessment_config,
        monkeypatch,
    ):
        monkeypatch.setattr(
            ncv,
            "_load_best_row_from_csv",
            lambda path: pd.Series(
                {"epoch": self.INNER_BEST[path.parent.name], "validation_loss": 1.0}
            ),
        )
        nested = NestedCrossValidation(
            LitReCNN,
            mock_recnn_config,
            mock_data_with_external,
            assessment_config,
        )
        nested.fold = _RecordingFold(nested.fold)
        return nested

    def test_inner_loops_are_not_capped(self, nested):
        nested.assess()
        limits = [(lo, hi) for _, lo, hi in nested.fold.inner_calls]
        assert limits == [(0, nested.experiment_config.max_epochs)] * 20

    def test_outer_refits_use_inner_median(self, nested):
        nested.assess()
        limits = [(lo, hi) for _, lo, hi in nested.fold.refit_calls[:5]]
        assert limits == [(e, e) for e in self.OUTER_EPOCHS]

    def test_final_refit_uses_median_of_outer(self, nested):
        nested.assess()
        assert nested.fold.refit_calls[5] == ("refit", self.FINAL_EPOCHS, self.FINAL_EPOCHS)
