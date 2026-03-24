#  Copyright © 2025 Emmi AI GmbH. All rights reserved.

from collections import defaultdict

import torch

from noether.core.callbacks.periodic import PeriodicDataIteratorCallback
from tutorial.schemas.callbacks import QueryBasedInferenceMetricsCallbackConfig

# Constants
DEFAULT_EVALUATION_MODES = [
    "surface_pressure",
    "surface_friction",
    "volume_velocity",
    "volume_pressure",
    "volume_vorticity",
]

METRIC_SUFFIX_TARGET = "_target"


class MetricType:
    """Metric type identifiers."""

    MSE = "mse"
    MAE = "mae"
    L2ERR = "l2err"


class QueryBasedInferenceMetricsCallback(PeriodicDataIteratorCallback):
    def __init__(self, callback_config: QueryBasedInferenceMetricsCallbackConfig, **kwargs):
        super().__init__(callback_config, **kwargs)

        self.dataset_key = callback_config.dataset_key
        self.evaluation_modes = DEFAULT_EVALUATION_MODES
        self.dataset_normalizers = self.data_container.get_dataset(self.dataset_key).normalizers

        self.num_volume_anchors = callback_config.num_volume_anchors
        self.num_surface_anchors = callback_config.num_surface_anchors
        self.num_volume_query_points = callback_config.num_volume_query_points
        self.num_surface_query_points = callback_config.num_surface_query_points

    def _denormalize(
        self, predictions: torch.Tensor, targets: torch.Tensor, key: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Denormalize predictions and targets using the appropriate normalizer.

        This method finds the specific normalizer for the given key and uses it to denormalize,
        instead of calling pipeline.denormalize which would process the entire pipeline.

        Args:
            predictions: Tensor containing the predictions to denormalize
            targets: Tensor containing the targets to denormalize
            key: Key to identify the normalizer for denormalization

        Returns:
            Tuple of (denormalized_predictions, denormalized_targets)

        Raises:
            KeyError: If no normalizer is found for the given key
        """
        try:
            normalizer = self.dataset_normalizers[key]
        except KeyError as e:
            raise KeyError(
                f"No normalizer found for key '{key}'. Available normalizers: {list(self.dataset_normalizers.keys())}"
            ) from e

        denormalized_predictions = normalizer.inverse(predictions.cpu())
        denormalized_targets = normalizer.inverse(targets.cpu())
        return denormalized_predictions, denormalized_targets

    def _compute_metrics(
        self, denormalized_predictions: torch.Tensor, denormalized_targets: torch.Tensor, field_name: str
    ) -> dict[str, torch.Tensor]:
        """
        Compute evaluation metrics for predictions vs targets.

        Calculates Mean Squared Error (MSE), Mean Absolute Error (MAE),
        and relative L2 error for the given field.

        Args:
            denormalized_predictions: Denormalized prediction tensor
            denormalized_targets: Denormalized target tensor
            field_name: Name of the field being evaluated (used for metric naming)

        Returns:
            Dictionary mapping metric names to computed values
        """

        denormalized_predictions, denormalized_targets = self._align_chunk_sizes(
            prediction=denormalized_predictions, target=denormalized_targets
        )
        delta = denormalized_predictions - denormalized_targets

        metrics = {
            f"{field_name}_{MetricType.MSE}": (delta**2).mean(),
            f"{field_name}_{MetricType.MAE}": delta.abs().mean(),
        }

        # L2 relative error (avoid division by zero)
        target_norm = denormalized_targets.norm()
        if target_norm > 1e-8:
            metrics[f"{field_name}_{MetricType.L2ERR}"] = delta.norm() / target_norm
        else:
            self.logger.warning(f"Target norm too small for {field_name}, skipping L2 error")

        return metrics

    def _run_model_query_inference(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Run model inference, optionally in chunks.

        Args:
            batch: Input batch dictionary

        Returns:
            Dictionary of model outputs
        """

        surface_anchors = batch["surface_anchor_position"][:, : self.num_surface_anchors]
        volume_anchors = batch["volume_anchor_position"][:, : self.num_volume_anchors]
        surface_query_points = batch["surface_anchor_position"][:, self.num_surface_anchors :]
        volume_query_points = batch["volume_anchor_position"][:, self.num_volume_anchors :]

        num_surface_batches = surface_query_points.shape[1] // self.num_surface_query_points
        num_volume_batches = volume_query_points.shape[1] // self.num_volume_query_points

        model_outputs = defaultdict(list)
        anchors_output = {}
        for i in range(min(num_surface_batches, num_volume_batches)):
            surface_queries = surface_query_points[
                :, i * self.num_surface_query_points : (i + 1) * self.num_surface_query_points
            ]
            volume_queries = volume_query_points[
                :, i * self.num_volume_query_points : (i + 1) * self.num_volume_query_points
            ]

            out = self.model(
                geometry_position=batch["geometry_position"],
                geometry_supernode_idx=batch["geometry_supernode_idx"],
                geometry_batch_idx=batch["geometry_batch_idx"],
                surface_anchor_position=surface_anchors,
                volume_anchor_position=volume_anchors,
                query_surface_position=surface_queries,
                query_volume_position=volume_queries,
            )

            for key, value in out.items():
                if key.startswith("query_"):  # only append query outputs or the first batch of other outputs
                    key = key.replace("query_", "")  # remove "query_" prefix for the output keys
                    model_outputs[key].append(value)
                else:
                    if i == 0:
                        anchors_output[key] = value
                    elif not torch.allclose(anchors_output[key], value, atol=1e-4):
                        raise ValueError(
                            f"Non-query output '{key}' differs across batches, which is unexpected. Please check the model outputs."
                        )

        return {key: torch.cat(chunks, dim=1) for key, chunks in model_outputs.items()}

    def _align_chunk_sizes(self, prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Align prediction and target sizes when using chunked inference.

        Args:
            prediction: Prediction tensor
            target: Target tensor

        Returns:
            Tuple of (aligned_prediction, aligned_target)
        """
        if prediction.shape[1] != target.shape[1]:
            min_size = min(prediction.shape[1], target.shape[1])
            prediction = prediction[:, :min_size]
            target = target[:, :min_size]
        return prediction, target

    def _compute_mode_metrics(
        self, batch: dict[str, torch.Tensor], model_outputs: dict[str, torch.Tensor], mode: str
    ) -> dict[str, torch.Tensor]:
        """
        Compute metrics for a specific evaluation mode.

        Args:
            batch: Input batch containing targets
            model_outputs: Model predictions
            mode: Evaluation mode (field name)

        Returns:
            Dictionary of computed metrics for this mode
        """
        target = batch.get(f"{mode}{METRIC_SUFFIX_TARGET}")
        prediction = model_outputs.get(mode)

        if prediction is None or target is None:
            return {}

        # Denormalize
        denorm_pred, denorm_target = self._denormalize(prediction, target, mode)

        # Compute metrics
        return self._compute_metrics(denorm_pred, denorm_target, mode)

    def process_data(self, batch: dict[str, torch.Tensor], **_) -> dict[str, torch.Tensor]:
        """
        Execute forward pass and compute metrics.

        Args:
            batch: Input batch dictionary
            **_: Additional unused arguments

        Returns:
            Dictionary mapping metric names to computed values
        """
        model_outputs = self._run_model_query_inference(batch)

        metrics = {}
        for mode in self.evaluation_modes:
            metrics.update(self._compute_mode_metrics(batch, model_outputs, mode))
        return metrics

    @property
    def _metric_key_prefix(self) -> str:
        return (
            f"loss/SA{self.num_surface_anchors}_VA{self.num_volume_anchors}"
            f"_SQ{self.num_surface_query_points}_VQ{self.num_volume_query_points}"
            f"/{self.dataset_key}"
        )

    def process_results(self, results: dict[str, torch.Tensor], **_) -> None:
        """
        Log computed metrics to writer.

        Args:
            results: Dictionary of computed metrics
            **_: Additional unused arguments
        """
        if not results:
            self.logger.warning(f"No metrics computed for dataset '{self.dataset_key}'")
            return

        for name, metric in results.items():
            metric_key = f"{self._metric_key_prefix}/{name}"
            self.writer.add_scalar(
                key=metric_key,
                value=metric.mean(),
                logger=self.logger,
                format_str=".6f",
            )

        self.logger.debug(f"Logged {len(results)} metrics for dataset '{self.dataset_key}'")
