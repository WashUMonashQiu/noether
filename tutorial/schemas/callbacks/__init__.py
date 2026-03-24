#  Copyright © 2025 Emmi AI GmbH. All rights reserved.

from typing import Union

from .callback_config import QueryBasedInferenceMetricsCallbackConfig, SurfaceVolumeEvaluationMetricsCallbackConfig

TutorialCallbacksConfig = Union[SurfaceVolumeEvaluationMetricsCallbackConfig, QueryBasedInferenceMetricsCallbackConfig]
