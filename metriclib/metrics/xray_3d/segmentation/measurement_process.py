import numpy as np

from ....metric import MetricResult, StreamMetric


class Tomographic3DDummyMetric(StreamMetric):
    """Minimal example stream metric: mean voxel intensity per volume, averaged over the dataset."""

    def aggregate(self, data_point, reference=None, metric_config=None):
        # Return value is appended to self.result by StreamMetric
        return float(np.asarray(data_point[0], dtype=float).mean())

    def compute(self, data, metadata=None, reference=None, metric_config=None):
        return MetricResult(
            description="Tomographic 3D dummy metric (mean voxel intensity)",
            value=float(np.mean(data)),
            cluster="Measurement Process",
            threshold=None,
        )
