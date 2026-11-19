import numpy as np

from ...metric import MetricResult, StreamMetric


class ECGDummyMetric(StreamMetric):
    """Minimal example stream metric: mean signal amplitude per record, averaged over the dataset."""

    def aggregate(self, data_point, reference=None, metric_config=None):
        # Return value is appended to self.result by StreamMetric
        return float(np.asarray(data_point[0], dtype=float).mean())

    def compute(self, data, metadata=None, reference=None, metric_config=None):
        return MetricResult(
            description="ECG dummy metric (mean signal amplitude)",
            value=float(np.mean(data)),
            cluster="Measurement Process",
            threshold=None,
        )
