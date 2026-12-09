import numpy as np

from ....metric import MetricResult, StreamMetric


class MammographyDummyMetric(StreamMetric):
    def aggregate(self, data_point, reference=None, metric_config=None):
        return float(np.asarray(data_point[0], dtype=float).mean())

    def compute(self, data, metadata=None, reference=None, metric_config=None):
        return MetricResult(
            description="Mammography dummy metric (mean image intensity)",
            value=float(np.mean(data)),
            cluster="Measurement Process",
            threshold=None,
        )
