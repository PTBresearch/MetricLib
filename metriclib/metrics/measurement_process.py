import numpy as np
import antropy as ant

from ..metric import MetricResult, StreamMetric, TabularMetric

class LimitofQuantification(StreamMetric):
    def aggregate(self, datapoint, reference=None, metric_config=None):
        if metric_config["cp"] is None:
            cp = 10
        else:
            cp = metric_config["cp"]

        if metric_config["LoB"] is None:
            raise ValueError("metric_config must include 'LoB' key")
        else:
            LoB = metric_config["LoB"]

        LoQ = LoB + cp * datapoint[0].mean()

        return LoQ

    def compute(self, data, reference, metric_config, metadata=None):
        return MetricResult(
            cluster=None,
            threshold=0,
            description="Proportion of values below limit of quantification",
            value=np.array(data).mean(),
        )

class FleissKappa(StreamMetric):
    def aggregate(self, data_point, reference = None, metric_config = None):
        if not isinstance(data_point[1], list):
            raise ValueError(
                f"Expect ratings from multiple raters in list, got {type(data_point[1]).__name__}"
            )

        return np.asarray(data_point[1], dtype=float)

    def compute(self, data, metadata = None, reference = None, metric_config = None):

        data = np.asarray(data, dtype=float)
        N = data.shape[0]
        n = data.sum(axis=1)[0]

        p_j = data.sum(axis=0) / (N*n)
        P_i = ((data**2).sum(axis=1) - np.ones(len(data)) * len(data)) / (n * (n - 1))
        P = P_i.mean()
        P_e = (p_j ** 2).sum()

        kappa = 1.0 if np.isclose(P_e, 1) else (P - P_e) / (1 - P_e)

        return MetricResult(
            cluster="MeasurementProcess",
            threshold=None,
            description="Fleiss' kappa (inter-rater agreement)",
            value=kappa,
        )

class LimitofDetection(StreamMetric):
    def aggregate(self, datapoint, reference=None, metric_config=None):
        if metric_config["cp"] is None:
            cp = 3
        else:
            cp = metric_config["cp"]

        if metric_config["LoB"] is None:
            raise ValueError("metric_config must include 'LoB' key")
        else:
            LoB = metric_config["LoB"]

        LoD = LoB + cp * datapoint[0].mean()

        return LoD

    def compute(self, data, reference, metric_config, metadata=None):
        return MetricResult(
            cluster=None,
            threshold=0,
            description="Proportion of values below limit of quantification",
            value=np.array(data).mean(),
        )

class SampleEntropy(StreamMetric):
    def aggregate(self, datapoint, reference=None, metric_config=None):
        metric_config = metric_config or {}
        max_points = int(metric_config.get("max_points_per_lead", 500))

        values = []
        for i in range(datapoint[0].shape[0]):
            x = np.asarray(datapoint[0][i], dtype=np.float64).ravel()
            if max_points > 1 and x.size > max_points:
                step = int(np.ceil(x.size / max_points))
                x = x[::step]
            x = np.ascontiguousarray(x)
            m = int(2)
            r = float(0.2 * np.std(x))
            values.append(
                ant.sample_entropy(x, order=m, tolerance=r, metric="chebyshev")
            )

        entropy = float(np.mean(values))

        return entropy

    def compute(self, data, reference, metric_config, metadata=None):
        return MetricResult(
            cluster="MeasurementProcess",
            threshold=0,
            description="Mean sample entropy across all leads",
            value=np.array(data).mean(),
        )

class SNR(StreamMetric):
    def aggregate(self, datapoint, reference=None, metric_config=None):
        if reference is None:
            raise ValueError("Reference signal is required for SNR calculation.")

        signal_power = np.mean(datapoint[0] ** 2)
        noise_power = np.mean((datapoint[0] - reference[0]) ** 2)
        snr = 10 * np.log10(signal_power / noise_power)
        return snr

    def compute(self, data, reference, metric_config, metadata=None):
        return MetricResult(
            cluster=None,
            threshold=0.001,
            description="Mean SNR across all leads",
            value=np.array(data).mean(),
        )

class MetadataCompleteness(TabularMetric):
    def compute(self, data, reference=None, metric_config=None):
        # count missing values in relation to all cells in the DataFrame
        total_cells = data.size
        missing_cells = data.isnull().sum().sum()
        completeness = 1 - (missing_cells / total_cells)

        return MetricResult(
            description="Metadata Completeness",
            value=completeness,
            cluster="Measurement Process",
            threshold=1.0,
        )
