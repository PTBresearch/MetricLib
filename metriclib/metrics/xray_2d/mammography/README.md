# Mammography metrics

Data quality metrics for 2D mammography datasets. One file per METRIC cluster.
Details of each metric are in its docstring.

## Usage

Import the modules once, so that their metrics are registered:

```python
import metriclib.metrics.xray_2d.mammography.measurement_process  # noqa: F401
from metriclib.report import Report

report = Report([dataset])
report.add_metric("NoTissueClipping")
metrics, _, scores = report.generate()
```

`dataset[i]` must return `(x, y, metadata)`:

- `x`: one single-channel 2D image of **stored** pixel values (before any display LUT).
- `metadata`: a dict; `None` for missing values. Image metrics use the DICOM attributes `PhotometricInterpretation` and `PixelPaddingValue` if present, and an optional `breast_mask` (boolean array) that replaces the built-in mask.

All metrics are "higher is better" (`threshold_type="min"`). The default threshold is 1.0, so the score equals the fraction of images or exams that pass. The threshold can be changed with `metric_config={"threshold": ...}`.

## Metrics

| Metric | Cluster | Data | Measures |
|---|---|---|---|
| `NoTissueClipping` | Measurement Process | image | images without clipped breast tissue |
| `EffectiveBitDepth` | Measurement Process | image | images using at least 10 bits |
| `BreastEntropy` | Measurement Process | image | entropy inside the breast (descriptive, no threshold) |
| `FourViewCompleteness` | Measurement Process | metadata | exams with L-CC, L-MLO, R-CC, R-MLO |

Image metrics that need the breast mask give NaN for an image without a mask and report how many such images there were. The mask is a heuristic for "For Presentation" images; it is not meant for raw images or film scans.

## Tests

```bash
python -m pytest tests/test_mammography_metrics.py
```
