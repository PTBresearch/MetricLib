import numpy as np
import SimpleITK as sitk
import ast 
import torch
from monai.metrics import compute_hausdorff_distance

from ....metric import MetricResult, StreamMetric


class DICESimilarityCoefficient(StreamMetric):
    """
    Computes de DSC between two segmentations.
    Needs to have two segmentation files in NIFTI format.
    In the dataset : segmentations are loaded with sitk.GetArrayFromImage(sitk.ReadImage(segmentation_path)).
    """

    def aggregate(self, datapoint, reference=None, metric_config=None):
        """
        Requirement : 
        - segmentations images in a tensor (datapoint[1])
        - metric_config to have ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'] keys.
        This keys are used to map the required information about segmentations to the right columns in the metadata file. 
        Therefore, we need specific information about images in the metadata file. It is accessible with simpleITK : 
            img_seg1 = sitk.ReadImage(seg1_path)
            seg1_origin = img_seg1.GetOrigin()
            seg1_spacing = img_seg1.GetSpacing()
            seg1_direction = img_seg1.GetDirection()
        
        Raises :
            ValueError : if "datapoint[1]" is not a torch.tensor
            ValueError : if len(datapoint[1]) != 2 : datapoint[1] must contains seg1 and seg2
            ValueError : if ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'] not in metric_config.keys() : metric_config must contains those keys
        Args:
            datapoint : 
                datapoint[1] : torch.tensor([seg1,seg2]) ; 
            reference : None.
            metric_config (example): {'seg1_origin' : 'col1', 'seg1_spacing':'col2', 'seg1_direction':'col3','seg2_origin' : 'col4', 'seg2_spacing':'col5', 'seg2_direction':'col6'}.
        """
        valid_methods = ["mean", "median"]
        if not torch.is_tensor(datapoint[1]):
            raise ValueError("Data must be structured in a torch.tensor.")
        if len(datapoint[1]) != 2 :
            raise ValueError("Tensor must contains : segmentation 1 (array), segmentation 2 (array)")
        if "seg1_origin" not in metric_config or "seg1_spacing" not in metric_config or "seg1_direction" not in metric_config  or \
            "seg2_origin" not in metric_config or "seg2_spacing" not in metric_config or "seg2_direction" not in metric_config :
            raise ValueError("metric_config must include the following keys : ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'].")
        if "aggregate_method" in metric_config and metric_config["aggregate_method"] not in valid_methods:
            raise ValueError("aggregate_method in metric_config must match the following values : [\"mean\", \"median\"].")

        overlap = sitk.LabelOverlapMeasuresImageFilter()
        
        seg1_img = sitk.GetImageFromArray(datapoint[1][0])
        
        # rebuild segmentation specifications
        seg1_img.SetOrigin(ast.literal_eval(datapoint[2][str(metric_config["seg1_origin"])])) # origin
        seg1_img.SetSpacing(ast.literal_eval(datapoint[2][str(metric_config["seg1_spacing"])])) # spacing
        seg1_img.SetDirection(ast.literal_eval(datapoint[2][str(metric_config["seg1_direction"])])) # direction

        seg2_img = sitk.GetImageFromArray(datapoint[1][1])
        # rebuild segmentation specifications
        seg2_img.SetOrigin(ast.literal_eval(datapoint[2][str(metric_config["seg2_origin"])])) # origin
        seg2_img.SetSpacing(ast.literal_eval(datapoint[2][str(metric_config["seg2_spacing"])])) # spacing
        seg2_img.SetDirection(ast.literal_eval(datapoint[2][str(metric_config["seg2_direction"])])) # direction

        overlap.Execute(seg1_img, seg2_img)
        dice = overlap.GetDiceCoefficient()
        return dice

    def compute(self, data, reference, metric_config, metadata=None):
        aggregation_functions = {
            "mean": np.mean,
            "median": np.median
        }
        if metric_config is not None and "method_aggregate" in metric_config and metric_config["method_aggregate"] in aggregation_functions.keys():
            data = float(
                aggregation_functions[metric_config["method_aggregate"]](data)
            )
            
        res = MetricResult(
            cluster="Measurement Process",
            threshold=0.9,
            description="DICE",
            value=data,
        )
        return res

class IntersectionOverUnion(StreamMetric):
    """
    Computes de Intersection over Union score between two segmentations.
    Needs to have two segmentation files in NIFTI format.
    In the dataset : segmentations are loaded with sitk.GetArrayFromImage(sitk.ReadImage(segmentation_path)).
    """

    def aggregate(self, datapoint, reference=None, metric_config=None):
        """
        Requirement : 
        - segmentations images in a tensor (datapoint[1])
        - metric_config to have ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'] keys.
        This keys are used to map the required information about segmentations to the right columns in the metadata file. 
        Therefore, we need specific information about images in the metadata file. It is accessible with simpleITK : 
            img_seg1 = sitk.ReadImage(seg1_path)
            seg1_origin = img_seg1.GetOrigin()
            seg1_spacing = img_seg1.GetSpacing()
            seg1_direction = img_seg1.GetDirection()
        
        Raises :
            ValueError : if "datapoint[1]" is not a torch.tensor
            ValueError : if len(datapoint[1]) != 2 : datapoint[1] must contains seg1 and seg2
            ValueError : if ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'] not in metric_config.keys() : metric_config must contains those keys
        Args:
            datapoint : 
                datapoint[1] : torch.tensor([seg1,seg2]) ; 
            reference : None.
            metric_config (example): {'seg1_origin' : 'col1', 'seg1_spacing':'col2', 'seg1_direction':'col3','seg2_origin' : 'col4', 'seg2_spacing':'col5', 'seg2_direction':'col6'}.
        """
        valid_methods = ["mean", "median"]
        if not torch.is_tensor(datapoint[1]):
            raise ValueError("Data must be structured in a torch.tensor.")
        if len(datapoint[1]) != 2 :
            raise ValueError("Tensor must contains : segmentation 1 (array), segmentation 2 (array)")
        if "seg1_origin" not in metric_config or "seg1_spacing" not in metric_config or "seg1_direction" not in metric_config  or \
            "seg2_origin" not in metric_config or "seg2_spacing" not in metric_config or "seg2_direction" not in metric_config :
            raise ValueError("metric_config must include the following keys : ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'].")
        if "aggregate_method" in metric_config and metric_config["aggregate_method"] not in valid_methods:
            raise ValueError("aggregate_method in metric_config must match the following values : [\"mean\", \"median\"].")

        overlap = sitk.LabelOverlapMeasuresImageFilter()
        
        seg1_img = sitk.GetImageFromArray(datapoint[1][0])
        # rebuild segmentation specifications
        seg1_img.SetOrigin(ast.literal_eval(datapoint[2][str(metric_config["seg1_origin"])])) # origin
        seg1_img.SetSpacing(ast.literal_eval(datapoint[2][str(metric_config["seg1_spacing"])])) # spacing
        seg1_img.SetDirection(ast.literal_eval(datapoint[2][str(metric_config["seg1_direction"])])) # direction

        seg2_img = sitk.GetImageFromArray(datapoint[1][1])
        # rebuild segmentation specifications
        seg2_img.SetOrigin(ast.literal_eval(datapoint[2][str(metric_config["seg2_origin"])])) # origin
        seg2_img.SetSpacing(ast.literal_eval(datapoint[2][str(metric_config["seg2_spacing"])])) # spacing
        seg2_img.SetDirection(ast.literal_eval(datapoint[2][str(metric_config["seg2_direction"])])) # direction

        overlap.Execute(seg1_img, seg2_img)
        iou = overlap.GetJaccardCoefficient()
        return iou

    def compute(self, data, reference, metric_config, metadata=None):
        aggregation_functions = {
            "mean": np.mean,
            "median": np.median
        }
        
        if metric_config is not None and "method_aggregate" in metric_config and metric_config["method_aggregate"] in aggregation_functions.keys():
            data = float(
                aggregation_functions[metric_config["method_aggregate"]](data)
            )
            
        res = MetricResult(
            cluster="Measurement Process",
            threshold=0.85,
            description="Intersection over Union Score between two segmentations",
            value=data,
        )
        return res

class HausdorffDistance(StreamMetric):
    """
    Computes Hausdorff Distance (in mm) between two segmentations.
    Needs to have two segmentation files in NIFTI format.
    In the dataset : segmentations are loaded with sitk.GetArrayFromImage(sitk.ReadImage(segmentation_path)).
    """

    def aggregate(self, datapoint, reference=None, metric_config=None):
        """
        Requirement : 
        - segmentations images in a tensor (datapoint[1])
        - metric_config to have ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'] keys.
        This keys are used to map the required information about segmentations to the right columns in the metadata file. 
        Therefore, we need specific information about images in the metadata file. It is accessible with simpleITK : 
            img_seg1 = sitk.ReadImage(seg1_path)
            seg1_origin = img_seg1.GetOrigin()
            seg1_spacing = img_seg1.GetSpacing()
            seg1_direction = img_seg1.GetDirection()
        
        Raises :
            ValueError : if "datapoint[1]" is not a torch.tensor
            ValueError : if len(datapoint[1]) != 2 : datapoint[1] must contains seg1 and seg2
            ValueError : if ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'] not in metric_config.keys() : metric_config must contains those keys
        Args:
            datapoint : 
                datapoint[1] : torch.tensor([seg1,seg2]) ; 
            reference : None.
            metric_config (example): {'seg1_origin' : 'col1', 'seg1_spacing':'col2', 'seg1_direction':'col3','seg2_origin' : 'col4', 'seg2_spacing':'col5', 'seg2_direction':'col6'}.
        """
        valid_methods = ["mean", "median"]
        if not torch.is_tensor(datapoint[1]):
            raise ValueError("Data must be structured in a torch.tensor.")
        if len(datapoint[1]) != 2 :
            raise ValueError("Tensor must contains : segmentation 1 (array), segmentation 2 (array)")
        if "seg1_origin" not in metric_config or "seg1_spacing" not in metric_config or "seg1_direction" not in metric_config  or \
            "seg2_origin" not in metric_config or "seg2_spacing" not in metric_config or "seg2_direction" not in metric_config :
            raise ValueError("metric_config must include the following keys : ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'].")
        if "aggregate_method" in metric_config and metric_config["aggregate_method"] not in valid_methods:
            raise ValueError("aggregate_method in metric_config must match the following values : [\"mean\", \"median\"].")

        seg1_img = sitk.GetImageFromArray(datapoint[1][0])
        # rebuild segmentation specifications
        seg1_img.SetOrigin(ast.literal_eval(datapoint[2][str(metric_config["seg1_origin"])])) # origin
        seg1_img.SetSpacing(ast.literal_eval(datapoint[2][str(metric_config["seg1_spacing"])])) # spacing
        seg1_img.SetDirection(ast.literal_eval(datapoint[2][str(metric_config["seg1_direction"])])) # direction

        seg2_img = sitk.GetImageFromArray(datapoint[1][1])
        # rebuild segmentation specifications
        seg2_img.SetOrigin(ast.literal_eval(datapoint[2][str(metric_config["seg2_origin"])])) # origin
        seg2_img.SetSpacing(ast.literal_eval(datapoint[2][str(metric_config["seg2_spacing"])])) # spacing
        seg2_img.SetDirection(ast.literal_eval(datapoint[2][str(metric_config["seg2_direction"])])) # direction
        
        spacing = seg1_img.GetSpacing()[::-1]
        
        seg1 = datapoint[1][0][None, None]
        seg2 = datapoint[1][1][None, None]
        
        # tensor1 = torch.from_numpy(
        #     seg1.astype(np.float32)
        # )[None, None]

        # tensor2 = torch.from_numpy(
        #     seg2.astype(np.float32)
        # )[None, None]

        hd = compute_hausdorff_distance(
            seg1,
            seg2,
            include_background=True,
            distance_metric="euclidean",
            percentile=None,
            spacing=spacing
        ).item()
        
        return hd

    def compute(self, data, reference, metric_config, metadata=None):
        aggregation_functions = {
            "mean": np.mean,
            "median": np.median
        }
        if metric_config is not None and "method_aggregate" in metric_config and metric_config["method_aggregate"] in aggregation_functions.keys():
            data = float(
                aggregation_functions[metric_config["method_aggregate"]](data)
            )
            
        res = MetricResult(
            cluster="Measurement Process",
            threshold=5.0,
            threshold_type="max",
            description="maximum Hausdorff Distance between two segmentations",
            value=data,
        )
        return res

class HausdorffDistance95(StreamMetric):
    """
    Computes Hausdorff Distance 95 (in mm) between two segmentations.
    Needs to have two segmentation files in NIFTI format.
    In the dataset : segmentations are loaded with sitk.GetArrayFromImage(sitk.ReadImage(segmentation_path)).
    """

    def aggregate(self, datapoint, reference=None, metric_config=None):
        """
        Requirement : 
        - segmentations images in a tensor (datapoint[1])
        - metric_config to have ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'] keys.
        This keys are used to map the required information about segmentations to the right columns in the metadata file. 
        Therefore, we need specific information about images in the metadata file. It is accessible with simpleITK : 
            img_seg1 = sitk.ReadImage(seg1_path)
            seg1_origin = img_seg1.GetOrigin()
            seg1_spacing = img_seg1.GetSpacing()
            seg1_direction = img_seg1.GetDirection()
        
        Raises :
            ValueError : if "datapoint[1]" is not a torch.tensor
            ValueError : if len(datapoint[1]) != 2 : datapoint[1] must contains seg1 and seg2
            ValueError : if ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'] not in metric_config.keys() : metric_config must contains those keys
        Args:
            datapoint : 
                datapoint[1] : torch.tensor([seg1,seg2]) ; 
            reference : None.
            metric_config (example): {'seg1_origin' : 'col1', 'seg1_spacing':'col2', 'seg1_direction':'col3','seg2_origin' : 'col4', 'seg2_spacing':'col5', 'seg2_direction':'col6'}.
        """
        valid_methods = ["mean", "median"]
        if not torch.is_tensor(datapoint[1]):
            raise ValueError("Data must be structured in a torch.tensor.")
        if len(datapoint[1]) != 2 :
            raise ValueError("Tensor must contains : segmentation 1 (array), segmentation 2 (array)")
        if "seg1_origin" not in metric_config or "seg1_spacing" not in metric_config or "seg1_direction" not in metric_config  or \
            "seg2_origin" not in metric_config or "seg2_spacing" not in metric_config or "seg2_direction" not in metric_config :
            raise ValueError("metric_config must include the following keys : ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'].")
        if "aggregate_method" in metric_config and metric_config["aggregate_method"] not in valid_methods:
            raise ValueError("aggregate_method in metric_config must match the following values : [\"mean\", \"median\"].")

        seg1_img = sitk.GetImageFromArray(datapoint[1][0])
        # rebuild segmentation specifications
        seg1_img.SetOrigin(ast.literal_eval(datapoint[2][str(metric_config["seg1_origin"])])) # origin
        seg1_img.SetSpacing(ast.literal_eval(datapoint[2][str(metric_config["seg1_spacing"])])) # spacing
        seg1_img.SetDirection(ast.literal_eval(datapoint[2][str(metric_config["seg1_direction"])])) # direction

        seg2_img = sitk.GetImageFromArray(datapoint[1][1])
        # rebuild segmentation specifications
        seg2_img.SetOrigin(ast.literal_eval(datapoint[2][str(metric_config["seg2_origin"])])) # origin
        seg2_img.SetSpacing(ast.literal_eval(datapoint[2][str(metric_config["seg2_spacing"])])) # spacing
        seg2_img.SetDirection(ast.literal_eval(datapoint[2][str(metric_config["seg2_direction"])])) # direction
        
        spacing = seg1_img.GetSpacing()[::-1]
        
        seg1 = datapoint[1][0][None, None]
        seg2 = datapoint[1][1][None, None]
        
        # tensor1 = torch.from_numpy(
        #     seg1.astype(np.float32)
        # )[None, None]

        # tensor2 = torch.from_numpy(
        #     seg2.astype(np.float32)
        # )[None, None]

        hd95 = compute_hausdorff_distance(
            seg1,
            seg2,
            include_background=True,
            distance_metric="euclidean",
            percentile=95,
            spacing=spacing
        ).item()
        
        return hd95

    def compute(self, data, reference, metric_config, metadata=None):
        aggregation_functions = {
            "mean": np.mean,
            "median": np.median
        }
        if metric_config is not None and "method_aggregate" in metric_config and metric_config["method_aggregate"] in aggregation_functions.keys():
            data = float(
                aggregation_functions[metric_config["method_aggregate"]](data)
            )
            
        res = MetricResult(
            cluster="Measurement Process",
            threshold=1.0,
            threshold_type="max",
            description="Hausdorff Distance 95% between two segmentations",
            value=data,
        )
        return res
