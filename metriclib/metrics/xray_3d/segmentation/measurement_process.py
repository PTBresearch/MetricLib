import numpy as np
import SimpleITK as sitk
import ast 
import torch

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
        if not torch.is_tensor(datapoint[1]):
            raise ValueError("Data must be structured in a torch.tensor.")
        if len(datapoint[1]) != 2 :
            raise ValueError("Tensor must contains : segmentation 1 (array), segmentation 2 (array)")
        if "seg1_origin" not in metric_config or "seg1_spacing" not in metric_config or "seg1_direction" not in metric_config  or \
            "seg2_origin" not in metric_config or "seg2_spacing" not in metric_config or "seg2_direction" not in metric_config :
            raise ValueError("metric_config must include the following keys : ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'].")
        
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
        if not torch.is_tensor(datapoint[1]):
            raise ValueError("Data must be structured in a torch.tensor.")
        if len(datapoint[1]) != 2 :
            raise ValueError("Tensor must contains : segmentation 1 (array), segmentation 2 (array)")
        if "seg1_origin" not in metric_config or "seg1_spacing" not in metric_config or "seg1_direction" not in metric_config  or \
            "seg2_origin" not in metric_config or "seg2_spacing" not in metric_config or "seg2_direction" not in metric_config :
            raise ValueError("metric_config must include the following keys : ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'].")
        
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
        res = MetricResult(
            cluster="Measurement Process",
            threshold=0.85,
            description="Intersection over Union Score between two segmentations",
            value=data,
        )
        return res

class _HausdorffDistance_tools():
    """
    Toolkit for HausdorffDistance classes
    """

    def _get_distances(self, seg1, seg2):

        # Distance maps (IMPORTANT: useImageSpacing=True → mm)
        seg1_dist = sitk.SignedMaurerDistanceMap(
            seg1, squaredDistance=False, useImageSpacing=True, insideIsPositive=False
        )
        seg2_dist = sitk.SignedMaurerDistanceMap(
            seg2, squaredDistance=False, useImageSpacing=True, insideIsPositive=False
        )

        # Surfaces (beaucoup plus robuste que ton extraction maison)
        seg1_surface = sitk.LabelContour(seg1)
        seg2_surface = sitk.LabelContour(seg2)

        # Conversion numpy
        seg1_surface_np = sitk.GetArrayViewFromImage(seg1_surface)
        seg2_surface_np = sitk.GetArrayViewFromImage(seg2_surface)

        seg1_dist_np = sitk.GetArrayViewFromImage(seg1_dist)
        seg2_dist_np = sitk.GetArrayViewFromImage(seg2_dist)

        # Distances surface → autre masque
        dists_seg1_to_seg2 = np.abs(seg2_dist_np[seg1_surface_np > 0])
        dists_seg2_to_seg1 = np.abs(seg1_dist_np[seg2_surface_np > 0])

        return dists_seg2_to_seg1, dists_seg1_to_seg2

class HausdorffDistance(_HausdorffDistance_tools,StreamMetric):
    """
    Computes Hausdorff Distance (in mm) between two segmentations.
    Needs to have two segmentation files in NIFTI format.
    In the dataset : segmentations are loaded with sitk.GetArrayFromImage(sitk.ReadImage(segmentation_path)).
    """

    def _get_distances(self, seg1, seg2):
        """
        Gives distances between two segmentations, in mm

        Args:
            seg1 (sitk Image): first segmentation
            seg2 (sitk Image): second segmentation

        Returns:
            np.Array,np.Array : gives distances from seg1->seg2 and from seg2->seg1
        """
        

        return super()._get_distances(seg1, seg2)

    def _getHD(self, seg1, seg2):
        """ 
        Compute Hausdorff Distance (in mm) between two segmentations.

        Args:
            seg1 (sitk Image): first segmentation
            seg2 (sitk Image): second segmentation

        Returns:
            float: Hausdorff Distance
        """
        dists_seg2_to_seg1, dists_seg1_to_seg2 = self._get_distances(seg1, seg2)
        if len(dists_seg2_to_seg1) == 0 or len(dists_seg2_to_seg1) == 0 :
            raise ValueError("Error during computing : as least one segmentation is empty.")
        else:
            hd_max = max(dists_seg2_to_seg1.max(), dists_seg1_to_seg2.max())

        return hd_max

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
        if not torch.is_tensor(datapoint[1]):
            raise ValueError("Data must be structured in a torch.tensor.")
        if len(datapoint[1]) != 2 :
            raise ValueError("Tensor must contains : segmentation 1 (array), segmentation 2 (array)")
        if "seg1_origin" not in metric_config or "seg1_spacing" not in metric_config or "seg1_direction" not in metric_config  or \
            "seg2_origin" not in metric_config or "seg2_spacing" not in metric_config or "seg2_direction" not in metric_config :
            raise ValueError("metric_config must include the following keys : ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'].")
        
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
        
        
        hd = self._getHD(seg1_img, seg2_img)
        return hd

    def compute(self, data, reference, metric_config, metadata=None):
        res = MetricResult(
            cluster="Measurement Process",
            threshold=5.0,
            threshold_type="max",
            description="maximum Hausdorff Distance between two segmentations",
            value=data,
        )
        return res

class HausdorffDistance95(_HausdorffDistance_tools, StreamMetric):
    """
    Computes Hausdorff Distance 95 (in mm) between two segmentations.
    Needs to have two segmentation files in NIFTI format.
    In the dataset : segmentations are loaded with sitk.GetArrayFromImage(sitk.ReadImage(segmentation_path)).
    """

    def _get_distances(self, seg1, seg2):
        """
        Gives distances between two segmentations, in mm

        Args:
            seg1 (sitk Image): first segmentation
            seg2 (sitk Image): second segmentation

        Returns:
            np.Array,np.Array : gives distances from seg1->seg2 and from seg2->seg1
        """
        

        return super()._get_distances(seg1, seg2)

    def _getHD95(self, seg1, seg2):
        """
        Compute Hausdorff Distance 95 (in mm) between two segmentations.
        HD95 removes 5% of extreme values compared to full Hausdorff Distance.

        Args:
            seg1 (sitk Image): first segmentation
            seg2 (sitk Image): second segmentation

        Returns:
            float: Hausdorff Distance 95
        """

        dists_seg2_to_seg1, dists_seg1_to_seg2 = self._get_distances(seg1, seg2)
        if len(dists_seg2_to_seg1) == 0 or len(dists_seg2_to_seg1) == 0 :
            # Hausdorff symmetric
            raise ValueError("Error during computing : as least one segmentation is empty.")
        else:
            hd95 = max(np.percentile(dists_seg2_to_seg1, 95), np.percentile(dists_seg1_to_seg2, 95))
        
        return hd95
            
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
        if not torch.is_tensor(datapoint[1]):
            raise ValueError("Data must be structured in a torch.tensor.")
        if len(datapoint[1]) != 2 :
            raise ValueError("Tensor must contains : segmentation 1 (array), segmentation 2 (array)")
        if "seg1_origin" not in metric_config or "seg1_spacing" not in metric_config or "seg1_direction" not in metric_config  or \
            "seg2_origin" not in metric_config or "seg2_spacing" not in metric_config or "seg2_direction" not in metric_config :
            raise ValueError("metric_config must include the following keys : ['seg1_origin','seg1_spacing','seg1_direction','seg2_origin','seg2_spacing','seg2_direction'].")
        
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
        
        
        hd95 = self._getHD95(seg1_img, seg2_img)
        return hd95

    def compute(self, data, reference, metric_config, metadata=None):
        res = MetricResult(
            cluster="Measurement Process",
            threshold=1.0,
            threshold_type="max",
            description="Hausdorff Distance 95% between two segmentations",
            value=data,
        )
        return res

class DICEMean(DICESimilarityCoefficient, StreamMetric):
    """A custom metric that calculates the mean of a numeric field."""

    def __init__(self):
        self.dimension = "dice_coefficient"
        
    def aggregate(self, datapoint, reference=None, metric_config=None): 
        DICESimilarityCoefficient.aggregate(datapoint, reference, metric_config)

    def compute(self, data, **kwargs):
        return MetricResult(
            value=np.mean(data),
            cluster="Measurement Process",
            description="DICE mean",
        )

class DICEMedian(DICESimilarityCoefficient, StreamMetric):
    """A custom metric that calculates the mean of a numeric field."""

    def __init__(self):
        self.dimension = "dice_coefficient"
        
    def aggregate(self, datapoint, reference=None, metric_config=None): 
        DICESimilarityCoefficient.aggregate(datapoint, reference, metric_config)

    def compute(self, data, **kwargs):
        return MetricResult(
            value=np.median(data),
            cluster="Measurement Process",
            description="DICE median",
        )

class IntersectionOverUnionMean(IntersectionOverUnion, StreamMetric):
    """A custom metric that calculates the mean of a numeric field."""

    def __init__(self):
        self.dimension = "intersection_over_union"
        
    def aggregate(self, datapoint, reference=None, metric_config=None): 
        IntersectionOverUnion.aggregate(datapoint, reference, metric_config)

    def compute(self, data, **kwargs):
        return MetricResult(
            value=np.mean(data),
            cluster="Measurement Process",
            description="Intersection over Union mean",
        )

class IntersectionOverUnionMedian(IntersectionOverUnion, StreamMetric):
    """A custom metric that calculates the mean of a numeric field."""

    def __init__(self):
        self.dimension = "intersection_over_union"
        
    def aggregate(self, datapoint, reference=None, metric_config=None): 
        IntersectionOverUnion.aggregate(datapoint, reference, metric_config)

    def compute(self, data, **kwargs):
        return MetricResult(
            value=np.median(data),
            cluster="Measurement Process",
            description="Intersection over Union median",
        )

class HausdorffDistanceMean(HausdorffDistance, StreamMetric):
    """A custom metric that calculates the mean of a numeric field."""

    def __init__(self):
        self.dimension = "hausdorff_distance"
        
    def aggregate(self, datapoint, reference=None, metric_config=None): 
        HausdorffDistance.aggregate(datapoint, reference, metric_config)

    def compute(self, data, **kwargs):
        return MetricResult(
            value=np.mean(data),
            cluster="Measurement Process",
            description="HD mean",
        )

class HausdorffDistanceMedian(HausdorffDistance, StreamMetric):
    """A custom metric that calculates the mean of a numeric field."""

    def __init__(self):
        self.dimension = "hausdorff_distance"
        
    def aggregate(self, datapoint, reference=None, metric_config=None): 
        HausdorffDistance.aggregate(datapoint, reference, metric_config)

    def compute(self, data, **kwargs):
        return MetricResult(
            value=np.median(data),
            cluster="Measurement Process",
            description="HD median",
        )

class HausdorffDistance95Mean(HausdorffDistance95, StreamMetric):
    """A custom metric that calculates the mean of a numeric field."""

    def __init__(self):
        self.dimension = "hausdorff_distance95"
        
    def aggregate(self, datapoint, reference=None, metric_config=None): 
        HausdorffDistance95.aggregate(datapoint, reference, metric_config)

    def compute(self, data, **kwargs):
        return MetricResult(
            value=np.mean(data),
            cluster="Measurement Process",
            description="HD95 mean",
        )

class HausdorffDistance95Median(HausdorffDistance95, StreamMetric):
    """A custom metric that calculates the mean of a numeric field."""

    def __init__(self):
        self.dimension = "hausdorff_distance95"
        
    def aggregate(self, datapoint, reference=None, metric_config=None): 
        HausdorffDistance95.aggregate(datapoint, reference, metric_config)

    def compute(self, data, **kwargs):
        return MetricResult(
            value=np.median(data),
            cluster="Measurement Process",
            description="HD95 median",
        )

