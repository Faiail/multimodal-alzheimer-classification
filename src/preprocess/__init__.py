from .split_processor import SplitProcessor
from .coregistration_processor import CoregistrationProcessor
from .mri_atlas_registration_processor import MRIAtlasRegistrationProcessor
from .pet_atlas_registration_processor import PETAtlasRegistrationProcessor
from .multimodal_tensor_processor import MultimodalTensorProcessor
from .atlas_resample_processor import AtlasResampleProcessor
from .roi_feature_processor import ROIFeatureProcessor
from .population_topology_processor import PopulationTopologyProcessor
from .population_feature_processor import PopulationFeatureProcessor
from .brain_gnn_processor import BrainGNNProcessor
from .mm_gnn_processor import MMGraphProcessor
from .multi_atlas_processor import MultiAtlasProcessor
from .multi_atlas_tensor_processor import MultiAtlasTensorProcessor
from .song_graph_processor import SongGraphProcessor
from .brain_kg_processor import BrainKGProcessor


def exe_preprocess_command(
    parameters: dict,
    cls: str,
):
    run_cls = globals()[cls]
    return run_cls(parameters).launch()


__all__ = [
    "SplitProcessor",
    "CoregistrationProcessor",
    "MRIAtlasRegistrationProcessor",
    "PETAtlasRegistrationProcessor",
    "MultimodalTensorProcessor",
    "AtlasResampleProcessor",
    "ROIFeatureProcessor",
    "PopulationTopologyProcessor",
    "PopulationFeatureProcessor",
    "BrainGNNProcessor",
    "MMGraphProcessor",
    "MultiAtlasProcessor",
    "MultiAtlasTensorProcessor",
    "SongGraphProcessor",
    "BrainKGProcessor",
    "exe_preprocess_command",
]

