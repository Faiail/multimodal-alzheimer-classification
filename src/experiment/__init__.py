from .run import Run
from .visual_run import VisualRun
from .population_run import PopulationRun
from .brain_gnn_run import BrainGNNRun
from .hi_gnn_run import HiGNNRun
from .mm_gnn_run import MMGNNRun
from .lasso_net_run import LassoNetRun
from .song_run import SongRun
from .kgt_encoder_run import KGTEncoderRun
from .kgt_cae_run import CAERun
from .kgt_run import KGTRun


def exe_experiment(parameters: dict, cls: str):
    run_cls = globals()[cls]
    return run_cls(parameters).launch()


def exe_test(parameters: dict, cls: str):
    run_cls = globals()[cls]
    return run_cls(parameters).test()


__all__ = [
    "Run",
    "exe_experiment",
]
