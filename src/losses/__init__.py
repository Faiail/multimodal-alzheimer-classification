from torch.nn import CrossEntropyLoss, MSELoss
from .focal_loss import FocalLoss
from .brain_gnn_loss import BrainGNNLoss
from .kgt_contrastive_loss import KGTContrastiveLoss


__all__ = ["CrossEntropyLoss", "MSELoss", "FocalLoss", "BrainGNNLoss", "KGTContrastiveLoss"]
