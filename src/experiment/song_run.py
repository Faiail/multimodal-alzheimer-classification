import os
import torch
from .population_run import PopulationRun as Run
from src.utils import ParameterKeys


class SongRun(Run):
    def _init_loaders(self):
        dataset_parameters = self.parameters.get(ParameterKeys.DATA, {})
        graph_path = dataset_parameters.get(ParameterKeys.GRAPH)
        if os.path.isdir(graph_path):
            graph_path = os.path.join(graph_path, str(self.fold_id), "graph.pt")
        self.dataset = torch.load(graph_path, weights_only=False).to(self.device)
