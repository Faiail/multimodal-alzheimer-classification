import torch

import src.data as datasets
from src.data.utils import BatchKeys
from src.utils import ParameterKeys
from .run import Run


class KGTRun(Run):
    def _init_dataset(self, dataset_parameters: dict, is_test: bool = False):
        dataset_name = dataset_parameters.get(ParameterKeys.NAME)
        dataset_cfg = dataset_parameters.get(ParameterKeys.CFG, {})
        # Always pass fold_id so KGTDataset resolves fold-specific CAE features
        # (image_root/<fold_id>), while split="test" still loads fold_root/test.csv.
        return datasets.__dict__[dataset_name](**dataset_cfg, fold_id=self.fold_id)

    def train_epoch(self, epoch: int):
        bar = self.get_bar(
            loader=self.train_loader,
            desc=f"{ParameterKeys.TRAIN} at epoch {epoch}/{self.num_epochs}",
        )
        cumulated_loss = 0.0
        self.model.train()
        for batch in bar:
            self.optimizer.zero_grad(set_to_none=True)
            gts = batch.pop(BatchKeys.GT).to(self.device)
            graphs = batch.pop(BatchKeys.GRAPH).to(self.device)
            preds = self.model(graphs)
            loss = self.criterion(preds, gts)
            loss.backward()
            self.optimizer.step()
            self.metrics.update(self._format_preds_for_metrics(preds), gts.cpu())
            batch_loss = loss.detach().cpu().item()
            cumulated_loss += batch_loss
            self.update_bar(bar=bar, loss=batch_loss)
            self.schedule(phase=ParameterKeys.TRAIN)
        cumulated_loss /= max(len(self.train_loader), 1)
        metric_dict = self.metrics.compute()
        self.metrics.reset()
        self.print_stats(
            epoch=epoch,
            phase=ParameterKeys.TRAIN,
            cumulated_loss=cumulated_loss,
            metrics=metric_dict,
        )

    @torch.no_grad()
    def validate_epoch(self, epoch: int):
        bar = self.get_bar(
            loader=self.val_loader,
            desc=f"{ParameterKeys.VAL} at epoch {epoch}/{self.num_epochs}",
        )
        cumulated_loss = 0.0
        self.model.eval()
        for batch in bar:
            gts = batch.pop(BatchKeys.GT).to(self.device)
            graphs = batch.pop(BatchKeys.GRAPH).to(self.device)
            preds = self.model(graphs)
            loss = self.criterion(preds, gts)
            self.metrics.update(self._format_preds_for_metrics(preds), gts.cpu())
            batch_loss = loss.detach().cpu().item()
            cumulated_loss += batch_loss
            self.update_bar(bar=bar, loss=batch_loss)
        cumulated_loss /= max(len(self.val_loader), 1)
        self.schedule(phase=ParameterKeys.VAL, loss=cumulated_loss)
        metric_dict = self.metrics.compute()
        self.metrics.reset()
        self.trigger = self.early_stop_callback(monitored_value=cumulated_loss)
        self.print_stats(
            epoch=epoch,
            phase=ParameterKeys.VAL,
            cumulated_loss=cumulated_loss,
            metrics=metric_dict,
        )

    @torch.no_grad()
    def test(self):
        if not self.test_loader:
            return {}
        self.model.load_state_dict(
            torch.load(
                f"{self.out_dir}/{self.early_stop.path}",
                map_location=self.device,
                weights_only=True,
            )
        )
        self.model = self.model.to(self.device).eval()
        bar = self.get_bar(
            loader=self.test_loader,
            desc=f"{ParameterKeys.TEST}",
        )
        cumulated_loss = 0.0
        for batch in bar:
            gts = batch.pop(BatchKeys.GT).to(self.device)
            graphs = batch.pop(BatchKeys.GRAPH).to(self.device)
            preds = self.model(graphs)
            loss = self.criterion(preds, gts)
            self.metrics.update(self._format_preds_for_metrics(preds), gts.cpu())
            batch_loss = loss.detach().cpu().item()
            cumulated_loss += batch_loss
            self.update_bar(bar=bar, loss=batch_loss)
        cumulated_loss /= max(len(self.test_loader), 1)
        metric_dict = self.metrics.compute()
        self.metrics.reset()
        self.print_metrics(phase=ParameterKeys.TEST, metrics=metric_dict)
        self.save_metrics(metrics=metric_dict, loss=cumulated_loss)
        return metric_dict
