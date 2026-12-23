import os
from pathlib import Path
from monai.transforms import Resize
import nibabel as nib
import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn.functional as F
from src.data.utils import BatchKeys
from src.utils import ParameterKeys
from .run import Run


class CAERun(Run):
    def _init_general(self):
        super()._init_general()
        general_parameters = self.parameters.get(ParameterKeys.GENERAL, {})
        feature_root = general_parameters.get(ParameterKeys.DATA_ROOT, "./")
        self.feature_dir = (
            f"{feature_root}/{self.fold_id}"
            if self.fold_id is not None
            else feature_root
        )
        os.makedirs(self.feature_dir, exist_ok=True)
        self.atlas_path = general_parameters.get(ParameterKeys.ATLAS)
        self.num_rois = int(general_parameters.get("num_rois", 90))
        self.use_amp = bool(general_parameters.get("use_amp", True)) and str(
            self.device
        ).startswith("cuda")

    def _init_metrics(self):
        self.metrics = None

    def _build_roi_pool_matrix(
        self,
        vol_size: tuple[int, int, int],
        latent_size: tuple[int, int, int],
    ) -> torch.Tensor:
        """
        Builds a (num_rois, d*h*w) fractional pooling matrix mapping a latent map
        z of shape (B, C, d, h, w) to regional features (B, num_rois, C) without
        dropping small ROIs (e.g. Olfactory, Pallidum, Heschl).
        """
        stride = tuple(v // l for v, l in zip(vol_size, latent_size))
        aal = np.asarray(nib.load(self.atlas_path).dataobj).astype(np.int64)
        aal_resized = Resize(spatial_size=vol_size, mode="nearest")(aal[None])[0].long()

        rows = []
        for r in range(1, self.num_rois + 1):
            mask = (aal_resized == r).float()[None, None]  # (1, 1, D, H, W)
            w = F.avg_pool3d(mask, kernel_size=stride, stride=stride)[0, 0]  # (d, h, w)
            total = w.sum()
            if total <= 0:
                raise RuntimeError(
                    f"ROI {r} has 0 voxels in atlas '{self.atlas_path}' at size {vol_size}."
                )
            rows.append((w / total).reshape(-1))
        return torch.stack(rows, dim=0)  # (num_rois, d*h*w)

    def train_epoch(self, epoch: int) -> None:
        bar = self.get_bar(
            loader=self.train_loader,
            desc=f"{ParameterKeys.TRAIN} at epoch {epoch}/{self.num_epochs}",
        )
        cumulated_loss = 0.0
        self.model.train()
        for batch in bar:
            self.optimizer.zero_grad(set_to_none=True)
            mris = batch.pop(BatchKeys.MRI).to(self.device, non_blocking=True)
            with torch.amp.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=self.use_amp
            ):
                x_hat = self.model(mris)
                loss = self.criterion(x_hat, mris)
            loss.backward()
            self.optimizer.step()
            batch_loss = loss.detach().cpu().item()
            cumulated_loss += batch_loss
            self.update_bar(bar=bar, loss=batch_loss)
            self.schedule(phase=ParameterKeys.TRAIN)
        cumulated_loss /= max(len(self.train_loader), 1)
        self.print_stats(
            epoch=epoch, phase=ParameterKeys.TRAIN, cumulated_loss=cumulated_loss
        )

    @torch.no_grad()
    def validate_epoch(self, epoch: int) -> None:
        bar = self.get_bar(
            loader=self.val_loader,
            desc=f"{ParameterKeys.VAL} at epoch {epoch}/{self.num_epochs}",
        )
        cumulated_loss = 0.0
        self.model.eval()
        for batch in bar:
            mris = batch.pop(BatchKeys.MRI).to(self.device, non_blocking=True)
            with torch.amp.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=self.use_amp
            ):
                x_hat = self.model(mris)
                loss = self.criterion(x_hat, mris)
            batch_loss = loss.detach().cpu().item()
            cumulated_loss += batch_loss
            self.update_bar(bar=bar, loss=batch_loss)
        cumulated_loss /= max(len(self.val_loader), 1)
        self.schedule(phase=ParameterKeys.VAL, loss=cumulated_loss)
        self.trigger = self.early_stop_callback(monitored_value=cumulated_loss)
        self.print_stats(
            epoch=epoch,
            phase=ParameterKeys.VAL,
            cumulated_loss=cumulated_loss,
        )

    @torch.no_grad()
    def test(self):
        if not self.test_loader:
            return {}
        ckpt_path = f"{self.out_dir}/{self.early_stop.path}"
        self.model.load_state_dict(
            torch.load(ckpt_path, map_location=self.device, weights_only=True)
        )
        self.model = self.model.to(self.device).eval()

        bar = self.get_bar(
            loader=self.test_loader,
            desc=f"{ParameterKeys.TEST} (extracting ROI features)",
        )
        roi_pool: torch.Tensor | None = None
        cumulated_loss = 0.0
        n_saved = 0

        for batch in bar:
            mris = batch.pop(BatchKeys.MRI).to(self.device, non_blocking=True)
            fnames = batch.pop(BatchKeys.SAFETENSOR_PTH)

            with torch.amp.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=self.use_amp
            ):
                z = self.model.encode(mris)  # (B, 128, 16, 16, 16)
                x_hat = self.model.decode(z)
                loss = self.criterion(x_hat, mris)

            if roi_pool is None:
                roi_pool = self._build_roi_pool_matrix(
                    vol_size=tuple(mris.shape[2:]),
                    latent_size=tuple(z.shape[2:]),
                ).to(self.device)

            # Weighted average per ROI: (90, 4096) @ (B, 4096, 128) -> (B, 90, 128)
            z_flat = z.float().flatten(2)  # (B, 128, 4096)
            roi_feats = torch.matmul(roi_pool, z_flat.transpose(1, 2))  # (B, 90, 128)

            for feat, fname in zip(roi_feats.cpu(), fnames):
                out_path = Path(self.feature_dir) / fname
                tmp_path = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
                try:
                    save_file({BatchKeys.ROI: feat.contiguous()}, str(tmp_path))
                    os.replace(tmp_path, out_path)
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
                n_saved += 1

            batch_loss = loss.detach().cpu().item()
            cumulated_loss += batch_loss
            self.update_bar(bar=bar, loss=batch_loss)

        cumulated_loss /= max(len(self.test_loader), 1)
        print(
            f"[CAERun] Saved {n_saved} ROI feature tensors ({self.num_rois}, {self.model.latent_channels}) "
            f"to {self.feature_dir} | mean reconstruction MSE: {cumulated_loss:.4f}"
        )
        self.save_metrics(metrics={}, loss=cumulated_loss)
        return {"loss": cumulated_loss, "n_saved": n_saved}
