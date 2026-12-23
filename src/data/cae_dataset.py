import os
import pandas as pd
from safetensors import safe_open
from torch.utils.data import Dataset
from .utils import BatchKeys


class CAEDataset(Dataset):
    def __init__(
        self,
        root: str,
        dataset: str,
        split: str | None = None,
        fold_id: int | None = None,
        return_fname: bool = False,
    ) -> None:
        super().__init__()
        self.root = root
        self.return_fname = bool(return_fname)

        if os.path.isdir(dataset):
            if split is None:
                csv_path = os.path.join(dataset, "dataset.csv")
            elif fold_id is not None and split != "test":
                csv_path = os.path.join(dataset, "folds", str(fold_id), f"{split}.csv")
            else:
                csv_path = os.path.join(dataset, f"{split}.csv")
        else:
            csv_path = dataset

        self.dataset = pd.read_csv(csv_path)
        self.files = self.dataset[BatchKeys.SAFETENSOR_PTH].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        fname = self.files[idx]
        with safe_open(f"{self.root}/{fname}", framework="pt", device="cpu") as f:
            mri = f.get_tensor(BatchKeys.MRI)
        item = {BatchKeys.MRI: mri}
        if self.return_fname:
            item[BatchKeys.SAFETENSOR_PTH] = fname
        return item
