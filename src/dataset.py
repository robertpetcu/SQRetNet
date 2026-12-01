from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class RetinaDataset(Dataset):
    def __init__(self, root_dir, indices=None, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform


        self.df = pd.read_csv(self.root_dir / "labels.csv")

        if indices is not None:
            self.df = self.df.iloc[indices].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image_path = self.root_dir / row["image"]
        label = int(row["label"])


        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label
