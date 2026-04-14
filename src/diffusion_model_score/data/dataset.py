from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class MetadataVectorizer:
    numeric_columns: list[str]
    categorical_columns: list[str]
    means: dict[str, float]
    stds: dict[str, float]
    category_maps: dict[str, dict[str, int]]

    @classmethod
    def fit(
        cls, df: pd.DataFrame, numeric_columns: list[str], categorical_columns: list[str]
    ) -> "MetadataVectorizer":
        means = {}
        stds = {}
        for column in numeric_columns:
            series = pd.to_numeric(df[column], errors="coerce")
            means[column] = float(series.mean())
            std = float(series.std())
            stds[column] = std if std > 0 else 1.0

        category_maps = {}
        for column in categorical_columns:
            values = sorted(df[column].fillna("unknown").astype(str).unique().tolist())
            category_maps[column] = {value: idx for idx, value in enumerate(values)}

        return cls(
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
            means=means,
            stds=stds,
            category_maps=category_maps,
        )

    @property
    def output_dim(self) -> int:
        return len(self.numeric_columns) + sum(len(v) for v in self.category_maps.values())

    def transform_row(self, row: pd.Series) -> torch.Tensor:
        values: list[float] = []

        for column in self.numeric_columns:
            value = float(row[column])
            value = (value - self.means[column]) / self.stds[column]
            values.append(value)

        for column in self.categorical_columns:
            one_hot = np.zeros(len(self.category_maps[column]), dtype=np.float32)
            raw_value = str(row[column]) if pd.notna(row[column]) else "unknown"
            if raw_value not in self.category_maps[column]:
                raw_value = next(iter(self.category_maps[column]))
            one_hot[self.category_maps[column][raw_value]] = 1.0
            values.extend(one_hot.tolist())

        return torch.tensor(values, dtype=torch.float32)


class PanelImageMetadataDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_column: str,
        image_size: int,
        vectorizer: MetadataVectorizer,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_column = image_column
        self.image_size = image_size
        self.vectorizer = vectorizer

    def __len__(self) -> int:
        return len(self.dataframe)

    def _load_image(self, path: str | Path) -> torch.Tensor:
        image = Image.open(path).convert("RGB").resize((self.image_size, self.image_size))
        array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        array = np.transpose(array, (2, 0, 1))
        return torch.tensor(array, dtype=torch.float32)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.dataframe.iloc[index]
        image = self._load_image(row[self.image_column])
        metadata = self.vectorizer.transform_row(row)
        return {
            "image": image,
            "metadata": metadata,
        }

