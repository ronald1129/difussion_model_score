from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from diffusers import DDPMScheduler
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from diffusion_model_score.data.dataset import MetadataVectorizer, PanelImageMetadataDataset
from diffusion_model_score.models import MetadataConditionedUNet
from diffusion_model_score.utils import ensure_dir, set_seed


def _split_dataframe(df: pd.DataFrame, train_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    split_idx = int(len(shuffled) * train_fraction)
    return shuffled.iloc[:split_idx].copy(), shuffled.iloc[split_idx:].copy()


def _make_loader(
    dataframe: pd.DataFrame,
    image_column: str,
    image_size: int,
    vectorizer: MetadataVectorizer,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    dataset = PanelImageMetadataDataset(
        dataframe=dataframe,
        image_column=image_column,
        image_size=image_size,
        vectorizer=vectorizer,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def train(config: dict) -> None:
    seed = int(config["project"]["seed"])
    set_seed(seed)

    manifest_path = Path(config["paths"]["manifest_path"])
    output_dir = ensure_dir(config["paths"]["output_dir"])
    ensure_dir(output_dir / "checkpoints")

    df = pd.read_csv(manifest_path)
    data_cfg = config["data"]
    train_df, val_df = _split_dataframe(df, float(data_cfg["train_fraction"]), seed)

    vectorizer = MetadataVectorizer.fit(
        train_df,
        numeric_columns=list(data_cfg["metadata_numeric_columns"]),
        categorical_columns=list(data_cfg["metadata_categorical_columns"]),
    )

    train_loader = _make_loader(
        dataframe=train_df,
        image_column=data_cfg["image_column"],
        image_size=int(data_cfg["image_size"]),
        vectorizer=vectorizer,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(data_cfg["num_workers"]),
    )
    val_loader = _make_loader(
        dataframe=val_df,
        image_column=data_cfg["image_column"],
        image_size=int(data_cfg["image_size"]),
        vectorizer=vectorizer,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(data_cfg["num_workers"]),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cfg = config["model"]
    model = MetadataConditionedUNet(
        metadata_dim=vectorizer.output_dim,
        sample_size=int(model_cfg["sample_size"]),
        in_channels=int(model_cfg["in_channels"]),
        out_channels=int(model_cfg["out_channels"]),
        metadata_condition_channels=int(model_cfg["metadata_condition_channels"]),
        base_channels=int(model_cfg["base_channels"]),
        layers_per_block=int(model_cfg["layers_per_block"]),
        block_out_channels=list(model_cfg["block_out_channels"]),
        down_block_types=list(model_cfg["down_block_types"]),
        up_block_types=list(model_cfg["up_block_types"]),
    ).to(device)

    noise_scheduler = DDPMScheduler(num_train_timesteps=int(config["training"]["num_train_timesteps"]))
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    loss_fn = nn.MSELoss()

    history: list[dict[str, float]] = []

    for epoch in range(1, int(config["training"]["num_epochs"]) + 1):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch} train"):
            images = batch["image"].to(device)
            metadata = batch["metadata"].to(device)
            noise = torch.randn_like(images)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (images.shape[0],), device=device
            ).long()
            noisy_images = noise_scheduler.add_noise(images, noise, timesteps)

            optimizer.zero_grad()
            prediction = model(noisy_images=noisy_images, timesteps=timesteps, metadata=metadata)
            loss = loss_fn(prediction, noise)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=float(config["training"]["gradient_clip_norm"])
            )
            optimizer.step()

            train_loss += float(loss.item())

        train_loss /= max(len(train_loader), 1)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch} val"):
                images = batch["image"].to(device)
                metadata = batch["metadata"].to(device)
                noise = torch.randn_like(images)
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (images.shape[0],), device=device
                ).long()
                noisy_images = noise_scheduler.add_noise(images, noise, timesteps)
                prediction = model(noisy_images=noisy_images, timesteps=timesteps, metadata=metadata)
                loss = loss_fn(prediction, noise)
                val_loss += float(loss.item())

        val_loss /= max(len(val_loader), 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if epoch % int(config["training"]["save_every_epochs"]) == 0:
            checkpoint_path = output_dir / "checkpoints" / f"epoch_{epoch:03d}.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "vectorizer": {
                        "numeric_columns": vectorizer.numeric_columns,
                        "categorical_columns": vectorizer.categorical_columns,
                        "means": vectorizer.means,
                        "stds": vectorizer.stds,
                        "category_maps": vectorizer.category_maps,
                    },
                },
                checkpoint_path,
            )

        with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)

