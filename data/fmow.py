import json
import os
from os.path import exists, join

import numpy as np
import pandas as pd
import pytorch_lightning as L
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


FMOW_CATEGORIES = [
    "airport", "airport_hangar", "airport_terminal", "amusement_park",
    "aquaculture", "archaeological_site", "barn", "border_checkpoint",
    "burial_site", "car_dealership", "construction_site", "crop_field",
    "dam", "debris_or_rubble", "educational_institution", "electric_substation",
    "factory_or_powerplant", "fire_station", "flooded_road", "fountain",
    "gas_station", "golf_course", "ground_transportation_station", "helipad",
    "hospital", "impoverished_settlement", "interchange", "lake_or_pond",
    "lighthouse", "military_facility", "multi-unit_residential",
    "nuclear_powerplant", "office_building", "oil_or_gas_facility", "park",
    "parking_lot_or_garage", "place_of_worship", "police_station", "port",
    "prison", "race_track", "railway_bridge", "recreational_facility",
    "road_bridge", "runway", "shipyard", "shopping_mall",
    "single-unit_residential", "smokestack", "solar_farm", "space_facility",
    "stadium", "storage_tank", "surface_mine", "swimming_pool", "toll_booth",
    "tower", "tunnel_opening", "waste_disposal", "water_treatment_facility",
    "wind_farm", "zoo",
]


def compute_spherical_geo_weights(coord, ref_coords, temperature=1.0):
    """
    Compute strictly positive geographic proximity weights between a sample coordinate
    (lat, lon) in degrees and all training domain coordinates (N, 2) using great-circle
    angular distance followed by softmin.

    Args:
        coord (array-like): (lat, lon) in degrees.
        ref_coords (np.ndarray): shape (D, 2) of (lat, lon) in degrees.
        temperature (float): softmin temperature in radians.

    Returns:
        np.ndarray: shape (D,) positive weights summing to 1.
    """
    lat1 = np.radians(float(coord[0]))
    lon1 = np.radians(float(coord[1]))
    lat2 = np.radians(ref_coords[:, 0].astype(np.float64))
    lon2 = np.radians(ref_coords[:, 1].astype(np.float64))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    angular_dist = 2.0 * np.arcsin(np.sqrt(a))  # in [0, pi]

    logits = -angular_dist / max(float(temperature), 1e-6)
    logits = logits - np.max(logits)
    weights = np.exp(logits)
    weights = weights / (np.sum(weights) + 1e-12)
    return weights.astype(np.float32)


def _resolve_fmow_root(path):
    """Support `<path>/rgb_metadata.csv`, `<path>/fmow_v1.1/`, and sibling `<parent>/fmow_v1.1/`."""
    cleaned = os.path.normpath(path)
    candidates = [
        cleaned,
        join(cleaned, "fmow_v1.1"),
        join(os.path.dirname(cleaned), "fmow_v1.1"),
    ]
    for cand in candidates:
        if exists(join(cand, "rgb_metadata.csv")):
            return cand
    raise FileNotFoundError(
        f"Could not find `rgb_metadata.csv` in {candidates}. "
        "Download FMoW-WILDS via `wilds.get_dataset('fmow', root_dir='datasets/fmow', download=True)` "
        "or extract `fmow_v1.1.tar.gz` into `datasets/fmow/`."
    )


def build_or_load_country_splits(
    metadata_df,
    split_file,
    num_train_domains=100,
    num_val_domains=50,
    num_test_domains=50,
    seed=42,
):
    """
    Load an existing country-based spatial split JSON or deterministically create one
    with disjoint countries across train / val / test as in CoDEx Table 1
    (100 train / 50 val / 50 test countries).
    """
    if split_file and exists(split_file):
        with open(split_file, "r") as f:
            splits = json.load(f)
        return splits

    valid_countries = sorted(
        c for c in metadata_df["country_code"].dropna().unique().tolist()
        if str(c).strip() != "" and str(c).upper() != "UNK"
    )
    total_needed = num_train_domains + num_val_domains + num_test_domains
    if len(valid_countries) < total_needed:
        # Proportionally split all available countries if fewer than 200 are present
        n_total = len(valid_countries)
        n_train = max(1, int(round(n_total * num_train_domains / total_needed)))
        n_val = max(1, int(round(n_total * num_val_domains / total_needed)))
        n_test = max(1, n_total - n_train - n_val)
    else:
        n_train = num_train_domains
        n_val = num_val_domains
        n_test = num_test_domains

    # Rank countries by sample count so the top countries form the benchmark pool,
    # then shuffle deterministically into disjoint train / val / test domains.
    counts = metadata_df["country_code"].value_counts()
    ranked_countries = [c for c in counts.index.tolist() if c in set(valid_countries)]
    selected = ranked_countries[: (n_train + n_val + n_test)]

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(selected))
    shuffled = [selected[i] for i in perm]

    splits = {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val : n_train + n_val + n_test]),
    }

    if split_file:
        os.makedirs(os.path.dirname(os.path.abspath(split_file)), exist_ok=True)
        with open(split_file, "w") as f:
            json.dump(splits, f, indent=2)

    return splits


class FMoWDataset(Dataset):
    """
    Spatial domain-generalization dataset for FMoW (Functional Map of the World),
    treating each RGB satellite image independently as in WILDS and splitting domains
    by country (100 train / 50 val / 50 test countries; 62 land-use classes; 224x224 RGB).
    """

    def __init__(
        self,
        path,
        split="train",
        img_size=224,
        num_channels=3,
        num_classes=62,
        num_train_domains=100,
        num_val_domains=50,
        num_test_domains=50,
        split_file=None,
        geo_temperature=1.0,
        seed=42,
    ):
        super().__init__()
        self.root = _resolve_fmow_root(path)
        self.images_dir = join(self.root, "images")
        self.split = split
        self.img_size = img_size
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.geo_temperature = geo_temperature

        metadata = pd.read_csv(join(self.root, "rgb_metadata.csv"))
        # Preserve original CSV row index for WILDS image filenames `rgb_img_<idx>.png`
        metadata["img_idx"] = np.arange(len(metadata))

        # Exclude sequestered images as in WILDS
        if "split" in metadata.columns:
            metadata = metadata[metadata["split"] != "seq"].copy()

        # Filter out unknown country codes
        metadata = metadata[
            metadata["country_code"].notna()
            & (metadata["country_code"].astype(str).str.upper() != "UNK")
        ].copy()

        # Category mapping (62 FMoW classes)
        self.category_to_idx = {cat: i for i, cat in enumerate(FMOW_CATEGORIES)}
        if "category" in metadata.columns:
            metadata = metadata[metadata["category"].isin(self.category_to_idx)].copy()
            metadata["label"] = metadata["category"].map(self.category_to_idx).astype(int)
        elif "label" in metadata.columns:
            metadata["label"] = metadata["label"].astype(int)
        else:
            raise KeyError("Expected `category` or `label` column in `rgb_metadata.csv`.")

        # Resolve lat / lon columns if present
        lat_col = "lat" if "lat" in metadata.columns else ("latitude" if "latitude" in metadata.columns else None)
        lon_col = "lon" if "lon" in metadata.columns else ("longitude" if "longitude" in metadata.columns else None)
        if lat_col is not None and lon_col is not None:
            metadata["_lat"] = pd.to_numeric(metadata[lat_col], errors="coerce").fillna(0.0)
            metadata["_lon"] = pd.to_numeric(metadata[lon_col], errors="coerce").fillna(0.0)
        else:
            metadata["_lat"] = 0.0
            metadata["_lon"] = 0.0

        # Build or load disjoint country splits
        if split_file is None:
            split_file = join(self.root, "fmow_country_splits.json")
        self.splits = build_or_load_country_splits(
            metadata,
            split_file=split_file,
            num_train_domains=num_train_domains,
            num_val_domains=num_val_domains,
            num_test_domains=num_test_domains,
            seed=seed,
        )

        # Compute geographic centroids for all training countries (ordered by domain id)
        self.train_countries = sorted(self.splits["train"])
        self.num_train_domains = len(self.train_countries)
        train_meta = metadata[metadata["country_code"].isin(self.train_countries)]
        country_centroids = (
            train_meta.groupby("country_code")[["_lat", "_lon"]].mean().to_dict("index")
        )
        self.train_latlon = np.array(
            [
                [
                    country_centroids.get(c, {}).get("_lat", 0.0),
                    country_centroids.get(c, {}).get("_lon", 0.0),
                ]
                for c in self.train_countries
            ],
            dtype=np.float64,
        )

        # Subset metadata for the requested split
        if split == "all":
            split_countries = sorted(
                self.splits["train"] + self.splits["val"] + self.splits["test"]
            )
        else:
            if split not in self.splits:
                raise ValueError(f"Unknown split `{split}`. Expected one of train, val, test, all.")
            split_countries = sorted(self.splits[split])

        self.country_to_domain = {c: i for i, c in enumerate(split_countries)}
        self.df = metadata[metadata["country_code"].isin(split_countries)].reset_index(drop=True)

        self.img_indices = self.df["img_idx"].to_numpy(dtype=np.int64)
        self.labels = self.df["label"].to_numpy(dtype=np.int64)
        self.domain_ids = np.array(
            [self.country_to_domain[c] for c in self.df["country_code"].tolist()],
            dtype=np.int64,
        )
        self.coords = self.df[["_lat", "_lon"]].to_numpy(dtype=np.float32)

        # Standard ImageNet normalization + spatial augmentations for training
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        if split in ["train", "all"]:
            self.transforms = T.Compose(
                [
                    T.Resize((img_size, img_size)),
                    T.RandomHorizontalFlip(p=0.5),
                    T.RandomVerticalFlip(p=0.5),
                    T.ToTensor(),
                    T.Normalize(mean=mean, std=std),
                ]
            )
        else:
            self.transforms = T.Compose(
                [
                    T.Resize((img_size, img_size)),
                    T.ToTensor(),
                    T.Normalize(mean=mean, std=std),
                ]
            )

        self.collate_fn = fmow_collate_fn

    def __len__(self):
        return len(self.df)

    def _load_image(self, img_idx):
        img_path = join(self.images_dir, f"rgb_img_{img_idx}.png")
        with Image.open(img_path) as img:
            return img.convert("RGB")

    def __getitem__(self, i):
        img = self._load_image(int(self.img_indices[i]))
        tensor = self.transforms(img)  # (3, H, W)
        # Add temporal dimension T=1 -> (1, 3, H, W) to match MultiUTAE's (B, T, C, H, W) convention
        data = tensor.unsqueeze(0)

        coord = self.coords[i]
        geo_weight = compute_spherical_geo_weights(
            coord, self.train_latlon, temperature=self.geo_temperature
        )

        return {
            "data": data,
            "gt": torch.tensor(self.labels[i], dtype=torch.long),
            "positions": torch.tensor([0], dtype=torch.long),
            "idx": int(self.domain_ids[i]),
            "split": self.split,
            "coord": torch.tensor(coord, dtype=torch.float32),
            "geo_weight": torch.tensor(geo_weight, dtype=torch.float32),
        }


def fmow_collate_fn(batch):
    idx = [x["idx"] for x in batch]
    split = [x["split"] for x in batch]
    output = {"idx": idx, "split": split}
    for key in batch[0].keys():
        if key in ("idx", "split"):
            continue
        output[key] = torch.stack([x[key] for x in batch])
    return output


class FMoWDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_dataset,
        val_dataset_domain_shift,
        test_dataset_domain_shift,
        global_batch_size=32,
        num_workers=4,
        num_nodes=1,
        num_devices=1,
        all_dataset=None,
        train_dataset_infer=None,
        val_dataset_no_domain_shift=None,
        test_dataset_no_domain_shift=None,
        transforms=None,
    ):
        super().__init__()
        self._builders = {
            "all": all_dataset,
            "train": train_dataset,
            "train_dataset_infer": train_dataset_infer,
            "val_domain_shift": val_dataset_domain_shift,
            "val_no_domain_shift": val_dataset_no_domain_shift,
            "test_domain_shift": test_dataset_domain_shift,
            "test_no_domain_shift": test_dataset_no_domain_shift,
        }
        self.num_workers = num_workers
        self.batch_size = max(1, global_batch_size // max(1, num_nodes * num_devices))
        print(f"[FMoW] Each GPU will receive {self.batch_size} images")

    @property
    def num_classes(self):
        if hasattr(self, "train_dataset"):
            return self.train_dataset.num_classes
        return self._builders["train"]().num_classes

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = self._builders["train"]()
            self.val_dataset_domain_shift = self._builders["val_domain_shift"]()
            print(f"[FMoW] Train size: {len(self.train_dataset)} ({self.train_dataset.num_train_domains} domains)")
            print(f"[FMoW] Val (OOD) size: {len(self.val_dataset_domain_shift)}")
        if stage == "test" or stage is None:
            self.test_dataset_domain_shift = self._builders["test_domain_shift"]()
            print(f"[FMoW] Test (OOD) size: {len(self.test_dataset_domain_shift)}")

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=True,
            drop_last=True,
            num_workers=self.num_workers,
            collate_fn=self.train_dataset.collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset_domain_shift,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=self.num_workers,
            collate_fn=self.val_dataset_domain_shift.collate_fn,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset_domain_shift,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=self.num_workers,
            collate_fn=self.test_dataset_domain_shift.collate_fn,
        )
