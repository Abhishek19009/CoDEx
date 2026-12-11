import glob
import json
import random
from os.path import exists, isdir, join

import numpy as np
import pytorch_lightning as L
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .fmow import compute_spherical_geo_weights


# Official 14 train / 10 test cities of the Onera Satellite Change Detection (OSCD) dataset
OSCD_DEFAULT_TRAIN_CITIES = [
    "abudhabi",
    "aguasclaras",
    "beihai",
    "beirut",
    "bercy",
    "bordeaux",
    "cupertino",
    "hongkong",
    "mumbai",
    "nantes",
    "paris",
    "pisa",
    "rennes",
    "saclay_e",
]

OSCD_DEFAULT_TEST_CITIES = [
    "brasilia",
    "chongqing",
    "dubai",
    "lasvegas",
    "milano",
    "montpellier",
    "norcia",
    "rio",
    "saclay_w",
    "valencia",
]

# Approximate (lat, lon) coordinates in degrees for all 24 OSCD cities (used by D3G)
OSCD_CITY_COORDS = {
    "abudhabi": [24.4539, 54.3773],
    "aguasclaras": [-15.8345, -48.0267],
    "beihai": [21.4811, 109.1200],
    "beirut": [33.8938, 35.5018],
    "bercy": [48.8386, 2.3822],
    "bordeaux": [44.8378, -0.5792],
    "brasilia": [-15.7975, -47.8919],
    "chongqing": [29.5630, 106.5516],
    "cupertino": [37.3230, -122.0322],
    "dubai": [25.2048, 55.2708],
    "hongkong": [22.3193, 114.1694],
    "lasvegas": [36.1699, -115.1398],
    "milano": [45.4642, 9.1900],
    "montpellier": [43.6108, 3.8767],
    "mumbai": [19.0760, 72.8777],
    "nantes": [47.2184, -1.5536],
    "norcia": [42.7927, 13.0933],
    "paris": [48.8566, 2.3522],
    "pisa": [43.7228, 10.4017],
    "rennes": [48.1173, -1.6778],
    "rio": [-22.9068, -43.1729],
    "saclay_e": [48.7297, 2.1720],
    "saclay_w": [48.7297, 2.1500],
    "valencia": [39.4699, -0.3763],
}


def _parse_city_list_file(filepath):
    with open(filepath, "r") as f:
        text = f.read().strip()
    cities = []
    for line in text.splitlines():
        for token in line.split(","):
            token = token.strip()
            if token:
                cities.append(token)
    return cities


def _find_band_file(folder, band_name):
    """Find a Sentinel-2 band file (e.g. B04, B03, B02) inside `folder`."""
    patterns = [
        join(folder, f"*{band_name}.tif"),
        join(folder, f"*{band_name}.TIF"),
        join(folder, f"*{band_name}.tiff"),
        join(folder, f"*{band_name}.png"),
    ]
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return None


def _load_rgb_image(city_dir, date_idx):
    """
    Load a single RGB image (date_idx in {1, 2}) for an OSCD city.
    Supports:
      1. `pair/img1.png`, `pair/img2.png` (standard OSCD RGB pair / HuggingFace OSCD_RGB)
      2. `imgs_1_rect/*_B04.tif, *_B03.tif, *_B02.tif` (IEEE DataPort / TorchGeo Sentinel-2)
      3. `imgs_1/*_B04.tif, *_B03.tif, *_B02.tif`
      4. `img1.png`, `img2.png` directly inside `city_dir`
    Returns float32 numpy array of shape (3, H, W) scaled to [0, 1].
    """
    # Layout 1 & 4: pre-built RGB pair PNG/JPG
    for rel in (
        join("pair", f"img{date_idx}.png"),
        join("pair", f"img{date_idx}.jpg"),
        f"img{date_idx}.png",
        f"img{date_idx}.jpg",
    ):
        candidate = join(city_dir, rel)
        if exists(candidate):
            with Image.open(candidate) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            return np.transpose(arr, (2, 0, 1))

    # Layout 2 & 3: Sentinel-2 individual bands (R=B04, G=B03, B=B02)
    for sub in (f"imgs_{date_idx}_rect", f"imgs_{date_idx}"):
        band_dir = join(city_dir, sub)
        if isdir(band_dir):
            channels = []
            for band in ("B04", "B03", "B02"):
                bfile = _find_band_file(band_dir, band)
                if bfile is None:
                    raise FileNotFoundError(
                        f"Missing Sentinel-2 band `{band}` in `{band_dir}`."
                    )
                with Image.open(bfile) as im:
                    arr = np.asarray(im, dtype=np.float32)
                channels.append(arr)
            rgb = np.stack(channels, axis=0)  # (3, H, W)
            # Robustly scale Sentinel-2 reflectance (typically 12-bit/16-bit) to [0, 1]
            max_val = float(np.percentile(rgb, 99.5)) if rgb.size > 0 else 1.0
            if max_val > 255.0:
                rgb = np.clip(rgb / max(max_val, 1.0), 0.0, 1.0)
            elif max_val > 1.0:
                rgb = np.clip(rgb / 255.0, 0.0, 1.0)
            return rgb

    raise FileNotFoundError(
        f"Could not locate date-{date_idx} RGB image for OSCD city in `{city_dir}`. "
        "Expected `pair/img1.png` & `pair/img2.png` or `imgs_1_rect/*_B0{4,3,2}.tif`."
    )


def _load_change_mask(city_name, images_root, labels_roots):
    """
    Load binary change map (H, W) with values in {0, 1}.
    Supports TorchGeo/IEEE DataPort (`Train Labels`/`Test Labels`) and flat layouts.
    """
    candidates = []
    for root in labels_roots:
        if not root or not isdir(root):
            continue
        candidates.extend(
            [
                join(root, city_name, "cm", "cm.png"),
                join(root, city_name, "cm", f"{city_name}-cm.tif"),
                join(root, city_name, "cm.png"),
                join(root, city_name, "mask.png"),
                join(root, f"{city_name}.png"),
                join(root, f"{city_name}.npy"),
            ]
        )
    # Also check inside the city's image folder itself
    candidates.extend(
        [
            join(images_root, city_name, "cm", "cm.png"),
            join(images_root, city_name, "cm.png"),
            join(images_root, city_name, "mask.png"),
        ]
    )

    for cand in candidates:
        if exists(cand):
            if cand.endswith(".npy"):
                arr = np.load(cand)
            else:
                with Image.open(cand) as im:
                    arr = np.asarray(im.convert("L"))
            return (arr > 0).astype(np.int64)

    raise FileNotFoundError(
        f"Could not locate binary change mask (`cm.png`) for OSCD city `{city_name}`."
    )


class OSCDDataset(Dataset):
    """
    OSCD-3 ch. (Onera Satellite Change Detection, 3-channel RGB) dataset matching CoDEx Table 1:
      - Task: binary change detection (2 classes: 0 = no change, 1 = change)
      - Temporal resolution: 2 (image pair)
      - Spatial resolution: 75x75 patches tiled from 600x600 city pairs (8x8 = 64 patches/city)
      - Splits: 14 train cities (896 samples), 10 test cities (640 samples)
    """

    def __init__(
        self,
        path,
        split="train",
        domain_shift=True,
        num_channels=3,
        num_classes=2,
        img_size=75,
        true_size=600,
        geo_temperature=1.0,
    ):
        super().__init__()
        self.path = path
        self.split = split
        self.domain_shift = domain_shift
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.img_size = img_size
        self.true_size = true_size
        self.geo_temperature = geo_temperature

        # Resolve IEEE DataPort / TorchGeo vs flat directory layout
        official_imgs = join(path, "Onera Satellite Change Detection dataset - Images")
        self.images_root = official_imgs if isdir(official_imgs) else (
            join(path, "images") if isdir(join(path, "images")) else path
        )
        self.labels_roots = [
            join(path, "Onera Satellite Change Detection dataset - Train Labels"),
            join(path, "Onera Satellite Change Detection dataset - Test Labels"),
            join(path, "labels"),
            path,
        ]

        # Resolve train / test city splits
        self.splits = self._load_splits()
        self.train_cities = sorted(self.splits["train"])
        self.num_train_domains = len(self.train_cities)

        if split == "val" and "val" not in self.splits:
            # Per Table 1 of CoDEx, OSCD-3ch has no separate validation split; fall back to test
            split_key = "test"
        else:
            split_key = split
        if split_key not in self.splits:
            raise ValueError(f"Split `{split}` not found in OSCD splits: {list(self.splits.keys())}")
        self.cities = sorted(self.splits[split_key])

        # Load city coordinates (from coord.json if provided, else built-in OSCD_CITY_COORDS)
        coord_file = join(path, "coord.json")
        if exists(coord_file):
            with open(coord_file, "r") as f:
                self.gps_coord = json.load(f)
        else:
            self.gps_coord = dict(OSCD_CITY_COORDS)

        self.train_latlon = np.array(
            [self.gps_coord.get(c, [0.0, 0.0]) for c in self.train_cities],
            dtype=np.float64,
        )

        # Preload city image pairs & binary masks resized to (true_size, true_size)
        # 24 cities at 600x600x3x2 float32 is small (~100 MB) and avoids repeated disk I/O
        self.city_images = []
        self.city_masks = []
        for city in self.cities:
            city_dir = join(self.images_root, city)
            img1 = torch.from_numpy(_load_rgb_image(city_dir, 1)).unsqueeze(0)  # (1, 3, H, W)
            img2 = torch.from_numpy(_load_rgb_image(city_dir, 2)).unsqueeze(0)  # (1, 3, H, W)
            mask = torch.from_numpy(
                _load_change_mask(city, self.images_root, self.labels_roots)
            ).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

            img1 = F.interpolate(img1, size=(true_size, true_size), mode="bilinear", align_corners=False)
            img2 = F.interpolate(img2, size=(true_size, true_size), mode="bilinear", align_corners=False)
            mask = F.interpolate(mask, size=(true_size, true_size), mode="nearest").squeeze(0).long()  # (1, H, W)

            pair = torch.cat([img1, img2], dim=0)  # (2, 3, true_size, true_size)
            self.city_images.append(pair)
            self.city_masks.append(mask)

        self.grid_size = self.true_size // self.img_size
        self.patches_per_city = self.grid_size ** 2  # 8*8 = 64 patches per city
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.collate_fn = oscd_collate_fn

    def _load_splits(self):
        split_json = join(self.path, "split.json")
        if exists(split_json):
            with open(split_json, "r") as f:
                return json.load(f)

        train_txt = join(self.images_root, "train.txt")
        test_txt = join(self.images_root, "test.txt")
        if exists(train_txt) and exists(test_txt):
            return {
                "train": _parse_city_list_file(train_txt),
                "test": _parse_city_list_file(test_txt),
            }

        return {
            "train": list(OSCD_DEFAULT_TRAIN_CITIES),
            "test": list(OSCD_DEFAULT_TEST_CITIES),
        }

    def __len__(self):
        return len(self.cities) * self.patches_per_city

    def _augment_train(self, data, gt):
        # Random crop of size (img_size, img_size)
        h, w = data.shape[-2], data.shape[-1]
        top = random.randint(0, h - self.img_size)
        left = random.randint(0, w - self.img_size)
        data = data[:, :, top : top + self.img_size, left : left + self.img_size]
        gt = gt[:, top : top + self.img_size, left : left + self.img_size]

        # Random horizontal flip
        if random.random() < 0.5:
            data = torch.flip(data, dims=[-1])
            gt = torch.flip(gt, dims=[-1])
        # Random vertical flip
        if random.random() < 0.5:
            data = torch.flip(data, dims=[-2])
            gt = torch.flip(gt, dims=[-2])
        # Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            data = torch.rot90(data, k=k, dims=[-2, -1])
            gt = torch.rot90(gt, k=k, dims=[-2, -1])
        return data, gt

    def __getitem__(self, i):
        city_idx = i // self.patches_per_city
        patch_idx = i % self.patches_per_city
        patch_i = patch_idx // self.grid_size
        patch_j = patch_idx % self.grid_size

        data = self.city_images[city_idx]  # (2, 3, true_size, true_size)
        gt = self.city_masks[city_idx]     # (1, true_size, true_size)

        if self.split == "train" and not self.domain_shift:
            data, gt = self._augment_train(data, gt)
        else:
            y0, y1 = patch_i * self.img_size, (patch_i + 1) * self.img_size
            x0, x1 = patch_j * self.img_size, (patch_j + 1) * self.img_size
            data = data[:, :, y0:y1, x0:x1].clone()
            gt = gt[:, y0:y1, x0:x1].clone()

        data = (data - self.mean) / self.std

        city_name = self.cities[city_idx]
        coord = self.gps_coord.get(city_name, [0.0, 0.0])
        geo_weight = compute_spherical_geo_weights(
            coord, self.train_latlon, temperature=self.geo_temperature
        )

        return {
            "data": data,                                     # (2, 3, 75, 75)
            "gt": gt.long(),                                  # (1, 75, 75)
            "positions": torch.tensor([0, 1], dtype=torch.long),
            "idx": int(city_idx),
            "split": self.split,
            "coord": torch.tensor(coord, dtype=torch.float32),
            "geo_weight": torch.tensor(geo_weight, dtype=torch.float32),
            "patch_ij": torch.tensor((patch_i, patch_j), dtype=torch.long),
        }


def oscd_collate_fn(batch):
    idx = [x["idx"] for x in batch]
    split = [x["split"] for x in batch]
    output = {"idx": idx, "split": split}
    for key in batch[0].keys():
        if key in ("idx", "split"):
            continue
        output[key] = torch.stack([x[key] for x in batch])
    return output


class OSCDDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_dataset,
        val_dataset_domain_shift,
        test_dataset_domain_shift,
        global_batch_size=8,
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
        print(f"[OSCD-3ch] Each GPU will receive {self.batch_size} image pairs")

    @property
    def num_classes(self):
        if hasattr(self, "train_dataset"):
            return self.train_dataset.num_classes
        return self._builders["train"]().num_classes

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = self._builders["train"]()
            self.val_dataset_domain_shift = self._builders["val_domain_shift"]()
            print(f"[OSCD-3ch] Train size: {len(self.train_dataset)} ({self.train_dataset.num_train_domains} domains)")
            print(f"[OSCD-3ch] Val/Test (OOD) size: {len(self.val_dataset_domain_shift)}")
        if stage == "test" or stage is None:
            self.test_dataset_domain_shift = self._builders["test_domain_shift"]()
            print(f"[OSCD-3ch] Test (OOD) size: {len(self.test_dataset_domain_shift)}")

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
