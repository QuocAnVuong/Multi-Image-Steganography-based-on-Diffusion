import os
import random
from PIL import Image
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from torchvision import transforms
from torchvision.transforms import Normalize
from datasets import load_from_disk
import numpy as np

# adjust to your VQVAE / UNet input size
H, W = 256, 256

class CocoDataset(Dataset):
    def __init__(self, hf_split, images_root, transform=None):
        self.hf = hf_split
        self.images_root = images_root
        self.transform = transform

    def __len__(self):
        return len(self.hf)

    def __getitem__(self, idx):
        # ensure idx is a Python int, not a numpy.int32/64
        idx = int(idx)

        ex = self.hf[idx]
        img_path = os.path.join(self.images_root, ex["file_name"])
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        caption = ex["captions"][0]
        return img, caption


def get_dataloader(
    data_dir,
    batch_size=32,
    num_workers=4,
    train_sample_size=1000,
    val_sample_size=100,
    seed: int = 42,
    H=256,
    W=256,
):
    """
    Returns DataLoaders sampling a *fixed* subset of train/val:
      • 10k train images
      • 1k val images
    The exact indices are stored in data_dir/splits/{train,val}_idx.npy
    so that subsequent runs (or other models) reuse the same split.
    """
    # 1) set up transforms
    normalize = Normalize(mean=[0.5]*3, std=[0.5]*3)
    transform_train = transforms.Compose([
        transforms.RandomCrop((H, W), pad_if_needed=True, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    transform_val = transforms.Compose([
        transforms.CenterCrop((H, W)),
        transforms.ToTensor(),
        normalize,
    ])

    # 2) load HF dataset
    ds = load_from_disk(data_dir)
    train_ds = CocoDataset(ds["train"], images_root=os.path.join(data_dir, "train2017"), transform=transform_train)
    val_ds   = CocoDataset(ds["validation"], images_root=os.path.join(data_dir, "val2017"),   transform=transform_val)

    # 3) prepare split storage
    split_dir = os.path.join(data_dir, "splits")
    os.makedirs(split_dir, exist_ok=True)
    train_idx_file = os.path.join(split_dir, "train_idx.npy")
    val_idx_file   = os.path.join(split_dir, "val_idx.npy")

    # 4) load or create indices
    if os.path.exists(train_idx_file) and os.path.exists(val_idx_file):
        train_idx = np.load(train_idx_file)
        val_idx   = np.load(val_idx_file)
    else:
        rng = np.random.default_rng(seed)
        # full ranges
        full_train = np.arange(len(train_ds))
        full_val   = np.arange(len(val_ds))
        # shuffle
        train_idx = rng.permutation(full_train)[:min(train_sample_size, len(full_train))]
        val_idx   = rng.permutation(full_val)  [:min(val_sample_size,   len(full_val))]
        # save for future runs
        np.save(train_idx_file, train_idx)
        np.save(val_idx_file,   val_idx)

    # 5) make samplers & loaders
    train_sampler = SubsetRandomSampler(train_idx)
    val_sampler   = SubsetRandomSampler(val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader