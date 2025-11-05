
from typing import Union
from pathlib import Path
import random

import numpy as np
from tqdm.auto import tqdm

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import Dataset


try:
    from sklearnex import patch_sklearn
    patch_sklearn()
except ImportError:
    print("sklearnex not installed, using standard sklearn")


from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torchvision.transforms.functional import InterpolationMode as IM

# ImageNet normalization
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

default_transform_baseline = T.Compose([
    T.ToPILImage(),
    T.ToTensor(), 
])

default_transform = T.Compose([
    T.ToPILImage(),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), 
])


transform_baseline = T.Compose([
    T.ToPILImage(), 
    T.RandomResizedCrop(size=64, scale=(0.2, 1.0)),                # crop & resize back to 64x64
    T.RandomHorizontalFlip(p=0.5),               # flip half the time
    T.RandomApply([T.ColorJitter(0.8*0.5, 0.8*0.5, 0.8*0.5, 0.2*0.5)], p=0.8), # strong color jitter
    T.RandomGrayscale(p=0.2),                    # grayscale occasionally
    T.GaussianBlur(kernel_size=5, sigma=(0.1,2.0)), # blur augment
    T.ToTensor(),                                # convert to tensor
])



transform_resnet34 = T.Compose([
    T.ToPILImage(), 
    T.RandomResizedCrop(size=64, scale=(0.25, 1.0), ratio=(0.75, 1.33), interpolation=IM.BICUBIC),     # crop & resize back to 64x64
    T.RandomHorizontalFlip(p=0.5),                                                                       # flip half the time
    T.RandomApply([T.ColorJitter(brightness=0.8, contrast=0.8, saturation=0.8, hue=0.2)], p=0.8),
    T.RandomGrayscale(p=0.2),                                                                          # grayscale occasionally
    T.RandomApply([T.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.5),
    T.RandomSolarize(threshold=128, p=0.2),                                                            # blur augment + solarize
    T.ToTensor(),                                                                                       # convert to tensor
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),                                                  #Normalize                   
])

# ---------- SimCLR two-views utilities ----------

class SimCLRTransform:
    """
    Apply the same base transform twice to produce two independent views.
    Returns: (view1, view2)
    """
    def __init__(self, base_transform):
        self.base_transform = base_transform

    def __call__(self, x):
        xi = self.base_transform(x)
        xj = self.base_transform(x)
        return xi, xj



class ImageDatasetNPZ(Dataset):
    def __init__(self, data_path: Union[str, Path], transform=default_transform):
        self.load_from_npz(data_path)
        self.transform = transform

    def load_from_npz(self, data_path: Union[str, Path]):
        data = np.load(data_path)
        self.images = data['images']
        self.labels = data['labels']

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label
    
    
def extract_features_and_labels(model, dataloader, normalize=False):
    """
    Extract features and labels from a dataloader using the given model.
    model: an encoder model taking as input a batch of images (batch_size, channels, height, width) and outputing either a batch of feature vectors (batch_size, feature_dim) or a list/tuple in which the first element is the batch of feature vectors (batch_size, feature_dim)
    dataloader: a PyTorch dataloader providing batches of (images, labels)
    returns: features (num_samples, feature_dim), labels (num_samples,)
    """
    features = []
    labels = []

    device = next(model.parameters()).device

    for batch in tqdm(dataloader, disable=True):
        x, y = batch
        x = x.to(device)
        with torch.no_grad():
            feats = model.get_features(x)
        features.append(feats.cpu())
        labels.append(y)

    features = torch.cat(features, dim=0)
    labels = torch.cat(labels, dim=0)

    if normalize:
        features = F.normalize(features, dim=1)

    return features, labels



def run_knn_probe(train_features, train_labels, test_features, test_labels):
    """
    Runs a k-NN probe on the given features and labels.
    train_features: (num_train_samples, feature_dim)
    train_labels: (num_train_samples,)
    test_features: (num_test_samples, feature_dim)
    test_labels: (num_test_samples,)
    returns: accuracy (float)
    """
    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    knn.fit(train_features, train_labels)
    test_preds = knn.predict(test_features)
    accuracy = accuracy_score(test_labels, test_preds)
    return accuracy

def run_linear_probe(train_features, train_labels, test_features, test_labels):
    """
    Runs a linear probe on the given features and labels.
    train_features: (num_train_samples, feature_dim)
    train_labels: (num_train_samples,)
    test_features: (num_test_samples, feature_dim)
    test_labels: (num_test_samples,)
    returns: accuracy (float)
    """
    logreg = LogisticRegression(max_iter=1000, n_jobs=-1)
    logreg.fit(train_features, train_labels)
    test_preds = logreg.predict(test_features)
    accuracy = accuracy_score(test_labels, test_preds)
    return accuracy


def seed_all(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    # The following lines are commented out to allow for non-deterministic behavior which can improve performance on some models.
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

################################# Additional Functions #################################
from typing import Any, Dict, Tuple, Callable, Optional, Union, List
from dataclasses import dataclass, field
import os, csv, json
from safetensors.torch import save_file as safe_save_file
import datetime

# ---------------- Defaults you can override ----------------
def default_contrastive_loss(z1, z2, tau=0.5):
    pass

@torch.no_grad()
def default_feature_extractor(model, loader, device, normalize: bool = True):
    return extract_features_and_labels(model, loader, normalize=normalize)

def default_probe(train_features, train_labels, test_features, test_labels) -> float:
    return run_knn_probe(train_features, train_labels, test_features, test_labels)

def noop_logger(*args, **kwargs):
    pass

# ---------------- Args container ----------------
@dataclass
class TrainArgs:
    # Core
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    device: torch.device
    train_loader: torch.utils.data.DataLoader                # (x1, x2, y) with augment
    train_loader_noaugment: torch.utils.data.DataLoader      # (x, y) for features
    test_loader_noaugment: torch.utils.data.DataLoader       # (x, y) for features
    val_loader: Optional[torch.utils.data.DataLoader] = None # (x1, x2, y) for val loss

    # Optional components
    scheduler: Optional[Any] = None
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = field(default_factory=lambda: default_contrastive_loss)
    feature_extractor_fn: Callable[..., Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=lambda: default_feature_extractor)
    probe_fn: Callable[..., float] = field(default_factory=lambda: default_probe)
    logger: Callable[..., None] = field(default_factory=lambda: noop_logger)

    # Hyperparams / flow
    epochs: int = 100
    tau: float = 0.5
    normalize_features: bool = True
    use_amp: bool = False
    eval_interval: int = 1   # run evaluation (val loss + kNN) every N epochs

    # Checkpointing (full-state)
    ckpt_dir: str = "./checkpoints"
    ckpt_name: str = "simclr_cifar10"
    save_every: int = 0          # save an epoch checkpoint every N epochs (0 -> disable)
    resume_from: Optional[str] = None  # path to .pt/.pth to resume from

    # Logging (durable)
    log_dir: str = "./logs"
    csv_name: str = "training_log.csv"
    use_tb: bool = False

    # UI
    tqdm_bar: bool = True

# ---------------- Utilities ----------------
def _getattr(args: Union[TrainArgs, Dict[str, Any]], key: str, default=None):
    if isinstance(args, dict):
        return args.get(key, default)
    return getattr(args, key, default)

def _ensure_dirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)

def _csv_log_init(csv_path: str, fieldnames: List[str]):
    new_file = not os.path.exists(csv_path)
    f = open(csv_path, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if new_file:
        writer.writeheader()
        f.flush()
    return f, writer

def _to_cpu_state_dict(state_dict):
    # make tensors portable & non-grad
    return {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in state_dict.items()}


def _save_checkpoint(path: str, args: TrainArgs, epoch: int, scaler: Optional[torch.cuda.amp.GradScaler] = None):
    to_save = {
        "epoch": epoch,
        "model_state": args.model.state_dict(),
        "optimizer_state": args.optimizer.state_dict(),
        "scheduler_state": args.scheduler.state_dict() if args.scheduler is not None else None,
        "amp_scaler_state": scaler.state_dict() if (scaler is not None) else None,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "args_dump": {
            "tau": args.tau,
            "epochs": args.epochs,
            "normalize_features": args.normalize_features,
        }
    }
    torch.save(to_save, path)

def _save_weights_safetensors(path: str, model: torch.nn.Module, extra_meta: Optional[dict] = None):
    tensors = _to_cpu_state_dict(model.state_dict())
    meta = {
        "format": "pytorch_state_dict",
        "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
    }
    if extra_meta:
        meta.update({str(k): str(v) for k, v in extra_meta.items()})
    safe_save_file(tensors, path, metadata=meta)

def _load_checkpoint(path: str, args: TrainArgs, scaler: Optional[torch.cuda.amp.GradScaler] = None) -> int:
    ckpt = torch.load(path, map_location=args.device)
    args.model.load_state_dict(ckpt["model_state"])
    args.optimizer.load_state_dict(ckpt["optimizer_state"])
    if args.scheduler is not None and ckpt.get("scheduler_state") is not None:
        args.scheduler.load_state_dict(ckpt["scheduler_state"])
    if scaler is not None and ckpt.get("amp_scaler_state") is not None:
        scaler.load_state_dict(ckpt["amp_scaler_state"])
    """if ckpt.get("rng_state") is not None:
        torch.set_rng_state(ckpt["rng_state"])
    if torch.cuda.is_available() and ckpt.get("cuda_rng_state_all") is not None:
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state_all"])
    """
    # Return next epoch index
    start_epoch = int(ckpt.get("epoch", -1)) + 1
    print(f"Resumed from {path} at epoch {start_epoch} (RNG state not restored).")
    return start_epoch

################################# Additional Functions #################################