"""PyTorch Multimodal Clinical Architecture (Blood/Lab Tabular + Cardiac CT/MRI Imaging).

Designed for strict provenance transparency:
- The Tabular Branch is trained directly on the Indian hospital dataset (10.17632/dzz48mvjht.1).
- The Cardiac Imaging Branch (CT / MRI / Angiogram) uses modality-gated fusion with
  missing-modality masking so tabular-only Indian datasets train cleanly without noise,
  while allowing immediate fine-tuning when institutional Indian DICOMs (e.g., ICADD)
  are supplied.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset


class TabularClinicalEncoder(nn.Module):
    """Residual MLP encoder for preprocessed blood/lab and clinical tabular features."""

    def __init__(self, in_features: int, embed_dim: int = 64, dropout: float = 0.20):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        return self.act(h + self.res_block(h))


class LightweightCardiacCNN(nn.Module):
    """Compact 2D CNN encoder for single/multi-slice Cardiac CT/MRI tensors (B, 3, 224, 224)."""

    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x))


class ResNetCardiacEncoder(nn.Module):
    """Optional torchvision ResNet-18 cardiac imaging backbone."""

    def __init__(self, embed_dim: int = 64, pretrained: bool = False):
        super().__init__()
        try:
            from torchvision import models

            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
            in_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
            self.backbone = backbone
            self.proj = nn.Sequential(
                nn.Linear(in_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.SiLU(),
            )
            self._fallback = None
        except Exception:
            self._fallback = LightweightCardiacCNN(embed_dim=embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fallback is not None:
            return self._fallback(x)
        return self.proj(self.backbone(x))


class ModalityGatedFusionHead(nn.Module):
    """Gated cross-modal fusion that cleanly masks absent imaging modalities."""

    def __init__(self, embed_dim: int = 64, hidden_dim: int = 64, dropout: float = 0.20):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        z_tab: torch.Tensor,
        z_img: Optional[torch.Tensor] = None,
        has_imaging: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if z_img is None or has_imaging is None:
            fused = z_tab
            img_weight = torch.zeros((z_tab.shape[0], 1), device=z_tab.device)
            return self.classifier(fused).squeeze(-1), img_weight

        mask = has_imaging.view(-1, 1).float()
        gate = self.gate_net(torch.cat([z_tab, z_img], dim=-1)) * mask
        fused = z_tab + gate * (z_img - z_tab)
        img_weight = gate.mean(dim=-1, keepdim=True)
        return self.classifier(fused).squeeze(-1), img_weight


class ClinicalMultimodalNet(nn.Module):
    """Unified Clinical CVD Predictor combining Indian Blood/Lab Tabular + Cardiac Imaging."""

    def __init__(
        self,
        tabular_in_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        use_resnet_backbone: bool = False,
        pretrained_imaging: bool = False,
    ):
        super().__init__()
        self.tabular_encoder = TabularClinicalEncoder(tabular_in_dim, embed_dim=embed_dim)
        if use_resnet_backbone:
            self.imaging_encoder: nn.Module = ResNetCardiacEncoder(
                embed_dim=embed_dim, pretrained=pretrained_imaging
            )
        else:
            self.imaging_encoder = LightweightCardiacCNN(embed_dim=embed_dim)

        self.fusion_head = ModalityGatedFusionHead(embed_dim=embed_dim, hidden_dim=hidden_dim)
        self.imaging_trained: bool = False

    def forward(
        self,
        x_tab: torch.Tensor,
        x_img: Optional[torch.Tensor] = None,
        has_imaging: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_tab = self.tabular_encoder(x_tab)
        z_img = self.imaging_encoder(x_img) if x_img is not None else None
        return self.fusion_head(z_tab, z_img, has_imaging)


def prepare_imaging_tensor(
    source: Union[str, Path, np.ndarray, Image.Image],
    image_size: int = 224,
) -> torch.Tensor:
    """Load PNG/JPG, DICOM (.dcm), or NIfTI (.nii/.nii.gz) cardiac scan into (1, 3, H, W)."""
    arr: Optional[np.ndarray] = None

    if isinstance(source, Image.Image):
        arr = np.asarray(source.convert("RGB"), dtype=np.float32)
    elif isinstance(source, np.ndarray):
        arr = source.astype(np.float32)
    else:
        path = Path(source)
        suffix = path.suffix.lower()
        name_lower = path.name.lower()

        if suffix == ".dcm":
            try:
                import pydicom

                ds = pydicom.dcmread(str(path))
                pixel_array = ds.pixel_array.astype(np.float32)
                if pixel_array.ndim == 3:
                    pixel_array = pixel_array[pixel_array.shape[0] // 2]
                arr = pixel_array
            except ImportError as exc:
                raise ImportError(
                    "pydicom is required to load .dcm cardiac scans. Install with `pip install pydicom`."
                ) from exc
        elif name_lower.endswith(".nii") or name_lower.endswith(".nii.gz"):
            try:
                import nibabel as nib

                vol = nib.load(str(path)).get_fdata().astype(np.float32)
                while vol.ndim > 2:
                    mid = vol.shape[-1] // 2
                    vol = vol[..., mid]
                arr = vol
            except ImportError as exc:
                raise ImportError(
                    "nibabel is required to load NIfTI cardiac volumes. Install with `pip install nibabel`."
                ) from exc
        else:
            img = Image.open(path).convert("RGB")
            arr = np.asarray(img, dtype=np.float32)

    # Normalize intensity into [0, 1] and ensure 3-channel RGB shape (H, W, 3)
    arr = np.nan_to_num(arr, nan=0.0)
    min_val, max_val = float(arr.min()), float(arr.max())
    if max_val > min_val:
        arr = (arr - min_val) / (max_val - min_val)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    pil_img = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8))
    pil_img = pil_img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    tensor_arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    # Channel-first (1, 3, H, W)
    tensor = torch.from_numpy(tensor_arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


def train_tabular_multimodal_branch(
    X_train_proc: np.ndarray,
    y_train: np.ndarray,
    X_val_proc: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Tuple[ClinicalMultimodalNet, List[Dict[str, float]]]:
    """Train the Tabular Branch + Fusion Head of ClinicalMultimodalNet on Indian data."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ClinicalMultimodalNet(tabular_in_dim=X_train_proc.shape[1]).to(device)
    pos_count = float((y_train == 1).sum())
    neg_count = float((y_train == 0).sum())
    pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_ds = TensorDataset(
        torch.tensor(X_train_proc, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val_proc, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits, _ = model(bx, x_img=None, has_imaging=None)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(X_val_t, x_img=None, has_imaging=None)
            val_loss = float(criterion(val_logits, y_val_t).item())

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": total_loss / max(len(train_ds), 1),
                "val_loss": val_loss,
            }
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu")
    model.eval()
    return model, history


@torch.no_grad()
def predict_multimodal_probs(
    model: ClinicalMultimodalNet,
    X_proc: np.ndarray,
    image_tensor: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, float]:
    """Run inference in tabular-only mode or multimodal (tabular + CT/MRI) mode."""
    model.eval()
    x_tab = torch.tensor(X_proc, dtype=torch.float32)

    if image_tensor is not None and model.imaging_trained:
        if image_tensor.shape[0] == 1 and x_tab.shape[0] > 1:
            image_tensor = image_tensor.repeat(x_tab.shape[0], 1, 1, 1)
        has_img = torch.ones((x_tab.shape[0],), dtype=torch.float32)
        logits, img_weight = model(x_tab, x_img=image_tensor, has_imaging=has_img)
        mean_gate = float(img_weight.mean().item())
    else:
        logits, _ = model(x_tab, x_img=None, has_imaging=None)
        mean_gate = 0.0

    probs = torch.sigmoid(logits).cpu().numpy()
    return probs, mean_gate
