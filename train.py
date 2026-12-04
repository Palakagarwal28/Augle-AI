"""Phase 2: Custom CNN architecture, manual PyTorch training loop, and TensorBoard tracking.

Implements:
- AuglePCBNet: A custom multi-task encoder-decoder CNN built strictly from
  PyTorch primitives (no pre-built ResNet or off-the-shelf backbones).
- MultiTaskPCBLoss: Custom composite loss combining Cross-Entropy + Soft Dice
  segmentation loss, Smooth L1 + Complete-IoU (CIoU) bounding-box loss, and
  label-smoothed classification loss.
- Manual PyTorch training & validation loop with explicit device placement,
  gradient norm clipping, Warmup + Cosine Annealing LR scheduler, and Early
  Stopping checkpointing.
- TensorBoard scalar curves + per-epoch augmented image/mask/box visualizations
  and structured JSON metrics logging for Phase 3 RAG auditing.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dataset import build_dataloaders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train")


def set_seed(seed: int = 42) -> None:
    """Ensure deterministic behavior across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block built from scratch."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(self.pool(x))
        return x * scale


class MultiScaleStem(nn.Module):
    """Parallel 3x3 and dilated 3x3 (RF=5x5) stem for fine PCB traces & large boards."""

    def __init__(self, in_channels: int = 3, out_channels: int = 32) -> None:
        super().__init__()
        half = out_channels // 2
        self.branch_local = nn.Sequential(
            nn.Conv2d(in_channels, half, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(half),
            nn.SiLU(inplace=True),
        )
        self.branch_context = nn.Sequential(
            nn.Conv2d(in_channels, half, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(half),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.branch_local(x)
        f2 = self.branch_context(x)
        return self.fuse(torch.cat([f1, f2], dim=1))


class ResidualConvBlock(nn.Module):
    """Custom residual block with BatchNorm, SiLU, SE attention, and projection skip."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels, reduction=4)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + residual)


class ASPPContextBlock(nn.Module):
    """Multi-dilation bottleneck block capturing multi-scale component context."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        branch_ch = channels // 4
        self.b1 = nn.Sequential(
            nn.Conv2d(channels, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(channels, branch_ch, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(channels, branch_ch, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b4_pool = nn.AdaptiveAvgPool2d(1)
        self.b4_conv = nn.Sequential(
            nn.Conv2d(channels, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(branch_ch * 4, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        p1 = self.b1(x)
        p2 = self.b2(x)
        p3 = self.b3(x)
        p4 = F.interpolate(self.b4_conv(self.b4_pool(x)), size=(h, w), mode="bilinear", align_corners=False)
        return self.project(torch.cat([p1, p2, p3, p4], dim=1)) + x


class AuglePCBNet(nn.Module):
    """Custom Multi-Task CNN from scratch for PCB segmentation, localization, & classification."""

    def __init__(self, num_classes: int = 4, base_channels: int = 32) -> None:
        super().__init__()
        self.num_classes = num_classes
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 6

        self.stem = MultiScaleStem(in_channels=3, out_channels=c1)
        self.enc1 = ResidualConvBlock(c1, c1, stride=1)
        self.enc2 = ResidualConvBlock(c1, c2, stride=2)
        self.enc3 = ResidualConvBlock(c2, c3, stride=2)
        self.enc4 = ResidualConvBlock(c3, c4, stride=2)
        self.bottleneck = ASPPContextBlock(c4)

        # U-Net style skip-connected decoder
        self.up3 = nn.Conv2d(c4, c3, kernel_size=1, bias=False)
        self.dec3 = ResidualConvBlock(c3 * 2, c3, stride=1)

        self.up2 = nn.Conv2d(c3, c2, kernel_size=1, bias=False)
        self.dec2 = ResidualConvBlock(c2 * 2, c2, stride=1)

        self.up1 = nn.Conv2d(c2, c1, kernel_size=1, bias=False)
        self.dec1 = ResidualConvBlock(c1 * 2, c1, stride=1)

        self.seg_head = nn.Conv2d(c1, num_classes + 1, kernel_size=1)

        # Global dual-pooling head for primary component classification & bbox regression
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(c4 * 2),
            nn.Linear(c4 * 2, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2),
        )
        self.cls_head = nn.Linear(128, num_classes)
        self.bbox_head = nn.Sequential(
            nn.Linear(128, 4),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s0 = self.stem(x)
        e1 = self.enc1(s0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.bottleneck(self.enc4(e3))

        d3 = F.interpolate(self.up3(e4), size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(self.up2(d3), size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(self.up1(d2), size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        seg_logits = self.seg_head(d1)

        pooled = torch.cat([self.avg_pool(e4), self.max_pool(e4)], dim=1)
        feat = self.shared_mlp(pooled)
        cls_logits = self.cls_head(feat)
        bbox_pred = self.bbox_head(feat)

        return {
            "seg_logits": seg_logits,
            "cls_logits": cls_logits,
            "bbox_pred": bbox_pred,
        }


def compute_ciou_and_iou(pred_cxcywh: torch.Tensor, target_cxcywh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Complete-IoU (CIoU) and standard IoU for normalized [cx, cy, w, h] boxes."""
    eps = 1e-7
    px, py, pw, ph = pred_cxcywh.unbind(-1)
    tx, ty, tw, th = target_cxcywh.unbind(-1)

    pw = torch.clamp(pw, min=eps)
    ph = torch.clamp(ph, min=eps)
    tw = torch.clamp(tw, min=eps)
    th = torch.clamp(th, min=eps)

    px1, py1, px2, py2 = px - 0.5 * pw, py - 0.5 * ph, px + 0.5 * pw, py + 0.5 * ph
    tx1, ty1, tx2, ty2 = tx - 0.5 * tw, ty - 0.5 * th, tx + 0.5 * tw, ty + 0.5 * th

    inter_w = torch.clamp(torch.min(px2, tx2) - torch.max(px1, tx1), min=0.0)
    inter_h = torch.clamp(torch.min(py2, ty2) - torch.max(py1, ty1), min=0.0)
    inter_area = inter_w * inter_h
    union_area = pw * ph + tw * th - inter_area + eps
    iou = inter_area / union_area

    # Enclosing box diagonal squared
    enc_x1 = torch.min(px1, tx1)
    enc_y1 = torch.min(py1, ty1)
    enc_x2 = torch.max(px2, tx2)
    enc_y2 = torch.max(py2, ty2)
    c2 = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2 + eps

    rho2 = (px - tx) ** 2 + (py - ty) ** 2
    v = (4.0 / (math.pi ** 2)) * (torch.atan(tw / th) - torch.atan(pw / ph)) ** 2
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)
    ciou = iou - (rho2 / c2 + alpha * v)
    return ciou, iou


class MultiTaskPCBLoss(nn.Module):
    """Custom multi-task loss: (CE + SoftDice) + (SmoothL1 + CIoU) + LabelSmoothedCE."""

    def __init__(
        self,
        num_classes: int = 4,
        seg_weight: float = 1.0,
        bbox_weight: float = 1.5,
        cls_weight: float = 0.8,
    ) -> None:
        super().__init__()
        self.num_seg_classes = num_classes + 1
        self.seg_weight = seg_weight
        self.bbox_weight = bbox_weight
        self.cls_weight = cls_weight

        # Upweight foreground component classes relative to background (class 0)
        seg_cls_weights = torch.ones(self.num_seg_classes, dtype=torch.float32)
        seg_cls_weights[0] = 0.4
        self.register_buffer("seg_cls_weights", seg_cls_weights)
        self.cls_ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    def _soft_dice_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=self.num_seg_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)
        dice_per_class = (2.0 * intersection + 1e-5) / (cardinality + 1e-5)
        # Focus Dice on classes present or foreground classes
        return 1.0 - dice_per_class[1:].mean()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        seg_logits = outputs["seg_logits"]
        cls_logits = outputs["cls_logits"]
        bbox_pred = outputs["bbox_pred"]

        seg_gt = targets["seg_mask"].to(seg_logits.device)
        cls_gt = targets["primary_label"].to(cls_logits.device)
        bbox_gt = targets["primary_bbox"].to(bbox_pred.device)

        ce_seg = F.cross_entropy(seg_logits, seg_gt, weight=self.seg_cls_weights.to(seg_logits.device))
        dice_seg = self._soft_dice_loss(seg_logits, seg_gt)
        loss_seg = 0.5 * ce_seg + 0.5 * dice_seg

        ciou, iou = compute_ciou_and_iou(bbox_pred, bbox_gt)
        loss_ciou = (1.0 - ciou).mean()
        loss_l1 = F.smooth_l1_loss(bbox_pred, bbox_gt, beta=0.05)
        loss_bbox = loss_l1 + loss_ciou

        loss_cls = self.cls_ce(cls_logits, cls_gt)

        total_loss = (
            self.seg_weight * loss_seg
            + self.bbox_weight * loss_bbox
            + self.cls_weight * loss_cls
        )

        # Compute batch metrics
        with torch.no_grad():
            pred_cls = torch.argmax(cls_logits, dim=1)
            cls_acc = (pred_cls == cls_gt).float().mean().item()
            bbox_iou = iou.mean().item()
            seg_pred = torch.argmax(seg_logits, dim=1)
            fg_pred = seg_pred > 0
            fg_gt = seg_gt > 0
            fg_inter = (fg_pred & fg_gt).sum().float()
            fg_union = (fg_pred | fg_gt).sum().float()
            fg_iou = (fg_inter / (fg_union + 1e-6)).item()

        details = {
            "total": float(total_loss.item()),
            "seg": float(loss_seg.item()),
            "bbox": float(loss_bbox.item()),
            "cls": float(loss_cls.item()),
            "cls_acc": float(cls_acc),
            "bbox_iou": float(bbox_iou),
            "fg_iou": float(fg_iou),
        }
        return total_loss, details


class EarlyStopping:
    """Stops training when validation loss fails to improve for `patience` epochs."""

    def __init__(self, patience: int = 4, min_delta: float = 1e-3) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float, epoch: int) -> bool:
        """Return True if a new best validation loss was achieved."""
        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 2,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a linear-warmup + cosine-annealing LR scheduler."""
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def render_epoch_visualization(
    vis_rgb: torch.Tensor,
    seg_gt: torch.Tensor,
    seg_pred: torch.Tensor,
    bbox_gt: torch.Tensor,
    bbox_pred: torch.Tensor,
    max_samples: int = 4,
) -> torch.Tensor:
    """Create a (3, H_grid, W_grid) uint8 tensor showing GT vs predicted boxes & masks."""
    n = min(max_samples, vis_rgb.shape[0])
    panels: list[np.ndarray] = []

    palette = np.array(
        [
            [0, 0, 0],
            [0, 220, 120],
            [255, 165, 0],
            [70, 180, 255],
            [240, 70, 200],
        ],
        dtype=np.uint8,
    )

    for i in range(n):
        img = vis_rgb[i].cpu().numpy().copy()
        h, w = img.shape[:2]
        gt_m = seg_gt[i].cpu().numpy()
        pr_m = seg_pred[i].cpu().numpy()

        gt_color = palette[np.clip(gt_m, 0, len(palette) - 1)]
        pr_color = palette[np.clip(pr_m, 0, len(palette) - 1)]

        gt_overlay = cv2.addWeighted(img, 0.65, gt_color, 0.35, 0)
        pr_overlay = cv2.addWeighted(img, 0.65, pr_color, 0.35, 0)

        def draw_cxcywh(canvas: np.ndarray, box: torch.Tensor, color: tuple[int, int, int], tag: str) -> None:
            cx, cy, bw, bh = [float(v) for v in box.cpu().tolist()]
            x1 = int(np.clip((cx - 0.5 * bw) * w, 0, w - 1))
            y1 = int(np.clip((cy - 0.5 * bh) * h, 0, h - 1))
            x2 = int(np.clip((cx + 0.5 * bw) * w, 0, w - 1))
            y2 = int(np.clip((cy + 0.5 * bh) * h, 0, h - 1))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(canvas, tag, (x1 + 2, max(14, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        draw_cxcywh(gt_overlay, bbox_gt[i], (0, 255, 0), "GT")
        draw_cxcywh(pr_overlay, bbox_pred[i], (255, 80, 80), "PRED")
        pair = np.hstack([gt_overlay, pr_overlay])
        panels.append(pair)

    grid_hwc = np.vstack(panels)
    return torch.from_numpy(np.ascontiguousarray(grid_hwc.transpose(2, 0, 1)))


def compute_grad_norm(model: nn.Module) -> float:
    """Compute global L2 gradient norm across all trainable parameters."""
    total_sq = 0.0
    for param in model.parameters():
        if param.grad is not None:
            g_norm = param.grad.data.norm(2).item()
            total_sq += g_norm * g_norm
    return math.sqrt(total_sq)


def train_and_evaluate(
    coco_json: Path,
    image_dir: Path,
    epochs: int = 10,
    batch_size: int = 8,
    image_size: int = 192,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 4,
    seed: int = 42,
    log_dir: Path = Path("runs/augle_pcb_cnn"),
    ckpt_dir: Path = Path("checkpoints"),
    metrics_out: Path = Path("logs/training_metrics.json"),
) -> dict[str, Any]:
    """Run manual PyTorch training & validation loop with TensorBoard logging."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training AuglePCBNet on device=%s", device)

    train_loader, val_loader, idx_to_cat = build_dataloaders(
        coco_json_path=coco_json,
        image_dir=image_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        val_ratio=0.2,
        num_workers=0,
        seed=seed,
    )
    num_classes = len(idx_to_cat)
    model = AuglePCBNet(num_classes=num_classes, base_channels=32).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Initialized AuglePCBNet with %d trainable parameters across %d classes.", param_count, num_classes)

    criterion = MultiTaskPCBLoss(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = build_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=min(2, max(1, epochs // 4)))
    early_stopper = EarlyStopping(patience=patience, min_delta=1e-3)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    history: list[dict[str, Any]] = []
    best_ckpt_path = ckpt_dir / "best_model.pt"

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        # --- Training Phase ---
        model.train()
        train_totals = {"total": 0.0, "seg": 0.0, "bbox": 0.0, "cls": 0.0, "cls_acc": 0.0, "bbox_iou": 0.0, "fg_iou": 0.0}
        grad_norms: list[float] = []
        n_train_batches = 0
        first_aug_batch: tuple[torch.Tensor, dict[str, Any], dict[str, torch.Tensor]] | None = None

        for images, targets in train_loader:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss, batch_stats = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            grad_norms.append(compute_grad_norm(model))
            optimizer.step()

            for k in train_totals:
                train_totals[k] += batch_stats[k]
            n_train_batches += 1

            if first_aug_batch is None:
                first_aug_batch = (
                    images.detach().cpu(),
                    targets,
                    {k: v.detach().cpu() for k, v in outputs.items()},
                )

        train_avg = {k: v / max(1, n_train_batches) for k, v in train_totals.items()}
        mean_grad_norm = float(np.mean(grad_norms)) if grad_norms else 0.0

        # --- Validation Phase ---
        model.eval()
        val_totals = {"total": 0.0, "seg": 0.0, "bbox": 0.0, "cls": 0.0, "cls_acc": 0.0, "bbox_iou": 0.0, "fg_iou": 0.0}
        n_val_batches = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                outputs = model(images)
                _, batch_stats = criterion(outputs, targets)
                for k in val_totals:
                    val_totals[k] += batch_stats[k]
                n_val_batches += 1

        val_avg = {k: v / max(1, n_val_batches) for k, v in val_totals.items()}
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        is_best = early_stopper.step(val_avg["total"], epoch=epoch)
        if is_best:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_avg["total"],
                    "idx_to_cat": idx_to_cat,
                },
                best_ckpt_path,
            )

        # --- TensorBoard Logging ---
        writer.add_scalar("Loss/train", train_avg["total"], epoch)
        writer.add_scalar("Loss/val", val_avg["total"], epoch)
        writer.add_scalar("Loss/val_seg", val_avg["seg"], epoch)
        writer.add_scalar("Loss/val_bbox", val_avg["bbox"], epoch)
        writer.add_scalar("Loss/val_cls", val_avg["cls"], epoch)
        writer.add_scalar("Metrics/val_fg_IoU", val_avg["fg_iou"], epoch)
        writer.add_scalar("Metrics/val_bbox_IoU", val_avg["bbox_iou"], epoch)
        writer.add_scalar("Metrics/val_cls_acc", val_avg["cls_acc"], epoch)
        writer.add_scalar("LR/learning_rate", current_lr, epoch)
        writer.add_scalar("Gradients/global_norm", mean_grad_norm, epoch)

        if first_aug_batch is not None:
            _, b_targets, b_outputs = first_aug_batch
            seg_pred_idx = torch.argmax(b_outputs["seg_logits"], dim=1)
            vis_grid = render_epoch_visualization(
                vis_rgb=b_targets["vis_rgb"],
                seg_gt=b_targets["seg_mask"],
                seg_pred=seg_pred_idx,
                bbox_gt=b_targets["primary_bbox"],
                bbox_pred=b_outputs["bbox_pred"],
                max_samples=4,
            )
            writer.add_image("Augmented_Samples/GT_vs_Pred", vis_grid, global_step=epoch)

        ep_time = time.perf_counter() - t_ep
        ep_record = {
            "epoch": epoch,
            "lr": round(current_lr, 6),
            "grad_norm": round(mean_grad_norm, 4),
            "duration_sec": round(ep_time, 2),
            "is_best": is_best,
            "train": {k: round(v, 4) for k, v in train_avg.items()},
            "val": {k: round(v, 4) for k, v in val_avg.items()},
        }
        history.append(ep_record)
        logger.info(
            "Epoch %02d/%02d | lr=%.5f | train_loss=%.4f | val_loss=%.4f | val_fg_IoU=%.3f | val_bbox_IoU=%.3f | val_cls_acc=%.3f | best=%s (%.1fs)",
            epoch,
            epochs,
            current_lr,
            train_avg["total"],
            val_avg["total"],
            val_avg["fg_iou"],
            val_avg["bbox_iou"],
            val_avg["cls_acc"],
            is_best,
            ep_time,
        )

        if early_stopper.should_stop:
            logger.info("Early stopping triggered at epoch %d (best epoch=%d, best_val_loss=%.4f).", epoch, early_stopper.best_epoch, early_stopper.best_loss)
            break

    writer.flush()
    writer.close()

    summary = {
        "model_name": "AuglePCBNet",
        "trainable_parameters": param_count,
        "device": str(device),
        "image_size": image_size,
        "batch_size": batch_size,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "categories": idx_to_cat,
        "best_epoch": early_stopper.best_epoch,
        "best_val_loss": round(early_stopper.best_loss, 4),
        "early_stopped": early_stopper.should_stop,
        "best_checkpoint": str(best_ckpt_path),
        "tensorboard_log_dir": str(log_dir),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "epochs": history,
    }
    with metrics_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved training metrics log to %s", metrics_out)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train custom AuglePCBNet CNN from scratch on COCO PCB dataset.")
    parser.add_argument("--coco-json", type=Path, default=Path("data/annotations/instances_pcb.json"))
    parser.add_argument("--image-dir", type=Path, default=Path("data/raw_images"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        coco_json=args.coco_json,
        image_dir=args.image_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
    )
