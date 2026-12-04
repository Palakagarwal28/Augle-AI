"""Phase 1.04 & Phase 2.01: Custom PyTorch Dataset and OpenCV transformation pipeline.

Implements:
- Scratch COCO JSON parser (no pycocotools wrapper required).
- Mathematically exact OpenCV letterbox resizing, homogeneous 2D affine
  augmentations (flip, rotation, scale, shear, translation), photometric jitter,
  and channel normalization.
- Synchronized transformation of bounding boxes, segmentation polygons, and
  rasterized semantic segmentation masks.
- Custom PyTorch Dataset, deterministic train/val splitting, DataLoader builder,
  and geometric self-verification tests.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class AffineConfig:
    """Configuration parameters for stochastic 2D affine and photometric transforms."""

    hflip_prob: float = 0.5
    max_rotate_deg: float = 18.0
    scale_range: tuple[float, float] = (0.85, 1.15)
    translate_frac: float = 0.08
    max_shear_deg: float = 6.0
    brightness_jitter: float = 0.15
    contrast_jitter: float = 0.15
    min_box_side_px: float = 4.0
    min_area_retention: float = 0.15


def build_homogeneous_affine_matrix(
    width: int,
    height: int,
    hflip: bool = False,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    shear_x_deg: float = 0.0,
    shear_y_deg: float = 0.0,
    tx: float = 0.0,
    ty: float = 0.0,
) -> np.ndarray:
    """Construct an exact 3x3 homogeneous 2D affine matrix about image center.

    Order of operations in image pixel coordinates:
        1. Optional horizontal flip about x = width / 2.
        2. Shift origin to image center (width / 2, height / 2).
        3. Apply isotropic scaling and in-plane rotation.
        4. Apply horizontal/vertical shear.
        5. Shift origin back and apply translation (tx, ty).
    """
    cx, cy = width / 2.0, height / 2.0

    mat_flip = np.eye(3, dtype=np.float64)
    if hflip:
        mat_flip[0, 0] = -1.0
        mat_flip[0, 2] = float(width)

    mat_to_center = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    mat_from_center = np.array([[1.0, 0.0, cx + tx], [0.0, 1.0, cy + ty], [0.0, 0.0, 1.0]], dtype=np.float64)

    theta = math.radians(angle_deg)
    cos_t = scale * math.cos(theta)
    sin_t = scale * math.sin(theta)
    # OpenCV positive angle rotates counter-clockwise in standard coordinates,
    # corresponding to [[cos, sin], [-sin, cos]] in y-down image coordinates.
    mat_rot_scale = np.array(
        [[cos_t, sin_t, 0.0], [-sin_t, cos_t, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    sx = math.tan(math.radians(shear_x_deg))
    sy = math.tan(math.radians(shear_y_deg))
    mat_shear = np.array([[1.0, sx, 0.0], [sy, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    total = mat_from_center @ mat_shear @ mat_rot_scale @ mat_to_center @ mat_flip
    return total


def transform_points(points: np.ndarray, matrix_3x3: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homogeneous affine matrix to an (N, 2) array of (x, y) points."""
    if len(points) == 0:
        return points.copy()
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    hom = np.hstack([points.astype(np.float64), ones])
    warped = hom @ matrix_3x3[:2, :].T
    return warped


def transform_boxes_affine(
    boxes_xyxy: np.ndarray,
    polygons_list: list[list[np.ndarray]],
    matrix_3x3: np.ndarray,
    width: int,
    height: int,
    min_side_px: float = 4.0,
    min_area_retention: float = 0.15,
) -> tuple[np.ndarray, list[int]]:
    """Transform bounding boxes accurately through an affine matrix.

    When polygon vertices are available, warps the true polygon contour vertices
    to obtain a tight post-rotation axis-aligned bounding box; otherwise warps the
    four box corners. Clips boxes to [0, width] x [0, height] and filters out
    degenerate or heavily truncated boxes.
    """
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32), []

    new_boxes: list[list[float]] = []
    kept_indices: list[int] = []

    for idx, box in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = [float(v) for v in box]
        orig_area = max(1e-6, (x2 - x1) * (y2 - y1))

        polys = polygons_list[idx] if idx < len(polygons_list) else []
        if polys:
            all_pts = np.vstack(polys)
            warped_pts = transform_points(all_pts, matrix_3x3)
        else:
            corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
            warped_pts = transform_points(corners, matrix_3x3)

        nx1 = float(np.clip(np.min(warped_pts[:, 0]), 0.0, float(width)))
        ny1 = float(np.clip(np.min(warped_pts[:, 1]), 0.0, float(height)))
        nx2 = float(np.clip(np.max(warped_pts[:, 0]), 0.0, float(width)))
        ny2 = float(np.clip(np.max(warped_pts[:, 1]), 0.0, float(height)))

        nw = nx2 - nx1
        nh = ny2 - ny1
        new_area = nw * nh
        if nw >= min_side_px and nh >= min_side_px and (new_area / orig_area) >= min_area_retention:
            new_boxes.append([nx1, ny1, nx2, ny2])
            kept_indices.append(idx)

    if not new_boxes:
        return np.zeros((0, 4), dtype=np.float32), []
    return np.array(new_boxes, dtype=np.float32), kept_indices


class OpenCVTransformPipeline:
    """OpenCV-based resizing, affine augmentation, and normalization pipeline."""

    def __init__(
        self,
        image_size: tuple[int, int] = (256, 256),
        train: bool = True,
        affine_cfg: AffineConfig | None = None,
    ) -> None:
        self.target_h, self.target_w = image_size
        self.train = train
        self.cfg = affine_cfg or AffineConfig()

    def letterbox(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        boxes_xyxy: np.ndarray,
        polygons_list: list[list[np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[np.ndarray]]]:
        """Aspect-ratio-preserving resize + symmetric padding to (target_h, target_w)."""
        orig_h, orig_w = image_bgr.shape[:2]
        scale = min(self.target_w / float(orig_w), self.target_h / float(orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        resized_img = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        resized_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        pad_x = (self.target_w - new_w) // 2
        pad_y = (self.target_h - new_h) // 2
        pad_right = self.target_w - new_w - pad_x
        pad_bottom = self.target_h - new_h - pad_y

        padded_img = cv2.copyMakeBorder(
            resized_img,
            pad_y,
            pad_bottom,
            pad_x,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        padded_mask = cv2.copyMakeBorder(
            resized_mask,
            pad_y,
            pad_bottom,
            pad_x,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=0,
        )

        # Exact scale-and-shift transform on boxes and polygons.
        scaled_boxes = boxes_xyxy.copy().astype(np.float32)
        if len(scaled_boxes) > 0:
            scaled_boxes[:, [0, 2]] = scaled_boxes[:, [0, 2]] * scale + pad_x
            scaled_boxes[:, [1, 3]] = scaled_boxes[:, [1, 3]] * scale + pad_y
            scaled_boxes[:, [0, 2]] = np.clip(scaled_boxes[:, [0, 2]], 0.0, float(self.target_w))
            scaled_boxes[:, [1, 3]] = np.clip(scaled_boxes[:, [1, 3]], 0.0, float(self.target_h))

        scaled_polys: list[list[np.ndarray]] = []
        for polys in polygons_list:
            obj_polys: list[np.ndarray] = []
            for p in polys:
                p_new = p.astype(np.float64).copy()
                p_new[:, 0] = p_new[:, 0] * scale + pad_x
                p_new[:, 1] = p_new[:, 1] * scale + pad_y
                obj_polys.append(p_new)
            scaled_polys.append(obj_polys)

        return padded_img, padded_mask, scaled_boxes, scaled_polys

    def _apply_photometric(self, image_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
        """Apply random contrast/brightness jitter in OpenCV BGR space."""
        alpha = 1.0 + rng.uniform(-self.cfg.contrast_jitter, self.cfg.contrast_jitter)
        beta = rng.uniform(-self.cfg.brightness_jitter, self.cfg.brightness_jitter) * 255.0
        jittered = cv2.convertScaleAbs(image_bgr, alpha=alpha, beta=beta)
        return jittered

    def __call__(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        boxes_xyxy: np.ndarray,
        labels: np.ndarray,
        polygons_list: list[list[np.ndarray]],
        rng: random.Random | None = None,
    ) -> dict[str, Any]:
        """Run full letterbox + affine (if train) + photometric + normalization pipeline."""
        local_rng = rng or random
        img, msk, boxes, polys = self.letterbox(image_bgr, mask, boxes_xyxy, polygons_list)
        kept_labels = labels.copy()

        if self.train:
            hflip = local_rng.random() < self.cfg.hflip_prob
            angle = local_rng.uniform(-self.cfg.max_rotate_deg, self.cfg.max_rotate_deg)
            scale = local_rng.uniform(*self.cfg.scale_range)
            shear_x = local_rng.uniform(-self.cfg.max_shear_deg, self.cfg.max_shear_deg)
            shear_y = local_rng.uniform(-self.cfg.max_shear_deg, self.cfg.max_shear_deg)
            tx = local_rng.uniform(-self.cfg.translate_frac, self.cfg.translate_frac) * self.target_w
            ty = local_rng.uniform(-self.cfg.translate_frac, self.cfg.translate_frac) * self.target_h

            mat = build_homogeneous_affine_matrix(
                width=self.target_w,
                height=self.target_h,
                hflip=hflip,
                angle_deg=angle,
                scale=scale,
                shear_x_deg=shear_x,
                shear_y_deg=shear_y,
                tx=tx,
                ty=ty,
            )

            img = cv2.warpAffine(
                img,
                mat[:2, :],
                (self.target_w, self.target_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(114, 114, 114),
            )
            msk = cv2.warpAffine(
                msk,
                mat[:2, :],
                (self.target_w, self.target_h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            boxes, kept_idx = transform_boxes_affine(
                boxes,
                polys,
                mat,
                width=self.target_w,
                height=self.target_h,
                min_side_px=self.cfg.min_box_side_px,
                min_area_retention=self.cfg.min_area_retention,
            )
            kept_labels = kept_labels[kept_idx] if len(kept_idx) > 0 else np.zeros((0,), dtype=np.int64)
            img = self._apply_photometric(img, local_rng)

        # Convert BGR -> RGB, scale to [0, 1], and normalize channel-wise.
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_norm = (img_rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor_img = torch.from_numpy(np.ascontiguousarray(img_norm.transpose(2, 0, 1)))
        tensor_mask = torch.from_numpy(np.ascontiguousarray(msk.astype(np.int64)))

        return {
            "image": tensor_img,
            "mask": tensor_mask,
            "boxes": torch.from_numpy(boxes.astype(np.float32)),
            "labels": torch.from_numpy(kept_labels.astype(np.int64)),
            "vis_rgb": torch.from_numpy(np.ascontiguousarray((img_rgb * 255.0).astype(np.uint8))),
        }


class COCODetectionSegmentationDataset(Dataset):
    """Custom PyTorch Dataset reading directly from a COCO JSON file."""

    def __init__(
        self,
        coco_json_path: Path,
        image_dir: Path,
        image_ids: list[int] | None = None,
        transform: OpenCVTransformPipeline | None = None,
        seed: int = 42,
    ) -> None:
        self.coco_json_path = Path(coco_json_path)
        self.image_dir = Path(image_dir)
        self.transform = transform or OpenCVTransformPipeline(train=True)
        self.seed = seed

        with self.coco_json_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        # Map arbitrary COCO category IDs -> contiguous 0-indexed class IDs.
        categories = sorted(coco["categories"], key=lambda c: c["id"])
        self.cat_id_to_idx = {c["id"]: i for i, c in enumerate(categories)}
        self.idx_to_cat_name = {i: c["name"] for i, c in enumerate(categories)}
        self.num_classes = len(categories)

        self.images_by_id: dict[int, dict[str, Any]] = {img["id"]: img for img in coco["images"]}
        self.anns_by_image: dict[int, list[dict[str, Any]]] = {img_id: [] for img_id in self.images_by_id}
        for ann in coco["annotations"]:
            iid = ann["image_id"]
            if iid in self.anns_by_image:
                self.anns_by_image[iid].append(ann)

        all_ids = sorted(self.images_by_id.keys())
        self.image_ids = image_ids if image_ids is not None else all_ids
        self._call_counter = 0

    def __len__(self) -> int:
        return len(self.image_ids)

    def _rasterize_annotations(
        self,
        height: int,
        width: int,
        anns: list[dict[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[np.ndarray]]]:
        """Rasterize COCO polygons onto a (H, W) class-ID mask and parse boxes."""
        mask = np.zeros((height, width), dtype=np.uint8)
        # Draw largest regions first so smaller components sit cleanly on top.
        sorted_anns = sorted(anns, key=lambda a: float(a.get("area", 0.0)), reverse=True)

        boxes: list[list[float]] = []
        labels: list[int] = []
        polygons_list: list[list[np.ndarray]] = []

        for ann in sorted_anns:
            cls_idx = self.cat_id_to_idx[ann["category_id"]]
            seg_val = cls_idx + 1  # 0 reserved for background
            obj_polys: list[np.ndarray] = []

            for poly in ann.get("segmentation", []):
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
                if len(pts) >= 3:
                    obj_polys.append(pts)
                    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], int(seg_val))

            x, y, w, h = [float(v) for v in ann["bbox"]]
            boxes.append([x, y, x + w, y + h])
            labels.append(cls_idx)
            polygons_list.append(obj_polys)

        boxes_np = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        labels_np = np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)
        return mask, boxes_np, labels_np, polygons_list

    @staticmethod
    def _select_primary_target(
        boxes_xyxy: torch.Tensor,
        labels: torch.Tensor,
        img_h: int,
        img_w: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select dominant target (preferring specific components if present) as [cx, cy, w, h]."""
        if len(boxes_xyxy) == 0:
            return torch.tensor(0, dtype=torch.long), torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32)

        # Prefer specific PCB sub-components (labels > 0) when available for richer classification.
        areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
        non_board = torch.nonzero(labels > 0, as_tuple=False).flatten()
        if len(non_board) > 0:
            best_sub = non_board[torch.argmax(areas[non_board])]
            chosen_idx = int(best_sub.item())
        else:
            chosen_idx = int(torch.argmax(areas).item())

        x1, y1, x2, y2 = boxes_xyxy[chosen_idx]
        cx = ((x1 + x2) * 0.5) / float(img_w)
        cy = ((y1 + y2) * 0.5) / float(img_h)
        bw = (x2 - x1) / float(img_w)
        bh = (y2 - y1) / float(img_h)
        primary_bbox = torch.clamp(torch.stack([cx, cy, bw, bh]), 0.0, 1.0)
        primary_label = labels[chosen_idx]
        return primary_label, primary_bbox

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        image_id = self.image_ids[index]
        img_meta = self.images_by_id[image_id]
        img_path = self.image_dir / img_meta["file_name"]

        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not load image at {img_path}")

        h, w = image_bgr.shape[:2]
        anns = self.anns_by_image.get(image_id, [])
        mask, boxes_np, labels_np, polygons_list = self._rasterize_annotations(h, w, anns)

        self._call_counter += 1
        local_rng = random.Random(self.seed + index * 1009 + self._call_counter)
        out = self.transform(
            image_bgr=image_bgr,
            mask=mask,
            boxes_xyxy=boxes_np,
            labels=labels_np,
            polygons_list=polygons_list,
            rng=local_rng,
        )

        out_h, out_w = out["mask"].shape
        primary_label, primary_bbox = self._select_primary_target(
            out["boxes"], out["labels"], out_h, out_w
        )

        target = {
            "image_id": image_id,
            "file_name": img_meta["file_name"],
            "seg_mask": out["mask"],
            "primary_label": primary_label,
            "primary_bbox": primary_bbox,
            "boxes": out["boxes"],
            "labels": out["labels"],
            "vis_rgb": out["vis_rgb"],
        }
        return out["image"], target


def coco_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Collate fixed-shape tensors into batch tensors while keeping variable-length boxes."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = {
        "image_id": [item[1]["image_id"] for item in batch],
        "file_name": [item[1]["file_name"] for item in batch],
        "seg_mask": torch.stack([item[1]["seg_mask"] for item in batch], dim=0),
        "primary_label": torch.stack([item[1]["primary_label"] for item in batch], dim=0),
        "primary_bbox": torch.stack([item[1]["primary_bbox"] for item in batch], dim=0),
        "boxes": [item[1]["boxes"] for item in batch],
        "labels": [item[1]["labels"] for item in batch],
        "vis_rgb": torch.stack([item[1]["vis_rgb"] for item in batch], dim=0),
    }
    return images, targets


def create_train_val_splits(
    coco_json_path: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Deterministically split COCO image IDs into train and validation subsets."""
    with Path(coco_json_path).open("r", encoding="utf-8") as f:
        coco = json.load(f)
    all_ids = sorted(img["id"] for img in coco["images"])
    rng = random.Random(seed)
    shuffled = list(all_ids)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    val_ids = sorted(shuffled[:val_count])
    train_ids = sorted(shuffled[val_count:])
    return train_ids, val_ids


def build_dataloaders(
    coco_json_path: Path,
    image_dir: Path,
    image_size: tuple[int, int] = (256, 256),
    batch_size: int = 8,
    val_ratio: float = 0.2,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, dict[int, str]]:
    """Build reproducible train and validation PyTorch DataLoaders."""
    train_ids, val_ids = create_train_val_splits(coco_json_path, val_ratio=val_ratio, seed=seed)

    train_ds = COCODetectionSegmentationDataset(
        coco_json_path=coco_json_path,
        image_dir=image_dir,
        image_ids=train_ids,
        transform=OpenCVTransformPipeline(image_size=image_size, train=True),
        seed=seed,
    )
    val_ds = COCODetectionSegmentationDataset(
        coco_json_path=coco_json_path,
        image_dir=image_dir,
        image_ids=val_ids,
        transform=OpenCVTransformPipeline(image_size=image_size, train=False),
        seed=seed,
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
        generator=generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
        drop_last=False,
    )
    return train_loader, val_loader, train_ds.idx_to_cat_name


def verify_geometric_consistency() -> None:
    """Self-test verifying that OpenCV affine transforms keep masks & boxes aligned."""
    w, h = 256, 256
    mask = np.zeros((h, w), dtype=np.uint8)
    # Create an off-center rectangle polygon [60, 70] -> [170, 140].
    poly = np.array([[60, 70], [170, 70], [170, 140], [60, 140]], dtype=np.float32)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
    boxes = np.array([[60.0, 70.0, 170.0, 140.0]], dtype=np.float32)

    mat = build_homogeneous_affine_matrix(
        width=w, height=h, hflip=True, angle_deg=22.5, scale=0.9, shear_x_deg=4.0, tx=12.0, ty=-8.0
    )
    warped_mask = cv2.warpAffine(mask, mat[:2, :], (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    warped_boxes, kept = transform_boxes_affine(boxes, [[poly]], mat, width=w, height=h)
    assert len(kept) == 1, "Transformed box was unexpectedly dropped."

    ys, xs = np.where(warped_mask > 0)
    mask_bbox = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)
    bx1, by1, bx2, by2 = warped_boxes[0]
    # Tight polygon-warped bbox must agree with the rasterized mask bbox within <= 2px.
    diff = np.max(np.abs(np.array([bx1, by1, bx2, by2]) - mask_bbox))
    assert diff <= 2.5, f"Mask vs box mismatch after affine warp: diff={diff:.2f}px"
    print(f"[PASS] Affine geometric consistency verified (max box/mask discrepancy: {diff:.2f}px)")


if __name__ == "__main__":
    verify_geometric_consistency()
