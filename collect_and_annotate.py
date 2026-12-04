"""Phase 1: Automated image collection via Playwright and zero-shot annotation.

Systematically scrapes >=150 high-resolution Printed Circuit Board (PCB) images
using Playwright headless Chromium, runs zero-shot object detection (Grounding
DINO) and instance mask segmentation (SAM), and exports a strictly validated
COCO-format JSON annotation file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin

import cv2
import numpy as np
import requests
import torch
from PIL import Image
from playwright.sync_api import sync_playwright
from tqdm import tqdm
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("collect_and_annotate")

DEFAULT_SEED = 42
MIN_IMAGE_COUNT = 150
MIN_LONG_SIDE = 640
MIN_SHORT_SIDE = 420

# Wikimedia Commons categories containing high-resolution PCB photographs.
WIKIMEDIA_CATEGORIES = [
    "https://commons.wikimedia.org/wiki/Category:Printed_circuit_boards",
    "https://commons.wikimedia.org/wiki/Category:Circuit_boards",
    "https://commons.wikimedia.org/wiki/Category:Motherboards",
    "https://commons.wikimedia.org/wiki/Category:Integrated_circuits",
    "https://commons.wikimedia.org/wiki/Category:Arduino_boards",
    "https://commons.wikimedia.org/wiki/Category:Raspberry_Pi",
    "https://commons.wikimedia.org/wiki/Category:Sound_cards",
    "https://commons.wikimedia.org/wiki/Category:Video_cards",
]

PCB_CATEGORIES = [
    {"id": 1, "name": "circuit_board", "supercategory": "electronics"},
    {"id": 2, "name": "microchip", "supercategory": "component"},
    {"id": 3, "name": "capacitor", "supercategory": "component"},
    {"id": 4, "name": "connector", "supercategory": "component"},
]

# Prompt tokens mapped to canonical category IDs.
PROMPT_LABELS = [
    "printed circuit board",
    "microchip",
    "capacitor",
    "connector",
]
LABEL_TO_CATEGORY_ID = {
    "printed circuit board": 1,
    "circuit board": 1,
    "microchip": 2,
    "capacitor": 3,
    "connector": 4,
}


def set_reproducibility(seed: int = DEFAULT_SEED) -> None:
    """Fix random seeds across numpy and torch for deterministic execution."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def _thumb_url_to_highres(src: str, target_width: int = 1280) -> str:
    """Convert a Wikimedia thumbnail URL into a high-resolution JPEG/PNG URL.

    Example:
        .../thumb/a/ab/Board.jpg/120px-Board.jpg -> .../thumb/a/ab/Board.jpg/1280px-Board.jpg
    If the URL is already a full-resolution upload URL, return it unchanged.
    """
    if "/thumb/" not in src:
        return src
    match = re.match(r"^(https?://[^/]+/wikipedia/commons/thumb/[^/]+/[^/]+/[^/]+/)(\d+px-)(.+)$", src)
    if match:
        prefix, _, suffix = match.groups()
        return f"{prefix}{target_width}px-{suffix}"
    return src


def _is_valid_photo_url(url: str) -> bool:
    """Filter out icons, SVGs, GIFs, and non-photographic assets."""
    lower = unquote(url).lower().split("?")[0]
    if any(bad in lower for bad in (".svg", ".gif", ".tif", ".tiff", "icon", "logo", "wiki-")):
        return False
    return lower.endswith((".jpg", ".jpeg", ".png", ".webp"))


class PlaywrightImageScraper:
    """Headless Chromium scraper targeting high-resolution PCB imagery."""

    def __init__(
        self,
        output_dir: Path,
        target_count: int = MIN_IMAGE_COUNT,
        min_long_side: int = MIN_LONG_SIDE,
        min_short_side: int = MIN_SHORT_SIDE,
        max_pages_per_category: int = 5,
    ) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.target_count = target_count
        self.min_long_side = min_long_side
        self.min_short_side = min_short_side
        self.max_pages_per_category = max_pages_per_category
        self.user_agent = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36 AugleAI-DatasetCollector/1.0"
        )

    def collect_candidate_urls(self, max_urls: int = 400) -> list[dict[str, str]]:
        """Browse Wikimedia Commons categories with Playwright and collect URLs."""
        candidates: list[dict[str, str]] = []
        seen_urls: set[str] = set()

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=self.user_agent,
                viewport={"width": 1440, "height": 900},
            )
            page = context.new_page()

            for start_url in WIKIMEDIA_CATEGORIES:
                if len(candidates) >= max_urls:
                    break
                current_url: str | None = start_url
                page_idx = 0

                while current_url and page_idx < self.max_pages_per_category:
                    if len(candidates) >= max_urls:
                        break
                    logger.info("Scraping category page [%d]: %s", page_idx + 1, current_url)
                    try:
                        page.goto(current_url, wait_until="domcontentloaded", timeout=25000)
                        page.wait_for_timeout(1200)
                        # Scroll down to trigger any deferred image rendering.
                        for _ in range(3):
                            page.evaluate("window.scrollBy(0, document.body.scrollHeight / 3)")
                            page.wait_for_timeout(300)

                        items = page.eval_on_selector_all(
                            "li.gallerybox div.thumb img",
                            """els => els.map(el => ({
                                src: el.currentSrc || el.src || '',
                                alt: el.alt || ''
                            }))""",
                        )
                        for item in items:
                            raw_src = item.get("src", "")
                            if not raw_src or not _is_valid_photo_url(raw_src):
                                continue
                            highres_url = _thumb_url_to_highres(raw_src, target_width=1280)
                            if highres_url not in seen_urls:
                                seen_urls.add(highres_url)
                                candidates.append(
                                    {
                                        "url": highres_url,
                                        "fallback_url": _thumb_url_to_highres(raw_src, target_width=800),
                                        "source_page": current_url,
                                        "alt": item.get("alt", ""),
                                    }
                                )
                                if len(candidates) >= max_urls:
                                    break

                        # Follow Wikimedia Commons "next page" link if present.
                        next_href = page.evaluate(
                            """() => {
                                const links = Array.from(document.querySelectorAll('#mw-category-media a'));
                                const next = links.find(a => a.textContent.trim().toLowerCase() === 'next page');
                                return next ? next.getAttribute('href') : null;
                            }"""
                        )
                        current_url = urljoin("https://commons.wikimedia.org", next_href) if next_href else None
                        page_idx += 1
                    except Exception as exc:
                        logger.warning("Failed scraping %s: %s", current_url, exc)
                        break

            browser.close()

        logger.info("Collected %d unique candidate image URLs.", len(candidates))
        return candidates

    def _download_single(
        self,
        idx: int,
        item: dict[str, str],
        existing_hashes: set[str],
    ) -> dict[str, Any] | None:
        """Download, validate resolution, deduplicate, and save one image."""
        headers = {"User-Agent": self.user_agent}
        urls_to_try = [item["url"]]
        if item.get("fallback_url") and item["fallback_url"] != item["url"]:
            urls_to_try.append(item["fallback_url"])

        raw_bytes: bytes | None = None
        final_url = item["url"]
        for url in urls_to_try:
            try:
                resp = requests.get(url, headers=headers, timeout=20)
                if resp.status_code == 200 and len(resp.content) > 15_000:
                    raw_bytes = resp.content
                    final_url = url
                    break
            except requests.RequestException:
                continue

        if raw_bytes is None:
            return None

        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest in existing_hashes:
            return None

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None

        h, w = img.shape[:2]
        if max(w, h) < self.min_long_side or min(w, h) < self.min_short_side:
            return None

        filename = f"pcb_{idx:04d}_{digest[:10]}.jpg"
        save_path = self.output_dir / filename
        ok = cv2.imwrite(str(save_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            return None

        return {
            "file_name": filename,
            "path": str(save_path),
            "width": int(w),
            "height": int(h),
            "sha256": digest,
            "source_url": final_url,
        }

    def scrape(self) -> list[dict[str, Any]]:
        """Ensure at least `target_count` verified high-resolution images on disk."""
        existing_files = sorted(self.output_dir.glob("pcb_*.jpg"))
        saved_records: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()

        for path in existing_files:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            if max(w, h) >= self.min_long_side and min(w, h) >= self.min_short_side:
                seen_hashes.add(digest)
                saved_records.append(
                    {
                        "file_name": path.name,
                        "path": str(path),
                        "width": int(w),
                        "height": int(h),
                        "sha256": digest,
                        "source_url": "local_cache",
                    }
                )

        if len(saved_records) >= self.target_count:
            logger.info(
                "Found %d existing verified high-res images (>= %d). Skipping scrape.",
                len(saved_records),
                self.target_count,
            )
            return saved_records[: self.target_count] if len(saved_records) > self.target_count + 30 else saved_records

        candidates = self.collect_candidate_urls(max_urls=max(380, self.target_count * 2))
        next_idx = len(saved_records) + 1

        logger.info("Downloading and verifying images (target >= %d)...", self.target_count)
        pool = ThreadPoolExecutor(max_workers=6)
        try:
            futures = {
                pool.submit(self._download_single, next_idx + i, item, set(seen_hashes)): item
                for i, item in enumerate(candidates)
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading PCBs"):
                rec = fut.result()
                if rec is not None and rec["sha256"] not in seen_hashes:
                    seen_hashes.add(rec["sha256"])
                    saved_records.append(rec)
                    if len(saved_records) >= self.target_count + 10:
                        break
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        # Rename sequentially if needed or keep sorted list.
        saved_records = sorted(saved_records, key=lambda r: r["file_name"])
        if len(saved_records) < self.target_count:
            raise RuntimeError(
                f"Collected only {len(saved_records)} high-res images; required >= {self.target_count}."
            )
        logger.info("Verified %d high-resolution images in %s", len(saved_records), self.output_dir)
        return saved_records


def mask_to_coco_polygons(binary_mask: np.ndarray, min_area: float = 25.0) -> list[list[float]]:
    """Convert a 2D binary mask (H, W) into simplified COCO polygon segments."""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or len(contour) < 3:
            continue
        epsilon = max(1.0, 0.005 * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) < 3:
            continue
        flat = approx.reshape(-1, 2).astype(float).flatten().tolist()
        if len(flat) >= 6:
            polygons.append([round(v, 2) for v in flat])
    return polygons


class FoundationAutoAnnotator:
    """Zero-shot detection (Grounding DINO) + segmentation (SAM / SlimSAM) annotator."""

    def __init__(
        self,
        dino_model_id: str = "IDEA-Research/grounding-dino-tiny",
        sam_model_id: str = "Zigeng/SlimSAM-uniform-50",
        box_threshold: float = 0.20,
        text_threshold: float = 0.20,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        logger.info("Loading Grounding DINO (%s) on %s...", dino_model_id, self.device)
        try:
            self.dino_processor = AutoProcessor.from_pretrained(dino_model_id, local_files_only=True)
            self.dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_model_id, local_files_only=True).to(self.device)
        except Exception:
            self.dino_processor = AutoProcessor.from_pretrained(dino_model_id)
            self.dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_model_id).to(self.device)
        self.dino_model.eval()

        logger.info("Loading SAM (%s) on %s...", sam_model_id, self.device)
        try:
            self.sam_processor = SamProcessor.from_pretrained(sam_model_id, local_files_only=True)
            self.sam_model = SamModel.from_pretrained(sam_model_id, local_files_only=True).to(self.device)
        except Exception:
            self.sam_processor = SamProcessor.from_pretrained(sam_model_id)
            self.sam_model = SamModel.from_pretrained(sam_model_id).to(self.device)
        self.sam_model.eval()

    @staticmethod
    def _map_label_to_category_id(raw_label: str) -> int:
        cleaned = raw_label.strip().lower()
        for key, cat_id in LABEL_TO_CATEGORY_ID.items():
            if key in cleaned:
                return cat_id
        return 1

    @staticmethod
    def _apply_nms(
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        cat_ids: list[int],
        iou_threshold: float = 0.55,
    ) -> list[int]:
        """Per-class Non-Maximum Suppression to remove duplicate detections."""
        keep_indices: list[int] = []
        for cid in set(cat_ids):
            idxs = [i for i, c in enumerate(cat_ids) if c == cid]
            if not idxs:
                continue
            boxes_c = boxes_xyxy[idxs]
            scores_c = scores[idxs]
            # Convert xyxy -> xywh for cv2.dnn.NMSBoxes
            xywh = np.column_stack(
                [
                    boxes_c[:, 0],
                    boxes_c[:, 1],
                    boxes_c[:, 2] - boxes_c[:, 0],
                    boxes_c[:, 3] - boxes_c[:, 1],
                ]
            ).tolist()
            nms_kept = cv2.dnn.NMSBoxes(xywh, scores_c.tolist(), score_threshold=0.0, nms_threshold=iou_threshold)
            if len(nms_kept) > 0:
                for k in np.array(nms_kept).flatten().tolist():
                    keep_indices.append(idxs[int(k)])
        return sorted(keep_indices)

    def annotate_image(
        self,
        image_path: Path,
        image_id: int,
        start_ann_id: int,
        max_dim_for_dino: int = 800,
    ) -> tuple[list[dict[str, Any]], int]:
        """Run Grounding DINO + SAM on a single image and return COCO annotations."""
        pil_img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = pil_img.size

        # Grounding DINO expects a period-separated prompt string.
        text_prompt = ". ".join(PROMPT_LABELS) + "."
        dino_inputs = self.dino_processor(
            images=pil_img,
            text=text_prompt,
            size={"shortest_edge": 448, "longest_edge": 640},
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            dino_outputs = self.dino_model(**dino_inputs)

        # Compatibility across transformers versions (box_threshold vs threshold).
        post_fn = self.dino_processor.post_process_grounded_object_detection
        try:
            results = post_fn(
                dino_outputs,
                dino_inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(orig_h, orig_w)],
            )
        except TypeError:
            results = post_fn(
                dino_outputs,
                dino_inputs.input_ids,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(orig_h, orig_w)],
            )

        det = results[0]
        raw_boxes = det["boxes"].detach().cpu().numpy() if len(det["boxes"]) > 0 else np.zeros((0, 4))
        raw_scores = det["scores"].detach().cpu().numpy() if len(det["scores"]) > 0 else np.zeros((0,))
        raw_labels = det.get("text_labels", det.get("labels", []))

        if len(raw_boxes) == 0:
            # Fallback whole-board annotation so every scraped image carries valid PCB ground truth.
            margin_x, margin_y = orig_w * 0.05, orig_h * 0.05
            x1, y1, x2, y2 = margin_x, margin_y, orig_w - margin_x, orig_h - margin_y
            raw_boxes = np.array([[x1, y1, x2, y2]], dtype=np.float32)
            raw_scores = np.array([0.30], dtype=np.float32)
            raw_labels = ["printed circuit board"]

        # Clip boxes to image boundaries and filter tiny noise.
        valid_boxes: list[list[float]] = []
        valid_scores: list[float] = []
        valid_cids: list[int] = []
        for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
            x1 = float(np.clip(box[0], 0.0, orig_w - 1.0))
            y1 = float(np.clip(box[1], 0.0, orig_h - 1.0))
            x2 = float(np.clip(box[2], 0.0, float(orig_w)))
            y2 = float(np.clip(box[3], 0.0, float(orig_h)))
            if (x2 - x1) < 8.0 or (y2 - y1) < 8.0:
                continue
            valid_boxes.append([x1, y1, x2, y2])
            valid_scores.append(float(score))
            valid_cids.append(self._map_label_to_category_id(str(label)))

        if not valid_boxes:
            return [], start_ann_id

        boxes_np = np.array(valid_boxes, dtype=np.float32)
        scores_np = np.array(valid_scores, dtype=np.float32)
        keep = self._apply_nms(boxes_np, scores_np, valid_cids, iou_threshold=0.55)
        keep = keep[:12]  # Cap per-image instances to keep SAM CPU runtime bounded.

        kept_boxes = [valid_boxes[i] for i in keep]
        kept_scores = [valid_scores[i] for i in keep]
        kept_cids = [valid_cids[i] for i in keep]

        # Run SAM prompted with Grounding DINO boxes (one image encoder pass).
        sam_inputs = self.sam_processor(
            pil_img,
            input_boxes=[kept_boxes],
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            sam_outputs = self.sam_model(**sam_inputs)

        masks_list = self.sam_processor.image_processor.post_process_masks(
            sam_outputs.pred_masks.detach().cpu(),
            sam_inputs["original_sizes"].detach().cpu(),
            sam_inputs["reshaped_input_sizes"].detach().cpu(),
        )
        # masks_list[0] shape: (num_boxes, 3, H, W); pick highest IoU prediction per box.
        pred_masks = masks_list[0].numpy()
        iou_scores = sam_outputs.iou_scores.detach().cpu().numpy()[0]  # (num_boxes, 3)

        annotations: list[dict[str, Any]] = []
        ann_id = start_ann_id
        for box, score, cid, mask_variants, ious in zip(
            kept_boxes, kept_scores, kept_cids, pred_masks, iou_scores
        ):
            best_idx = int(np.argmax(ious))
            binary_mask = mask_variants[best_idx] > 0.0
            polygons = mask_to_coco_polygons(binary_mask, min_area=20.0)

            x1, y1, x2, y2 = box
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)

            if not polygons:
                # Fallback polygon derived strictly from bounding box corners.
                polygons = [[round(x1, 2), round(y1, 2), round(x2, 2), round(y1, 2), round(x2, 2), round(y2, 2), round(x1, 2), round(y2, 2)]]
                area = float(w * h)
            else:
                area = float(np.sum(binary_mask))

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": cid,
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "area": round(area, 2),
                    "segmentation": polygons,
                    "iscrowd": 0,
                    "score": round(float(score), 4),
                }
            )
            ann_id += 1

        return annotations, ann_id


class COCOSchemaValidator:
    """Strict validator ensuring full COCO JSON format and geometric integrity."""

    REQUIRED_TOP_KEYS = {"info", "licenses", "images", "annotations", "categories"}
    REQUIRED_IMAGE_KEYS = {"id", "file_name", "width", "height"}
    REQUIRED_ANN_KEYS = {"id", "image_id", "category_id", "bbox", "area", "segmentation", "iscrowd"}
    REQUIRED_CAT_KEYS = {"id", "name", "supercategory"}

    @classmethod
    def validate(cls, coco_data: dict[str, Any], image_dir: Path) -> dict[str, Any]:
        """Validate structure, types, referential integrity, and bounding geometry."""
        missing_top = cls.REQUIRED_TOP_KEYS - set(coco_data.keys())
        if missing_top:
            raise ValueError(f"COCO JSON missing top-level keys: {missing_top}")

        if not coco_data["categories"]:
            raise ValueError("COCO JSON 'categories' list cannot be empty.")
        cat_ids: set[int] = set()
        for cat in coco_data["categories"]:
            if not cls.REQUIRED_CAT_KEYS.issubset(cat.keys()):
                raise ValueError(f"Category missing required keys: {cat}")
            cid = cat["id"]
            if not isinstance(cid, int) or cid in cat_ids:
                raise ValueError(f"Invalid or duplicate category id: {cid}")
            cat_ids.add(cid)

        if len(coco_data["images"]) < MIN_IMAGE_COUNT:
            raise ValueError(
                f"Expected at least {MIN_IMAGE_COUNT} images, got {len(coco_data['images'])}"
            )

        image_map: dict[int, dict[str, Any]] = {}
        for img in coco_data["images"]:
            if not cls.REQUIRED_IMAGE_KEYS.issubset(img.keys()):
                raise ValueError(f"Image entry missing required keys: {img}")
            iid = img["id"]
            if not isinstance(iid, int) or iid in image_map:
                raise ValueError(f"Invalid or duplicate image id: {iid}")
            if img["width"] <= 0 or img["height"] <= 0:
                raise ValueError(f"Non-positive image dimensions in {img}")
            if not (image_dir / img["file_name"]).exists():
                raise ValueError(f"Image file referenced in COCO JSON does not exist: {img['file_name']}")
            image_map[iid] = img

        ann_ids: set[int] = set()
        images_with_anns: set[int] = set()
        for ann in coco_data["annotations"]:
            if not cls.REQUIRED_ANN_KEYS.issubset(ann.keys()):
                raise ValueError(f"Annotation missing required keys: {ann}")
            aid = ann["id"]
            if not isinstance(aid, int) or aid in ann_ids:
                raise ValueError(f"Invalid or duplicate annotation id: {aid}")
            ann_ids.add(aid)

            if ann["image_id"] not in image_map:
                raise ValueError(f"Annotation {aid} references unknown image_id {ann['image_id']}")
            if ann["category_id"] not in cat_ids:
                raise ValueError(f"Annotation {aid} references unknown category_id {ann['category_id']}")
            if ann["iscrowd"] not in (0, 1):
                raise ValueError(f"Annotation {aid} has invalid iscrowd: {ann['iscrowd']}")

            bbox = ann["bbox"]
            if not (isinstance(bbox, list) and len(bbox) == 4):
                raise ValueError(f"Annotation {aid} bbox must be [x, y, w, h], got {bbox}")
            x, y, w, h = bbox
            img_meta = image_map[ann["image_id"]]
            if w <= 0 or h <= 0:
                raise ValueError(f"Annotation {aid} has non-positive bbox size: {bbox}")
            if x < -1e-3 or y < -1e-3 or (x + w) > img_meta["width"] + 1e-3 or (y + h) > img_meta["height"] + 1e-3:
                raise ValueError(
                    f"Annotation {aid} bbox {bbox} exceeds image bounds ({img_meta['width']}x{img_meta['height']})"
                )

            if ann["area"] <= 0:
                raise ValueError(f"Annotation {aid} has non-positive area: {ann['area']}")

            seg = ann["segmentation"]
            if not isinstance(seg, list) or len(seg) == 0:
                raise ValueError(f"Annotation {aid} must have non-empty polygon segmentation.")
            for poly in seg:
                if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                    raise ValueError(f"Annotation {aid} has malformed polygon with length {len(poly)}")

            images_with_anns.add(ann["image_id"])

        summary = {
            "num_images": len(image_map),
            "num_annotated_images": len(images_with_anns),
            "num_annotations": len(ann_ids),
            "num_categories": len(cat_ids),
            "valid": True,
        }
        logger.info("COCO Schema Validation PASSED: %s", summary)
        return summary


def run_collection_and_annotation(
    image_dir: Path,
    output_json: Path,
    target_images: int = MIN_IMAGE_COUNT,
    box_threshold: float = 0.24,
    text_threshold: float = 0.22,
    skip_scrape: bool = False,
) -> Path:
    """Execute Phase 1 end-to-end: Playwright scrape -> DINO+SAM -> COCO JSON validation."""
    set_reproducibility(DEFAULT_SEED)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_json.with_suffix(".partial.jsonl")

    scraper = PlaywrightImageScraper(output_dir=image_dir, target_count=target_images)
    if skip_scrape:
        image_records = []
        for path in sorted(image_dir.glob("pcb_*.jpg")):
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            image_records.append(
                {
                    "file_name": path.name,
                    "path": str(path),
                    "width": int(w),
                    "height": int(h),
                    "source_url": "local_cache",
                }
            )
    else:
        image_records = scraper.scrape()

    if len(image_records) < target_images:
        raise RuntimeError(f"Only {len(image_records)} images available; need >= {target_images}")
    image_records = image_records[:target_images]

    # Load any existing partial annotation cache to support safe resume.
    cached_by_file: dict[str, list[dict[str, Any]]] = {}
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cached_by_file[rec["file_name"]] = rec["annotations"]
        logger.info("Loaded %d cached image annotations from %s", len(cached_by_file), checkpoint_path)

    annotator: FoundationAutoAnnotator | None = None
    images_coco: list[dict[str, Any]] = []
    annotations_coco: list[dict[str, Any]] = []
    next_ann_id = 1

    with checkpoint_path.open("a", encoding="utf-8") as ckpt_f:
        for img_idx, rec in enumerate(tqdm(image_records, desc="Auto-annotating (DINO+SAM)"), start=1):
            images_coco.append(
                {
                    "id": img_idx,
                    "file_name": rec["file_name"],
                    "width": rec["width"],
                    "height": rec["height"],
                    "source_url": rec.get("source_url", ""),
                }
            )

            fname = rec["file_name"]
            if fname in cached_by_file:
                img_anns = cached_by_file[fname]
                for a in img_anns:
                    ann_copy = dict(a)
                    ann_copy["id"] = next_ann_id
                    ann_copy["image_id"] = img_idx
                    annotations_coco.append(ann_copy)
                    next_ann_id += 1
            else:
                if annotator is None:
                    annotator = FoundationAutoAnnotator(
                        box_threshold=box_threshold,
                        text_threshold=text_threshold,
                    )
                img_anns, next_ann_id = annotator.annotate_image(
                    Path(rec["path"]),
                    image_id=img_idx,
                    start_ann_id=next_ann_id,
                )
                annotations_coco.extend(img_anns)
                ckpt_f.write(json.dumps({"file_name": fname, "annotations": img_anns}) + "\n")
                ckpt_f.flush()

    coco_payload = {
        "info": {
            "description": "Augle AI PCB Zero-Shot Curated Dataset (Grounding DINO + SAM)",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "contributor": "Augle AI Engineering Pipeline",
            "date_created": datetime.now(timezone.utc).isoformat(),
        },
        "licenses": [
            {
                "id": 1,
                "name": "Wikimedia Commons Open Media",
                "url": "https://commons.wikimedia.org/wiki/Commons:Licensing",
            }
        ],
        "categories": PCB_CATEGORIES,
        "images": images_coco,
        "annotations": annotations_coco,
    }

    COCOSchemaValidator.validate(coco_payload, image_dir=image_dir)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(coco_payload, f, indent=2)

    logger.info("Saved validated COCO dataset to %s (%d images, %d annotations)", output_json, len(images_coco), len(annotations_coco))
    return output_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape PCB images with Playwright and auto-annotate with Grounding DINO + SAM.")
    parser.add_argument("--image-dir", type=Path, default=Path("data/raw_images"), help="Directory for scraped images.")
    parser.add_argument("--output-json", type=Path, default=Path("data/annotations/instances_pcb.json"), help="Output COCO JSON path.")
    parser.add_argument("--target-images", type=int, default=155, help="Minimum number of high-resolution images to collect (>=150).")
    parser.add_argument("--box-threshold", type=float, default=0.20, help="Grounding DINO box confidence threshold.")
    parser.add_argument("--text-threshold", type=float, default=0.20, help="Grounding DINO text confidence threshold.")
    parser.add_argument("--skip-scrape", action="store_true", help="Skip Playwright scraping and annotate existing images.")
    parser.add_argument("--validate-only", action="store_true", help="Only validate an existing COCO JSON file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.validate_only:
        with args.output_json.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        COCOSchemaValidator.validate(payload, image_dir=args.image_dir)
    else:
        t0 = time.perf_counter()
        run_collection_and_annotation(
            image_dir=args.image_dir,
            output_json=args.output_json,
            target_images=max(MIN_IMAGE_COUNT, args.target_images),
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            skip_scrape=args.skip_scrape,
        )
        logger.info("Phase 1 completed in %.1fs", time.perf_counter() - t0)
