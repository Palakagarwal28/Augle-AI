"""Phase 3: Agentic RAG Data Auditor with vector retrieval and Python tool calling.

Ingests the Phase 1 COCO JSON annotation file and Phase 2 training metrics log,
chunks and embeds documents into a local dense vector store (all-MiniLM-L6-v2),
and exposes an LLM-driven audit agent equipped with custom Python tools to
inspect bounding box area anomalies, class imbalance, and training health.

Supports OpenAI API, Groq API, or local open-weights HuggingFace tool-calling
inference (Qwen/Qwen2.5-1.5B-Instruct) with automatic backend detection.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("llm_auditor")

EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_LLM_ID = "Qwen/Qwen2.5-0.5B-Instruct"


class DocumentChunker:
    """Builds structured semantic chunks from COCO JSON and training metrics logs."""

    @staticmethod
    def build_chunks(coco_json_path: Path, metrics_json_path: Path) -> list[dict[str, Any]]:
        with coco_json_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        cat_map = {c["id"]: c["name"] for c in coco["categories"]}
        img_map = {img["id"]: img for img in coco["images"]}
        anns_by_img: dict[int, list[dict[str, Any]]] = {iid: [] for iid in img_map}
        anns_by_cat: dict[int, list[dict[str, Any]]] = {cid: [] for cid in cat_map}

        for ann in coco["annotations"]:
            anns_by_img.setdefault(ann["image_id"], []).append(ann)
            anns_by_cat.setdefault(ann["category_id"], []).append(ann)

        chunks: list[dict[str, Any]] = []

        # 1. Global dataset overview chunk
        widths = [img["width"] for img in coco["images"]]
        heights = [img["height"] for img in coco["images"]]
        counts_per_img = [len(anns_by_img[iid]) for iid in img_map]
        chunks.append(
            {
                "id": "dataset_overview",
                "source": str(coco_json_path),
                "type": "overview",
                "text": (
                    f"Dataset Overview: {len(coco['images'])} PCB images, "
                    f"{len(coco['annotations'])} total annotations across {len(cat_map)} categories "
                    f"({', '.join(cat_map.values())}). "
                    f"Image width range {min(widths)}-{max(widths)}px (median {int(np.median(widths))}px), "
                    f"height range {min(heights)}-{max(heights)}px (median {int(np.median(heights))}px). "
                    f"Annotations per image: min={min(counts_per_img)}, mean={np.mean(counts_per_img):.2f}, "
                    f"max={max(counts_per_img)}."
                ),
            }
        )

        # 2. Per-category statistical summary chunks
        total_anns = max(1, len(coco["annotations"]))
        for cid, cname in cat_map.items():
            cat_anns = anns_by_cat.get(cid, [])
            if cat_anns:
                areas = [float(a["bbox"][2] * a["bbox"][3]) for a in cat_anns]
                rel_areas = [
                    float(a["bbox"][2] * a["bbox"][3])
                    / max(1.0, float(img_map[a["image_id"]]["width"] * img_map[a["image_id"]]["height"]))
                    for a in cat_anns
                ]
                text = (
                    f"Category '{cname}' (id={cid}): {len(cat_anns)} instances "
                    f"({100.0 * len(cat_anns) / total_anns:.1f}% of dataset). "
                    f"BBox pixel area min={min(areas):.1f}, median={np.median(areas):.1f}, "
                    f"max={max(areas):.1f}. Relative image area mean={100.0 * np.mean(rel_areas):.2f}%."
                )
            else:
                text = f"Category '{cname}' (id={cid}): 0 instances (0.0% of dataset)."
            chunks.append(
                {
                    "id": f"category_{cname}",
                    "source": str(coco_json_path),
                    "type": "category_summary",
                    "category": cname,
                    "text": text,
                }
            )

        # 3. Per-image annotation detail chunks (for granular RAG grounding)
        for iid, img in sorted(img_map.items()):
            img_anns = anns_by_img.get(iid, [])
            img_area = max(1, img["width"] * img["height"])
            obj_parts: list[str] = []
            for a in img_anns:
                bx, by, bw, bh = a["bbox"]
                b_area = bw * bh
                rel_pct = 100.0 * b_area / img_area
                cname = cat_map.get(a["category_id"], str(a["category_id"]))
                obj_parts.append(
                    f"ann#{a['id']} {cname} bbox=[{bx:.0f},{by:.0f},{bw:.0f},{bh:.0f}] "
                    f"area={b_area:.0f}px ({rel_pct:.2f}%)"
                )
            chunks.append(
                {
                    "id": f"image_{iid}",
                    "source": str(coco_json_path),
                    "type": "image_annotations",
                    "image_id": iid,
                    "file_name": img["file_name"],
                    "text": (
                        f"Image id={iid} file={img['file_name']} resolution={img['width']}x{img['height']} "
                        f"has {len(img_anns)} objects: " + ("; ".join(obj_parts) if obj_parts else "none")
                    ),
                }
            )

        # 4. Training metrics chunks
        if metrics_json_path.exists():
            with metrics_json_path.open("r", encoding="utf-8") as f:
                metrics = json.load(f)
            chunks.append(
                {
                    "id": "training_overview",
                    "source": str(metrics_json_path),
                    "type": "training_overview",
                    "text": (
                        f"Training Summary: model={metrics.get('model_name')} "
                        f"params={metrics.get('trainable_parameters')} device={metrics.get('device')} "
                        f"train_samples={metrics.get('train_samples')} val_samples={metrics.get('val_samples')} "
                        f"best_epoch={metrics.get('best_epoch')} best_val_loss={metrics.get('best_val_loss')} "
                        f"early_stopped={metrics.get('early_stopped')}."
                    ),
                }
            )
            for ep in metrics.get("epochs", []):
                tr = ep["train"]
                va = ep["val"]
                chunks.append(
                    {
                        "id": f"training_epoch_{ep['epoch']}",
                        "source": str(metrics_json_path),
                        "type": "training_epoch",
                        "epoch": ep["epoch"],
                        "text": (
                            f"Epoch {ep['epoch']}: lr={ep['lr']}, grad_norm={ep['grad_norm']}, "
                            f"train_loss={tr['total']} (seg={tr['seg']}, bbox={tr['bbox']}, cls={tr['cls']}), "
                            f"val_loss={va['total']} (seg={va['seg']}, bbox={va['bbox']}, cls={va['cls']}), "
                            f"val_fg_IoU={va['fg_iou']}, val_bbox_IoU={va['bbox_iou']}, "
                            f"val_cls_acc={va['cls_acc']}, is_best={ep['is_best']}."
                        ),
                    }
                )

        return chunks


class LocalVectorStore:
    """Dense cosine-similarity vector store backed by all-MiniLM-L6-v2 embeddings."""

    def __init__(self, store_dir: Path = Path("data/vector_store"), embed_model_id: str = EMBED_MODEL_ID) -> None:
        self.store_dir = store_dir
        self.embed_model_id = embed_model_id
        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None
        self._tokenizer: Any = None
        self._model: Any = None

    def _load_embedder(self) -> None:
        if self._model is None:
            logger.info("Loading embedding model %s...", self.embed_model_id)
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.embed_model_id, local_files_only=True)
                self._model = AutoModel.from_pretrained(self.embed_model_id, local_files_only=True)
            except Exception:
                self._tokenizer = AutoTokenizer.from_pretrained(self.embed_model_id)
                self._model = AutoModel.from_pretrained(self.embed_model_id)
            self._model.eval()

    def _encode_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        self._load_embedder()
        all_vecs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = self._tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
                outputs = self._model(**encoded)
                mask = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                pooled = torch.sum(outputs.last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
                normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_vecs.append(normed.cpu().numpy().astype(np.float32))
        return np.vstack(all_vecs)

    def build_or_load(self, coco_json_path: Path, metrics_json_path: Path, force_rebuild: bool = False) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = self.store_dir / "chunks.json"
        emb_path = self.store_dir / "embeddings.npy"
        meta_path = self.store_dir / "meta.json"

        src_sig = {
            "coco_mtime": coco_json_path.stat().st_mtime if coco_json_path.exists() else 0.0,
            "metrics_mtime": metrics_json_path.stat().st_mtime if metrics_json_path.exists() else 0.0,
            "embed_model": self.embed_model_id,
        }

        if not force_rebuild and chunks_path.exists() and emb_path.exists() and meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                saved_sig = json.load(f)
            if saved_sig == src_sig:
                with chunks_path.open("r", encoding="utf-8") as f:
                    self.chunks = json.load(f)
                self.embeddings = np.load(emb_path)
                logger.info("Loaded persisted vector store (%d chunks) from %s", len(self.chunks), self.store_dir)
                return

        self.chunks = DocumentChunker.build_chunks(coco_json_path, metrics_json_path)
        texts = [c["text"] for c in self.chunks]
        self.embeddings = self._encode_texts(texts)

        with chunks_path.open("w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2)
        np.save(emb_path, self.embeddings)
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(src_sig, f, indent=2)
        logger.info("Built and persisted vector store (%d chunks, dim=%d).", len(self.chunks), self.embeddings.shape[1])

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if self.embeddings is None or not self.chunks:
            raise RuntimeError("Vector store not initialized. Call build_or_load() first.")
        q_vec = self._encode_texts([query])[0]
        scores = self.embeddings @ q_vec
        top_indices = np.argsort(-scores)[:top_k]
        results: list[dict[str, Any]] = []
        for idx in top_indices:
            chunk = dict(self.chunks[int(idx)])
            chunk["score"] = round(float(scores[int(idx)]), 4)
            results.append(chunk)
        return results


class COCODatasetTools:
    """Custom Python tools exposing exact COCO JSON & training metrics calculations."""

    def __init__(self, coco_json_path: Path, metrics_json_path: Path) -> None:
        self.coco_json_path = Path(coco_json_path)
        self.metrics_json_path = Path(metrics_json_path)

    def compute_bbox_area_audit(
        self,
        min_area_px: float = 2500.0,
        min_relative_area_pct: float = 0.5,
        max_relative_area_pct: float = 95.0,
        category_name: str | None = None,
    ) -> dict[str, Any]:
        """Parse COCO JSON to compute bounding box area stats and flag anomalies."""
        with self.coco_json_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        cat_map = {c["id"]: c["name"] for c in coco["categories"]}
        img_map = {img["id"]: img for img in coco["images"]}

        records: list[dict[str, Any]] = []
        small_anomalies: list[dict[str, Any]] = []
        oversized_anomalies: list[dict[str, Any]] = []
        extreme_aspect_anomalies: list[dict[str, Any]] = []

        for ann in coco["annotations"]:
            cname = cat_map.get(ann["category_id"], "unknown")
            if category_name and cname.lower() != category_name.lower():
                continue
            img = img_map[ann["image_id"]]
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            bbox_area = bw * bh
            img_area = max(1.0, float(img["width"] * img["height"]))
            rel_pct = 100.0 * bbox_area / img_area
            aspect = bw / max(1e-6, bh)

            entry = {
                "annotation_id": ann["id"],
                "image_id": ann["image_id"],
                "file_name": img["file_name"],
                "category": cname,
                "bbox": [round(bx, 1), round(by, 1), round(bw, 1), round(bh, 1)],
                "bbox_area_px": round(bbox_area, 1),
                "mask_area_px": round(float(ann.get("area", bbox_area)), 1),
                "relative_area_pct": round(rel_pct, 3),
                "aspect_ratio": round(aspect, 2),
            }
            records.append(entry)

            if bbox_area < min_area_px or rel_pct < min_relative_area_pct:
                small_anomalies.append(entry)
            if rel_pct > max_relative_area_pct:
                oversized_anomalies.append(entry)
            if aspect > 8.0 or aspect < 0.125:
                extreme_aspect_anomalies.append(entry)

        if not records:
            return {"count": 0, "message": "No matching annotations found."}

        areas = np.array([r["bbox_area_px"] for r in records], dtype=np.float64)
        rels = np.array([r["relative_area_pct"] for r in records], dtype=np.float64)
        small_sorted = sorted(small_anomalies, key=lambda r: r["relative_area_pct"])
        oversized_sorted = sorted(oversized_anomalies, key=lambda r: -r["relative_area_pct"])

        return {
            "total_inspected_annotations": len(records),
            "category_filter": category_name or "ALL",
            "thresholds": {
                "min_area_px": min_area_px,
                "min_relative_area_pct": min_relative_area_pct,
                "max_relative_area_pct": max_relative_area_pct,
            },
            "bbox_area_px_stats": {
                "min": round(float(np.min(areas)), 1),
                "p5": round(float(np.percentile(areas, 5)), 1),
                "p25": round(float(np.percentile(areas, 25)), 1),
                "median": round(float(np.median(areas)), 1),
                "p75": round(float(np.percentile(areas, 75)), 1),
                "p95": round(float(np.percentile(areas, 95)), 1),
                "max": round(float(np.max(areas)), 1),
            },
            "relative_area_pct_median": round(float(np.median(rels)), 3),
            "suspiciously_small_count": len(small_sorted),
            "smallest_anomalies_top8": small_sorted[:8],
            "oversized_count": len(oversized_sorted),
            "oversized_examples_top5": oversized_sorted[:5],
            "extreme_aspect_ratio_count": len(extreme_aspect_anomalies),
            "extreme_aspect_examples_top5": extreme_aspect_anomalies[:5],
        }

    def compute_class_imbalance_report(self) -> dict[str, Any]:
        """Parse COCO JSON to quantify class counts, shares, imbalance ratio, and box sizes."""
        with self.coco_json_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        cat_map = {c["id"]: c["name"] for c in coco["categories"]}
        img_map = {img["id"]: img for img in coco["images"]}
        grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in cat_map.values()}
        images_per_class: dict[str, set[int]] = {name: set() for name in cat_map.values()}

        for ann in coco["annotations"]:
            cname = cat_map.get(ann["category_id"], "unknown")
            grouped.setdefault(cname, []).append(ann)
            images_per_class.setdefault(cname, set()).add(ann["image_id"])

        total = max(1, len(coco["annotations"]))
        num_images = max(1, len(coco["images"]))
        per_class: list[dict[str, Any]] = []
        counts: list[int] = []

        for cname, anns in grouped.items():
            cnt = len(anns)
            counts.append(cnt)
            if cnt > 0:
                areas = [float(a["bbox"][2] * a["bbox"][3]) for a in anns]
                rels = [
                    100.0 * float(a["bbox"][2] * a["bbox"][3]) / max(1.0, float(img_map[a["image_id"]]["width"] * img_map[a["image_id"]]["height"]))
                    for a in anns
                ]
                mean_area = round(float(np.mean(areas)), 1)
                median_rel = round(float(np.median(rels)), 2)
            else:
                mean_area = 0.0
                median_rel = 0.0
            per_class.append(
                {
                    "category": cname,
                    "instance_count": cnt,
                    "share_pct": round(100.0 * cnt / total, 2),
                    "image_coverage_pct": round(100.0 * len(images_per_class[cname]) / num_images, 2),
                    "mean_bbox_area_px": mean_area,
                    "median_relative_area_pct": median_rel,
                }
            )

        non_zero = [c for c in counts if c > 0]
        max_c = max(counts) if counts else 0
        min_nonzero = min(non_zero) if non_zero else 0
        imbalance_ratio = round(float(max_c) / float(min_nonzero), 2) if min_nonzero > 0 else float("inf")

        return {
            "total_images": len(coco["images"]),
            "total_annotations": len(coco["annotations"]),
            "num_categories": len(cat_map),
            "imbalance_ratio_max_to_min_nonzero": imbalance_ratio,
            "has_zero_count_classes": any(c == 0 for c in counts),
            "severity": "HIGH" if imbalance_ratio >= 5.0 or any(c == 0 for c in counts) else ("MODERATE" if imbalance_ratio >= 2.5 else "LOW"),
            "per_class_breakdown": sorted(per_class, key=lambda x: -x["instance_count"]),
        }

    def analyze_training_health(self) -> dict[str, Any]:
        """Inspect Phase 2 training logs for convergence, overfitting, and gradient stability."""
        if not self.metrics_json_path.exists():
            return {"error": f"Training metrics file not found at {self.metrics_json_path}"}
        with self.metrics_json_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

        epochs = metrics.get("epochs", [])
        if not epochs:
            return {"error": "No epoch entries found in training metrics log."}

        first = epochs[0]
        last = epochs[-1]
        best = min(epochs, key=lambda e: e["val"]["total"])
        gen_gap = round(float(last["val"]["total"] - last["train"]["total"]), 4)
        max_grad = max(float(e["grad_norm"]) for e in epochs)

        return {
            "model_name": metrics.get("model_name"),
            "trainable_parameters": metrics.get("trainable_parameters"),
            "epochs_completed": len(epochs),
            "best_epoch": metrics.get("best_epoch"),
            "early_stopped": metrics.get("early_stopped"),
            "initial_train_loss": first["train"]["total"],
            "final_train_loss": last["train"]["total"],
            "initial_val_loss": first["val"]["total"],
            "best_val_loss": best["val"]["total"],
            "final_val_loss": last["val"]["total"],
            "generalization_gap_val_minus_train": gen_gap,
            "best_val_metrics": best["val"],
            "max_gradient_norm": round(max_grad, 4),
        }


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "compute_bbox_area_audit",
            "description": (
                "Parse the COCO JSON annotation file to compute bounding box area statistics "
                "and detect suspiciously small bounding boxes, oversized boxes, or extreme aspect ratios."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "min_area_px": {
                        "type": "number",
                        "description": "Minimum pixel area threshold below which boxes are flagged as suspiciously small (default 2500.0).",
                    },
                    "min_relative_area_pct": {
                        "type": "number",
                        "description": "Minimum percentage of total image area below which boxes are flagged (default 0.5).",
                    },
                    "max_relative_area_pct": {
                        "type": "number",
                        "description": "Maximum percentage of total image area above which boxes are flagged as oversized (default 95.0).",
                    },
                    "category_name": {
                        "type": "string",
                        "description": "Optional category name filter (e.g., 'microchip', 'capacitor', 'connector', 'circuit_board').",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_class_imbalance_report",
            "description": (
                "Parse the COCO JSON annotation file to compute per-category instance counts, "
                "percentage shares, imbalance ratio, image coverage, and mean bounding box areas."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_training_health",
            "description": (
                "Inspect the PyTorch training metrics JSON log for loss convergence, "
                "train-validation generalization gap, mIoU/bbox-IoU/classification accuracy, and gradient norms."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]


class LocalToolCallingLLM:
    """Local HuggingFace LLM wrapper supporting native Qwen2.5 tool-calling templates."""

    def __init__(self, model_id: str = LOCAL_LLM_ID) -> None:
        self.model_id = model_id
        logger.info("Loading local tool-calling LLM (%s) on CPU...", model_id)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.model.eval()

    @staticmethod
    def _parse_tool_calls(text: str) -> list[dict[str, Any]]:
        """Extract <tool_call>{...}</tool_call> or JSON tool-call blocks emitted by Qwen2.5."""
        calls: list[dict[str, Any]] = []
        pattern = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
        matches = pattern.findall(text)
        if not matches:
            fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
            matches = fenced
        for idx, raw_json in enumerate(matches):
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict) and "name" in parsed:
                    raw_args = parsed.get("arguments", {}) or {}
                    if isinstance(raw_args, str):
                        try:
                            raw_args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            raw_args = {}
                    if not isinstance(raw_args, dict):
                        raw_args = {}
                    calls.append(
                        {
                            "id": f"local_call_{idx}",
                            "name": parsed["name"],
                            "arguments": raw_args,
                        }
                    )
            except json.JSONDecodeError:
                continue
        return calls

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if tools:
            template_kwargs["tools"] = tools
        prompt_text = self.tokenizer.apply_chat_template(messages, **template_kwargs)
        inputs = self.tokenizer([prompt_text], return_tensors="pt")
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = generated_ids[0][inputs["input_ids"].shape[1] :]
        reply = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        tool_calls = self._parse_tool_calls(reply) if tools else []
        clean_content = re.sub(r"<tool_call>.*?</tool_call>", "", reply, flags=re.DOTALL).strip()
        return {"content": clean_content, "tool_calls": tool_calls, "raw_reply": reply}


class APIToolCallingLLM:
    """OpenAI / Groq compatible tool-calling chat client."""

    GROQ_PREFERRED_MODELS = (
        "llama-3.3-70b-versatile",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "llama-3.1-8b-instant",
        "qwen/qwen3-32b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    )

    def __init__(self, provider: str, model: str | None = None) -> None:
        self.provider = provider
        if provider == "openai":
            from openai import OpenAI

            self.client = OpenAI()
            self.model = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        elif provider == "gemini":
            from openai import OpenAI

            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY for Google AI Studio.")
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            )
            self.model = model or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
        elif provider == "groq":
            from groq import Groq

            self.client = Groq()
            self.model = model or os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile"
        else:
            raise ValueError(f"Unsupported API provider: {provider}")

    def _pick_available_groq_model(self) -> str | None:
        """Query Groq /models and select the best available chat/tool-calling model."""
        models = [m.id for m in self.client.models.list().data]
        excluded = ("whisper", "tts", "playai", "guard", "safeguard", "orpheus")
        candidates = [mid for mid in models if not any(tag in mid.lower() for tag in excluded)]
        for preferred in self.GROQ_PREFERRED_MODELS:
            if preferred in candidates and preferred != self.model:
                return preferred
        for mid in candidates:
            if mid != self.model:
                return mid
        return None

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            err_str = str(exc).lower()
            if self.provider == "groq" and ("model_not_found" in err_str or "does not exist" in err_str or "404" in err_str):
                fallback = self._pick_available_groq_model()
                if fallback:
                    logger.warning("Groq model '%s' unavailable; switching to '%s'.", self.model, fallback)
                    self.model = fallback
                    kwargs["model"] = fallback
                    resp = self.client.chat.completions.create(**kwargs)
                else:
                    raise
            else:
                raise

        msg = resp.choices[0].message
        tool_calls: list[dict[str, Any]] = []
        if getattr(msg, "tool_calls", None):
            for idx, tc in enumerate(msg.tool_calls):
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                tool_calls.append({"id": tc.id or f"{self.provider}_call_{idx}", "name": tc.function.name, "arguments": args})
        return {"content": msg.content or "", "tool_calls": tool_calls}


def load_dotenv_file(env_path: Path = Path(".env")) -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def select_llm_backend(requested: str = "auto") -> tuple[str, Any]:
    """Select working LLM backend (Gemini -> OpenAI -> Groq -> Local Qwen2.5)."""
    load_dotenv_file()
    if requested == "gemini":
        return "gemini", APIToolCallingLLM("gemini")
    if requested == "openai":
        return "openai", APIToolCallingLLM("openai")
    if requested == "groq":
        return "groq", APIToolCallingLLM("groq")
    if requested == "local":
        return "local", LocalToolCallingLLM()

    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        try:
            client = APIToolCallingLLM("gemini")
            client.client.models.list()
            return "gemini", client
        except Exception as exc:
            logger.warning("GEMINI_API_KEY check failed (%s); checking fallback.", exc)

    if os.getenv("OPENAI_API_KEY"):
        try:
            client = APIToolCallingLLM("openai")
            client.client.models.list()
            return "openai", client
        except Exception as exc:
            logger.warning("OPENAI_API_KEY check failed (%s); checking fallback.", exc)

    if os.getenv("GROQ_API_KEY"):
        try:
            client = APIToolCallingLLM("groq")
            client.client.models.list()
            return "groq", client
        except Exception as exc:
            logger.warning("GROQ_API_KEY check failed (%s); falling back to local Qwen2.5.", exc)

    return "local", LocalToolCallingLLM()


class AgenticDataAuditor:
    """Combines vector RAG retrieval over COCO/metrics logs with tool-calling execution."""

    def __init__(
        self,
        coco_json_path: Path,
        metrics_json_path: Path,
        vector_store: LocalVectorStore,
        llm_backend: Any,
        backend_name: str,
    ) -> None:
        self.vector_store = vector_store
        self.llm = llm_backend
        self.backend_name = backend_name
        self.tools = COCODatasetTools(coco_json_path, metrics_json_path)
        self.tool_dispatch: dict[str, Callable[..., dict[str, Any]]] = {
            "compute_bbox_area_audit": self.tools.compute_bbox_area_audit,
            "compute_class_imbalance_report": self.tools.compute_class_imbalance_report,
            "analyze_training_health": self.tools.analyze_training_health,
        }

    def query(self, user_question: str, top_k: int = 5, max_tool_rounds: int = 4) -> dict[str, Any]:
        """Run RAG retrieval followed by multi-turn LLM tool calling and synthesis."""
        retrieved = self.vector_store.retrieve(user_question, top_k=top_k)
        rag_context = "\n".join(
            f"- [{c['id']} | score={c['score']}]: {c['text']}" for c in retrieved
        )

        system_prompt = (
            "You are an expert ML Data & Vision Pipeline Auditor for Augle AI. "
            "You have access to retrieved vector-store chunks from the COCO annotation JSON "
            "and training metrics log, PLUS exact Python analysis tools. "
            "Whenever the user asks about bounding box areas, small/large box anomalies, "
            "class distribution/imbalance, or training convergence metrics, ALWAYS call the "
            "appropriate Python tool(s) first to compute exact numbers before answering. "
            "Cite concrete numbers, annotation IDs, filenames, and retrieved evidence."
        )
        user_prompt = (
            f"Retrieved Vector Store Context:\n{rag_context}\n\n"
            f"User Audit Query: {user_question}"
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        executed_tools: list[dict[str, Any]] = []
        seen_calls: set[tuple[str, str]] = set()

        for _ in range(max_tool_rounds):
            response = self.llm.chat(messages, tools=TOOL_SCHEMAS)
            tool_calls = response.get("tool_calls", [])
            if not tool_calls:
                return {
                    "backend": self.backend_name,
                    "query": user_question,
                    "retrieved_chunks": retrieved,
                    "tool_calls": executed_tools,
                    "answer": response["content"],
                }

            novel_calls: list[dict[str, Any]] = []
            for tc in tool_calls:
                fn_args = tc.get("arguments", {})
                if isinstance(fn_args, str):
                    try:
                        fn_args = json.loads(fn_args)
                    except json.JSONDecodeError:
                        fn_args = {}
                if not isinstance(fn_args, dict):
                    fn_args = {}
                tc["arguments"] = fn_args
                sig = (tc["name"], json.dumps(fn_args, sort_keys=True))
                if sig not in seen_calls:
                    seen_calls.add(sig)
                    novel_calls.append(tc)

            if not novel_calls:
                break

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.get("content", "") or "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"]),
                        },
                    }
                    for tc in novel_calls
                ],
            }
            messages.append(assistant_msg)

            for tc in novel_calls:
                fn_name = tc["name"]
                fn_args = tc["arguments"]
                fn = self.tool_dispatch.get(fn_name)
                if fn is None:
                    result: dict[str, Any] = {"error": f"Unknown tool '{fn_name}'"}
                else:
                    try:
                        result = fn(**fn_args)
                    except Exception as exc:
                        result = {"error": str(exc)}

                executed_tools.append(
                    {"name": fn_name, "arguments": fn_args, "output": result}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": json.dumps(result),
                    }
                )

        # Final synthesis turn without tools
        messages.append(
            {
                "role": "user",
                "content": "Summarize the exact findings from the tool outputs above directly in plain prose and bullet points without calling any more tools.",
            }
        )
        final_resp = self.llm.chat(messages, tools=[])
        return {
            "backend": self.backend_name,
            "query": user_question,
            "retrieved_chunks": retrieved,
            "tool_calls": executed_tools,
            "answer": final_resp.get("content", ""),
        }


DEMO_QUERIES = [
    (
        "Scenario 1 - Bounding Box Area & Small-Object Anomaly Audit",
        "Inspect the COCO annotations for suspiciously small bounding boxes (below 2500 px^2 or 0.5% of image area) and summarize the area distribution with concrete annotation IDs and filenames.",
    ),
    (
        "Scenario 2 - Class Imbalance & Representation Audit",
        "Analyze class distribution and class imbalance across all categories in the PCB dataset, and explain how it impacts segmentation and classification.",
    ),
    (
        "Scenario 3 - Training Convergence & Dataset Health Synthesis",
        "Evaluate the AuglePCBNet PyTorch training metrics log alongside the dataset class distribution to diagnose whether overfitting or under-segmentation is driven by data imbalance.",
    ),
]


def run_demo(auditor: AgenticDataAuditor, output_log: Path | None = None) -> list[dict[str, Any]]:
    """Run all distinct RAG + tool-calling demo scenarios and print readable traces."""
    results: list[dict[str, Any]] = []
    lines: list[str] = []

    for title, query in DEMO_QUERIES:
        header = f"\n{'=' * 78}\n{title}\nQuery: {query}\n{'=' * 78}"
        print(header)
        lines.append(header)

        res = auditor.query(query, top_k=4)
        results.append(res)

        rag_block = "Retrieved RAG Chunks:\n" + "\n".join(
            f"  - {c['id']} (sim={c['score']}): {c['text'][:160]}..."
            for c in res["retrieved_chunks"]
        )
        print(rag_block)
        lines.append(rag_block)

        for idx, tc in enumerate(res["tool_calls"], start=1):
            tool_block = (
                f"\n[Tool Call #{idx}] {tc['name']}({json.dumps(tc['arguments'])})\n"
                f"Tool Output Summary: {json.dumps(tc['output'])[:650]}..."
            )
            print(tool_block)
            lines.append(tool_block)

        ans_block = f"\nLLM Auditor Synthesis ({res['backend']}):\n{res['answer']}\n"
        print(ans_block)
        lines.append(ans_block)

    if output_log is not None:
        output_log.parent.mkdir(parents=True, exist_ok=True)
        output_log.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Saved RAG auditor demo log to %s", output_log)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agentic RAG Data Auditor over COCO JSON and training metrics.")
    parser.add_argument("--coco-json", type=Path, default=Path("data/annotations/instances_pcb.json"))
    parser.add_argument("--metrics-json", type=Path, default=Path("logs/training_metrics.json"))
    parser.add_argument("--vector-dir", type=Path, default=Path("data/vector_store"))
    parser.add_argument("--backend", choices=["auto", "gemini", "openai", "groq", "local"], default="auto")
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--demo", action="store_true", help="Run built-in multi-scenario tool-calling demo.")
    parser.add_argument("--query", type=str, default=None, help="Single natural-language audit query.")
    parser.add_argument("--interactive", action="store_true", help="Start interactive audit REPL.")
    parser.add_argument("--demo-log", type=Path, default=Path("logs/auditor_demo.txt"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    store = LocalVectorStore(store_dir=args.vector_dir)
    store.build_or_load(args.coco_json, args.metrics_json, force_rebuild=args.rebuild_index)

    backend_name, llm_client = select_llm_backend(args.backend)
    auditor = AgenticDataAuditor(
        coco_json_path=args.coco_json,
        metrics_json_path=args.metrics_json,
        vector_store=store,
        llm_backend=llm_client,
        backend_name=backend_name,
    )

    if args.query:
        out = auditor.query(args.query)
        print(json.dumps(out, indent=2))
    elif args.interactive:
        print(f"Agentic RAG Auditor ready (backend={backend_name}). Type 'exit' to quit.")
        while True:
            q = input("\nAudit Query> ").strip()
            if not q or q.lower() in {"exit", "quit"}:
                break
            out = auditor.query(q)
            print("\n[Tools Invoked]:", [t["name"] for t in out["tool_calls"]])
            print("\n[Auditor Answer]:\n" + out["answer"])
    else:
        run_demo(auditor, output_log=args.demo_log)
