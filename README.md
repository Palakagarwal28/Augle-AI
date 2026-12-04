# Augle AI — End-to-End Automated Curation, Custom Vision Training & Agentic RAG Data Auditing

An end-to-end AI / ML engineering pipeline that scrapes high-resolution **Printed Circuit Board (PCB)** imagery with **Playwright**, auto-annotates bounding boxes and segmentation masks using **Grounding DINO + SlimSAM**, formats and validates a strict **COCO JSON** dataset, trains a custom **from-scratch multi-task CNN (`AuglePCBNet`)** with **OpenCV affine geometry** and **TensorBoard** tracking, and audits dataset quality and training health through an **Agentic RAG & Tool-Calling LLM Auditor**.

---

## Architecture Overview

```
+-----------------------------------------------------------------------------------+
| Phase 1: Automated Collection & Zero-Shot Annotation (collect_and_annotate.py)    |
|  Playwright Chromium -> 155+ High-Res PCB Images -> Grounding DINO + SlimSAM      |
|  -> Polygon Contour Extraction -> Strict COCO JSON Schema Validator               |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+
| Phase 2: Custom Dataset & PyTorch Training (dataset.py, train.py)                 |
|  COCO JSON Parser -> OpenCV Letterbox + Homogeneous 2D Affine Warps (Img/Mask/Box)|
|  -> AuglePCBNet (Multi-Scale Stem, Residual+SE, ASPP, U-Net Decoder, BBox+Cls)    |
|  -> Manual Training Loop + CIoU/Dice Loss + WarmupCosineLR + EarlyStopping + TB   |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+
| Phase 3: Agentic RAG Data Auditor (llm_auditor.py)                                |
|  COCO JSON + Training Metrics Chunking -> all-MiniLM-L6-v2 Dense Vector Store     |
|  -> Multi-Turn LLM Tool Calling (BBox Area Audit, Class Imbalance, Train Health)  |
+-----------------------------------------------------------------------------------+
```

---

## Repository Structure

| File | Purpose |
| :--- | :--- |
| `collect_and_annotate.py` | Playwright high-res PCB scraper, Grounding DINO + SlimSAM auto-annotator, polygon serializer, and strict `COCOSchemaValidator`. |
| `dataset.py` | From-scratch `COCODetectionSegmentationDataset`, `OpenCVTransformPipeline` (letterbox, homogeneous $3 \times 3$ affine warps, photometric jitter, normalization), `DataLoader` builder, and geometric self-test. |
| `train.py` | Custom `AuglePCBNet` multi-task CNN (zero pre-built backbones), `MultiTaskPCBLoss` (CE + Soft Dice + SmoothL1 + CIoU + Label-Smoothed CE), Warmup-Cosine LR scheduler, `EarlyStopping`, manual training loop, and TensorBoard scalar/image hooks. |
| `llm_auditor.py` | Chunking & `all-MiniLM-L6-v2` dense vector store, RAG query engine, and 3 custom Python audit tools (`compute_bbox_area_audit`, `compute_class_imbalance_report`, `analyze_training_health`) with OpenAI / Groq / local Qwen2.5 tool-calling support. |
| `requirements.txt` | Strictly pinned exact dependency versions. |
| `data/annotations/instances_pcb.json` | Validated COCO JSON dataset (`155` images, `873` annotations across `4` categories). |

---

## Setup & Installation

### 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
playwright install chromium
```

### 2. Optional LLM API Keys (Phase 3)

`llm_auditor.py` automatically selects the best available backend (`--backend auto`):
1. **OpenAI** (`OPENAI_API_KEY`) — `gpt-4o-mini`
2. **Groq** (`GROQ_API_KEY`) — `llama-3.3-70b-versatile`
3. **Local Open-Weights Fallback** (`--backend local`) — `Qwen/Qwen2.5-0.5B-Instruct` via `transformers` native tool-calling chat template.

---

## Usage

### Phase 1: Scrape & Zero-Shot Annotate

```bash
# Scrape >=155 high-resolution PCB images and generate validated COCO JSON
python collect_and_annotate.py --target-images 155

# Re-run annotation only on already scraped images
python collect_and_annotate.py --skip-scrape --target-images 155

# Validate COCO JSON schema compliance standalone
python collect_and_annotate.py --validate-only
```

### Phase 1.04 / 2.01: Verify OpenCV Affine Geometry

```bash
python dataset.py
```

### Phase 2: Train Custom CNN from Scratch

```bash
python train.py --epochs 10 --batch-size 8 --image-size 192 --lr 0.001 --patience 4

# Launch TensorBoard to inspect scalar curves and per-epoch augmented image panels
tensorboard --logdir runs/augle_pcb_cnn
```

### Phase 3: Run Agentic RAG Data Auditor

```bash
# Run built-in 3-scenario RAG + tool-calling demonstration
python llm_auditor.py --demo

# Ask a single natural-language audit question
python llm_auditor.py --query "Identify suspiciously small bounding boxes under 2500 px^2."

# Interactive REPL
python llm_auditor.py --interactive
```

---

## Architecture & Mathematical Design Notes

### 1. OpenCV Homogeneous 2D Affine Geometry (`dataset.py`)

Both training images, rasterized multi-class masks (`cv2.INTER_NEAREST`), and bounding boxes/polygons are transformed through a single unified $3 \times 3$ homogeneous affine matrix:

$$M = T_{\text{translate}} \cdot C^{-1} \cdot S_{\text{shear}} \cdot R_{\theta, s} \cdot C \cdot F_{\text{hflip}}$$

- **Why polygon-aware box warping?** Under in-plane rotation $\theta$, transforming only the 4 axis-aligned box corners inflates the post-rotation AABB unnecessarily. When polygon contours are present from SAM, `transform_boxes_affine` warps the true polygon vertices through $M_{[:2,:]}$ and recomputes tight $[x_1, y_1, x_2, y_2]$ bounds clipped to $[0, W] \times [0, H]$, preserving sub-pixel consistency with the warped segmentation mask (verified at `0.65px` max discrepancy).
- **Degenerate filtering:** Post-warp boxes with side `< 4px` or `< 15%` area retention are filtered cleanly alongside their class labels.

### 2. Custom Multi-Task CNN (`AuglePCBNet` in `train.py`)

Built strictly from `torch.nn` primitives (zero `torchvision.models`, `timm`, or pre-trained ResNet backbones):

- **Multi-Scale Stem (`MultiScaleStem`, $3 \rightarrow 32$ channels):** Concatenates a standard $3\times 3$ branch (capturing fine copper traces, pins, and SMD capacitor edges) with a dilated $3\times 3$ ($d=2$, effective $5\times 5$ receptive field) branch, fused via $1\times 1$ Conv + BatchNorm + SiLU.
- **4-Stage Residual Encoder with Squeeze-and-Excitation (`ResidualConvBlock`, $32 \rightarrow 64 \rightarrow 128 \rightarrow 192$):**
  - **Depth & Channel Progression:** 4 resolution stages downsampling to $H/8 \times W/8$ balance local spatial precision for small PCB connectors/capacitors against global context without over-parameterizing on a ~155-image dataset (`1,860,845` trainable parameters).
  - **Kernel Sizes:** Uniform $3\times 3$ residual convolutions keep parameter efficiency high ($3\times 3$ pairs match $5\times 5$ receptive fields with double nonlinearity), complemented by $1\times 1$ strided projection shortcuts and $1\times 1$ SE channel-reweighting blocks.
  - **Skip Connections:** Intra-block residual identity/projection skips mitigate vanishing gradients during from-scratch optimization, while U-Net encoder-decoder skip connections (`e3`, `e2`, `e1`) restore high-frequency boundary localization for pixel-level segmentation.
- **ASPP-Lite Bottleneck (`ASPPContextBlock`):** Multi-dilation ($d \in \{1, 2, 4\}$) + global pooled branches aggregate multi-scale board layout context before branching into:
  1. **Segmentation Head:** `seg_logits` $\in \mathbb{R}^{B \times 5 \times H \times W}$ (background + 4 PCB classes).
  2. **Localization & Classification Head:** Dual `AdaptiveAvgPool2d` + `AdaptiveMaxPool2d` $\rightarrow$ `LayerNorm` MLP $\rightarrow$ `cls_logits` $\in \mathbb{R}^{B \times 4}$ and Sigmoid `bbox_pred` $\in [0, 1]^4$ (`[cx, cy, w, h]`).

### 3. Custom Composite Loss & Optimization

- **Segmentation Loss:** $0.5 \cdot \text{Weighted Cross-Entropy} + 0.5 \cdot \text{Soft Dice Loss}$ (background weight $0.4$, foreground classes $1.0$) to counter foreground/background pixel imbalance.
- **Bounding Box Loss:** $\text{SmoothL1}(\beta=0.05) + (1 - \text{CIoU})$, optimizing center distance, overlap area, and aspect-ratio consistency simultaneously.
- **Classification Loss:** Label-smoothed Cross-Entropy ($\epsilon = 0.05$).
- **Schedule & Regularization:** `AdamW` ($\text{lr}=10^{-3}, \text{wd}=10^{-4}$), linear warmup + Cosine Annealing LR decay, global gradient clipping ($\|\nabla\|_2 \le 5.0$), and `EarlyStopping` monitoring validation loss (`patience=4`).

---

## End-to-End Demo Run & Logged Outputs

### 1. Phase 1 — Collection, Annotation & Schema Validation

```text
2026-12-04 16:04:05,585 | INFO | collect_and_annotate | COCO Schema Validation PASSED: {'num_images': 155, 'num_annotated_images': 155, 'num_annotations': 873, 'num_categories': 4, 'valid': True}
2026-12-04 16:04:05,787 | INFO | collect_and_annotate | Saved validated COCO dataset to data\annotations\instances_pcb.json (155 images, 873 annotations)
2026-12-04 16:04:05,883 | INFO | collect_and_annotate | Phase 1 completed in 1605.7s
```

### 2. Phase 1.04 / 2.01 — Geometric Self-Test & Component Verification

```text
[PASS] Affine geometric consistency verified (max box/mask discrepancy: 0.65px)
[PASS] AuglePCBNet forward/backward verified (125/125 tensors received gradients)
[PASS] CIoU identical-box identity == 1.0 verified
[PASS] EarlyStopping patience logic verified
```

### 3. Phase 2 — Custom PyTorch Training Run (`AuglePCBNet`, 1,860,845 params)

```text
2026-12-04 16:04:25,917 | INFO | train | Training AuglePCBNet on device=cpu
2026-12-04 16:04:26,050 | INFO | train | Initialized AuglePCBNet with 1860845 trainable parameters across 4 classes.
2026-12-04 16:05:44,437 | INFO | train | Epoch 01/10 | lr=0.00050 | train_loss=3.1055 | val_loss=2.6690 | val_fg_IoU=0.570 | val_bbox_IoU=0.549 | val_cls_acc=0.871 | best=True (75.3s)
2026-12-04 16:06:54,749 | INFO | train | Epoch 02/10 | lr=0.00100 | train_loss=2.5354 | val_loss=2.4430 | val_fg_IoU=0.614 | val_bbox_IoU=0.652 | val_cls_acc=0.871 | best=True (70.3s)
2026-12-04 16:08:02,979 | INFO | train | Epoch 03/10 | lr=0.00100 | train_loss=2.4326 | val_loss=2.8462 | val_fg_IoU=0.641 | val_bbox_IoU=0.611 | val_cls_acc=0.871 | best=False (68.2s)
2026-12-04 16:09:14,203 | INFO | train | Epoch 04/10 | lr=0.00096 | train_loss=2.3120 | val_loss=2.2126 | val_fg_IoU=0.687 | val_bbox_IoU=0.634 | val_cls_acc=0.871 | best=True (71.2s)
2026-12-04 16:10:28,753 | INFO | train | Epoch 05/10 | lr=0.00086 | train_loss=2.2550 | val_loss=2.2752 | val_fg_IoU=0.687 | val_bbox_IoU=0.586 | val_cls_acc=0.871 | best=False (74.5s)
2026-12-04 16:11:39,150 | INFO | train | Epoch 06/10 | lr=0.00071 | train_loss=2.1147 | val_loss=2.0966 | val_fg_IoU=0.722 | val_bbox_IoU=0.647 | val_cls_acc=0.871 | best=True (70.4s)
2026-12-04 16:12:49,532 | INFO | train | Epoch 07/10 | lr=0.00053 | train_loss=2.0875 | val_loss=2.0201 | val_fg_IoU=0.721 | val_bbox_IoU=0.674 | val_cls_acc=0.871 | best=True (70.4s)
2026-12-04 16:13:58,414 | INFO | train | Epoch 08/10 | lr=0.00034 | train_loss=2.0627 | val_loss=2.0134 | val_fg_IoU=0.727 | val_bbox_IoU=0.682 | val_cls_acc=0.871 | best=True (68.9s)
2026-12-04 16:15:14,364 | INFO | train | Epoch 09/10 | lr=0.00019 | train_loss=2.0442 | val_loss=2.0224 | val_fg_IoU=0.730 | val_bbox_IoU=0.677 | val_cls_acc=0.871 | best=False (75.9s)
2026-12-04 16:16:33,171 | INFO | train | Epoch 10/10 | lr=0.00009 | train_loss=2.0398 | val_loss=2.0190 | val_fg_IoU=0.739 | val_bbox_IoU=0.688 | val_cls_acc=0.871 | best=False (78.8s)
2026-12-04 16:16:33,427 | INFO | train | Saved training metrics log to logs\training_metrics.json
```

### 4. Phase 3 — Agentic RAG & Python Tool-Calling Audit Outputs

#### Tool 1: `compute_bbox_area_audit()`
- **Total Inspected Annotations:** `873` across `155` images
- **BBox Pixel Area Quantiles:** `min=785.4`, `p5=9613.1`, `p25=42978.7`, `median=166218.0`, `p75=776544.4`, `p95=1435550.9`, `max=2790724.0`
- **Suspiciously Small Boxes (`<2500 px^2` or `<0.5%` image area):** `23` detected (smallest: `ann#177` in `pcb_0031_6770f6200f.jpg`, category `connector`, `bbox=[1224.6, 41.8, 23.9, 32.9]`, `785.4 px^2`, `0.085%` of image area)
- **Oversized Boxes (`>95%` image area):** `79` (e.g., `ann#464` in `pcb_0084_b2dd029948.jpg`, `99.993%`)
- **Extreme Aspect Ratios (`>8.0` or `<0.125`):** `3` (e.g., `ann#351` in `pcb_0066_b0b811060b.jpg`, `connector`, aspect ratio `16.28`)

#### Tool 2: `compute_class_imbalance_report()`
- **Imbalance Ratio (Max / Min Non-Zero):** `2.59` (**MODERATE**)
- **Per-Category Distribution:**
  - `circuit_board`: `345` (`39.52%` share, `100.0%` image coverage, median rel area `32.60%`)
  - `microchip`: `224` (`25.66%` share, `92.9%` image coverage, median rel area `69.33%`)
  - `capacitor`: `171` (`19.59%` share, `67.1%` image coverage, median rel area `4.25%`)
  - `connector`: `133` (`15.23%` share, `52.9%` image coverage, median rel area `2.21%`)

#### Tool 3: `analyze_training_health()` + Vector Store Retrieval (`171` chunks, `384`-d)
- **Best Checkpoint:** Epoch `8` (`val_loss=2.0134`, `val_fg_IoU=0.7269`, `val_bbox_IoU=0.6824`, `val_cls_acc=0.8705`)
- **Final Epoch (10):** `train_loss=2.0398`, `val_loss=2.0190`, `val_fg_IoU=0.739`, `val_bbox_IoU=0.688`
- **Generalization Gap (`val - train`):** `-0.0208` (healthy convergence with no overfitting)
- **Top Vector Store Hits:** `training_epoch_1` (`0.5739`), `training_epoch_7` (`0.5720`), `training_epoch_8` (`0.5718`)
- **Full End-to-End Demo Transcript:** Recorded in [`logs/auditor_demo.txt`](logs/auditor_demo.txt) across all 3 scenarios (`compute_bbox_area_audit`, `compute_class_imbalance_report`, `analyze_training_health`).
