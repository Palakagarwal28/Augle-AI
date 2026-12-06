"""Local web UI for Augle AI training inspection, evaluation metrics, and RAG Q&A.

Serves a self-contained browser dashboard + REST API using Python's built-in
HTTP server and reuses `llm_auditor.py`, `train.py`, and `dataset.py`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

from dataset import build_dataloaders
from llm_auditor import AgenticDataAuditor, COCODatasetTools, LocalVectorStore, load_dotenv_file, select_llm_backend
from train import AuglePCBNet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("web_app")


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Augle AI — Training &amp; Audit Studio</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131a2e;
      --panel-2: #19223b;
      --border: #283558;
      --text: #e6ecff;
      --muted: #93a3c8;
      --accent: #5b8cff;
      --accent-2: #22d3ee;
      --good: #34d399;
      --warn: #fbbf24;
      --bad: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 22px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      z-index: 10;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .brand h1 { font-size: 1.05rem; margin: 0; font-weight: 700; }
    .badge {
      font-size: 0.75rem;
      padding: 3px 9px;
      border-radius: 999px;
      background: rgba(91, 140, 255, 0.16);
      border: 1px solid rgba(91, 140, 255, 0.35);
      color: #b7cdff;
    }
    .badge.ok { background: rgba(52, 211, 153, 0.14); border-color: rgba(52, 211, 153, 0.35); color: var(--good); }
    .badge.warn { background: rgba(251, 191, 36, 0.14); border-color: rgba(251, 191, 36, 0.35); color: var(--warn); }
    .config-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    input, select, button, textarea {
      font: inherit;
      color: var(--text);
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 10px;
    }
    input::placeholder, textarea::placeholder { color: var(--muted); }
    button {
      cursor: pointer;
      background: var(--accent);
      border-color: var(--accent);
      font-weight: 600;
      transition: opacity 0.15s ease;
    }
    button:hover { opacity: 0.9; }
    button.secondary {
      background: var(--panel-2);
      border-color: var(--border);
      color: var(--text);
    }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .layout {
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 16px;
      padding: 16px 22px 24px;
      max-width: 1520px;
      margin: 0 auto;
    }
    @media (max-width: 1080px) {
      .layout { grid-template-columns: 1fr; }
    }
    .col { display: flex; flex-direction: column; gap: 16px; min-width: 0; }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
    }
    .card-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 12px;
    }
    .card-header h2 { font-size: 0.95rem; margin: 0; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
      gap: 10px;
    }
    .kpi {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
    }
    .kpi .label { font-size: 0.74rem; color: var(--muted); }
    .kpi .val { font-size: 1.15rem; font-weight: 700; margin-top: 2px; }
    .chart-box {
      width: 100%;
      overflow-x: auto;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.82rem;
    }
    th, td {
      text-align: left;
      padding: 7px 8px;
      border-bottom: 1px solid var(--border);
    }
    th { color: var(--muted); font-weight: 600; }
    .chat-card {
      display: flex;
      flex-direction: column;
      height: calc(100vh - 108px);
      min-height: 540px;
    }
    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 10px;
    }
    .chip {
      font-size: 0.76rem;
      padding: 5px 10px;
      border-radius: 999px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: #c9d8ff;
      font-weight: 500;
    }
    .messages {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
      padding-right: 4px;
      margin-bottom: 12px;
    }
    .msg {
      border-radius: 10px;
      padding: 11px 13px;
      border: 1px solid var(--border);
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 0.9rem;
    }
    .msg.user { background: rgba(91, 140, 255, 0.14); border-color: rgba(91, 140, 255, 0.35); align-self: flex-end; max-width: 90%; }
    .msg.bot { background: var(--panel-2); align-self: stretch; }
    .msg.err { background: rgba(248, 113, 113, 0.12); border-color: rgba(248, 113, 113, 0.4); color: #fecaca; }
    .meta-details {
      margin-top: 8px;
      font-size: 0.78rem;
      color: var(--muted);
    }
    .meta-details summary { cursor: pointer; color: #9fc0ff; }
    .meta-details pre {
      margin: 6px 0 0;
      padding: 8px;
      background: var(--bg);
      border-radius: 6px;
      overflow-x: auto;
      white-space: pre-wrap;
      color: #cbd5e1;
    }
    .composer {
      display: flex;
      gap: 8px;
      align-items: flex-end;
    }
    .composer textarea {
      flex: 1;
      resize: vertical;
      min-height: 44px;
      max-height: 140px;
    }
    .muted { color: var(--muted); font-size: 0.82rem; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Augle AI — Training &amp; Audit Studio</h1>
      <span id="backendBadge" class="badge">Checking backend...</span>
      <a href="http://127.0.0.1:6006/" target="_blank" rel="noopener" class="badge" style="text-decoration:none;">Open TensorBoard</a>
    </div>
    <div class="config-bar">
      <select id="backendSelect" title="LLM backend">
        <option value="auto">Backend: auto</option>
        <option value="gemini">Google AI Studio (gemini-2.5-flash)</option>
        <option value="groq">Groq</option>
        <option value="openai">OpenAI (gpt-4o-mini)</option>
        <option value="local">Local Qwen2.5 (CPU)</option>
      </select>
    </div>
  </header>

  <main class="layout">
    <section class="col">
      <div class="card">
        <div class="card-header">
          <h2>Training Summary (AuglePCBNet)</h2>
          <span id="modelMeta" class="muted">Loading...</span>
        </div>
        <div id="kpiGrid" class="kpi-grid"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <h2>Loss &amp; Validation Curves (Epochs 1–10)</h2>
          <span class="muted">Train Loss (blue) · Val Loss (cyan) · Val fg IoU (green)</span>
        </div>
        <div id="chartBox" class="chart-box"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <h2>Validation Accuracy, Precision, Recall &amp; F1</h2>
          <button id="loadEvalBtn" class="secondary">Compute on best_model.pt</button>
        </div>
        <div id="evalBox" class="muted">Click "Compute on best_model.pt" to run validation-set metrics.</div>
      </div>

      <div class="card">
        <div class="card-header">
          <h2>Dataset Class Balance &amp; BBox Audit</h2>
          <span id="imbalanceBadge" class="badge">—</span>
        </div>
        <div id="datasetBox"></div>
      </div>
    </section>

    <section class="col">
      <div class="card chat-card">
        <div class="card-header">
          <h2>Ask Questions About Training &amp; Dataset (RAG + Tools)</h2>
          <span class="muted">Uses llm_auditor.py</span>
        </div>
        <div class="chips">
          <button class="chip" data-q="How did training perform across epochs 1 to 10, which epoch was best, and is the model overfitting?">Training convergence &amp; overfitting?</button>
          <button class="chip" data-q="Why did val_cls_acc stay at 0.8705 across all epochs?">Why is val_cls_acc 0.8705?</button>
          <button class="chip" data-q="Evaluate AuglePCBNet training health alongside dataset class imbalance.">Training health vs class imbalance</button>
          <button class="chip" data-q="Identify suspiciously small bounding boxes under 2500 px^2.">Small bounding box anomalies</button>
        </div>
        <div id="messages" class="messages">
          <div class="msg bot">Ask any question about the AuglePCBNet training run, losses, IoU/accuracy, or COCO PCB dataset.</div>
        </div>
        <div class="composer">
          <textarea id="questionInput" placeholder="Ask about training convergence, loss breakdown, overfitting, class imbalance, or bounding boxes..."></textarea>
          <button id="askBtn">Ask</button>
        </div>
      </div>
    </section>
  </main>

  <script>
    const $ = (id) => document.getElementById(id);

    function updateBackendBadge(status) {
      const badge = $("backendBadge");
      const active = status.selected_backend || "auto";
      if (status.has_gemini_key) {
        badge.textContent = `Gemini key ready (${active})`;
        badge.className = "badge ok";
      } else if (status.has_groq_key) {
        badge.textContent = `Groq key ready (${active})`;
        badge.className = "badge ok";
      } else if (status.has_openai_key) {
        badge.textContent = `OpenAI key ready (${active})`;
        badge.className = "badge ok";
      } else {
        badge.textContent = `No API key set (${active})`;
        badge.className = "badge warn";
      }
      $("backendSelect").value = active;
    }

    function renderChart(epochs) {
      if (!epochs || !epochs.length) {
        $("chartBox").innerHTML = "<div class='muted'>No epoch data.</div>";
        return;
      }
      const W = 620, H = 220, padL = 42, padR = 42, padT = 16, padB = 28;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const losses = epochs.flatMap(e => [e.train.total, e.val.total]);
      const maxLoss = Math.max(...losses) * 1.05;
      const minLoss = Math.min(...losses) * 0.9;
      const xPos = (i) => padL + (epochs.length === 1 ? plotW / 2 : (i / (epochs.length - 1)) * plotW);
      const yLoss = (v) => padT + plotH - ((v - minLoss) / Math.max(1e-6, maxLoss - minLoss)) * plotH;
      const yMetric = (v) => padT + plotH - v * plotH;

      const poly = (pts) => pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
      const trPts = epochs.map((e, i) => [xPos(i), yLoss(e.train.total)]);
      const vaPts = epochs.map((e, i) => [xPos(i), yLoss(e.val.total)]);
      const iouPts = epochs.map((e, i) => [xPos(i), yMetric(e.val.fg_iou)]);

      const xLabels = epochs.map((e, i) => `<text x="${xPos(i)}" y="${H - 8}" fill="#93a3c8" font-size="10" text-anchor="middle">E${e.epoch}</text>`).join("");
      const dots = (pts, color) => pts.map(p => `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3.2" fill="${color}" />`).join("");

      $("chartBox").innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#283558" />
          <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#283558" />
          <text x="4" y="${padT + 10}" fill="#93a3c8" font-size="10">${maxLoss.toFixed(2)}</text>
          <text x="4" y="${padT + plotH}" fill="#93a3c8" font-size="10">${minLoss.toFixed(2)}</text>
          <text x="${W - 4}" y="${padT + 10}" fill="#34d399" font-size="10" text-anchor="end">1.0 IoU</text>
          <text x="${W - 4}" y="${padT + plotH}" fill="#34d399" font-size="10" text-anchor="end">0.0 IoU</text>
          <polyline fill="none" stroke="#5b8cff" stroke-width="2.2" points="${poly(trPts)}" />
          <polyline fill="none" stroke="#22d3ee" stroke-width="2.2" points="${poly(vaPts)}" />
          <polyline fill="none" stroke="#34d399" stroke-width="2.0" stroke-dasharray="4 3" points="${poly(iouPts)}" />
          ${dots(trPts, "#5b8cff")}
          ${dots(vaPts, "#22d3ee")}
          ${dots(iouPts, "#34d399")}
          ${xLabels}
        </svg>
      `;
    }

    async function loadOverview() {
      const res = await fetch("/api/overview");
      const data = await res.json();
      updateBackendBadge(data.backend_status);

      const m = data.training_metrics;
      const h = data.training_health;
      $("modelMeta").textContent = `${m.model_name} · ${m.trainable_parameters.toLocaleString()} params · ${m.train_samples} train / ${m.val_samples} val`;

      const kpis = [
        ["Best Epoch", `${h.best_epoch} / ${h.epochs_completed}`],
        ["Best Val Loss", h.best_val_loss],
        ["Final Train Loss", h.final_train_loss],
        ["Best Val fg IoU", h.best_val_metrics.fg_iou],
        ["Best Val BBox IoU", h.best_val_metrics.bbox_iou],
        ["Best Val Cls Acc", h.best_val_metrics.cls_acc],
        ["Gen Gap (val-train)", h.generalization_gap_val_minus_train],
        ["Max Grad Norm", h.max_gradient_norm],
      ];
      $("kpiGrid").innerHTML = kpis.map(([k, v]) => `<div class="kpi"><div class="label">${k}</div><div class="val">${v}</div></div>`).join("");
      renderChart(m.epochs);

      const imb = data.class_imbalance;
      const bbox = data.bbox_audit;
      $("imbalanceBadge").textContent = `${imb.severity} (${imb.imbalance_ratio_max_to_min_nonzero}x)`;
      const rows = imb.per_class_breakdown.map(c =>
        `<tr><td>${c.category}</td><td>${c.instance_count}</td><td>${c.share_pct}%</td><td>${c.image_coverage_pct}%</td><td>${c.mean_bbox_area_px} px²</td></tr>`
      ).join("");
      $("datasetBox").innerHTML = `
        <table>
          <thead><tr><th>Category</th><th>Count</th><th>Share</th><th>Img Coverage</th><th>Mean Area</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
        <p class="muted" style="margin:10px 0 0;">Total: ${imb.total_images} images, ${imb.total_annotations} annotations · Small anomalies (&lt;2500 px² or &lt;0.5%): ${bbox.suspiciously_small_count} · Oversized (&gt;95%): ${bbox.oversized_count}</p>
      `;
    }

    $("loadEvalBtn").addEventListener("click", async () => {
      const btn = $("loadEvalBtn");
      btn.disabled = true;
      btn.textContent = "Computing...";
      try {
        const res = await fetch("/api/eval_metrics");
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Failed to evaluate");
        const c = data.primary_classification;
        const s = data.pixel_segmentation;
        $("evalBox").innerHTML = `
          <table>
            <thead><tr><th>Task</th><th>Accuracy</th><th>Macro P / R / F1</th><th>Weighted P / R / F1</th></tr></thead>
            <tbody>
              <tr>
                <td>Primary Cls (N=${c.num_samples})</td>
                <td>${c.accuracy.toFixed(4)}</td>
                <td>${c.macro.precision.toFixed(4)} / ${c.macro.recall.toFixed(4)} / ${c.macro.f1.toFixed(4)}</td>
                <td>${c.weighted.precision.toFixed(4)} / ${c.weighted.recall.toFixed(4)} / ${c.weighted.f1.toFixed(4)}</td>
              </tr>
              <tr>
                <td>Pixel Seg (${s.num_pixels.toLocaleString()} px)</td>
                <td>${s.pixel_accuracy.toFixed(4)}</td>
                <td>${s.macro.precision.toFixed(4)} / ${s.macro.recall.toFixed(4)} / ${s.macro.f1.toFixed(4)}</td>
                <td>${s.weighted.precision.toFixed(4)} / ${s.weighted.recall.toFixed(4)} / ${s.weighted.f1.toFixed(4)}</td>
              </tr>
            </tbody>
          </table>
          <p class="muted" style="margin:8px 0 0;">Segmentation Foreground-only Macro P / R / F1: ${s.fg_macro.precision.toFixed(4)} / ${s.fg_macro.recall.toFixed(4)} / ${s.fg_macro.f1.toFixed(4)}</p>
        `;
      } catch (err) {
        $("evalBox").textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
        btn.textContent = "Recompute on best_model.pt";
      }
    });

    $("backendSelect").addEventListener("change", async () => {
      const res = await fetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backend: $("backendSelect").value }),
      });
      const data = await res.json();
      updateBackendBadge(data);
    });

    function appendMessage(kind, text, meta) {
      const box = $("messages");
      const div = document.createElement("div");
      div.className = `msg ${kind}`;
      div.textContent = text;
      if (meta && (meta.tool_calls?.length || meta.retrieved_chunks?.length)) {
        const det = document.createElement("details");
        det.className = "meta-details";
        const toolsSummary = (meta.tool_calls || []).map(t => t.name).join(", ") || "none";
        const sum = document.createElement("summary");
        sum.textContent = `Backend: ${meta.backend} · Tools: ${toolsSummary} · Chunks: ${(meta.retrieved_chunks || []).length}`;
        const pre = document.createElement("pre");
        pre.textContent = JSON.stringify({ tool_calls: meta.tool_calls, retrieved_chunks: meta.retrieved_chunks }, null, 2);
        det.appendChild(sum);
        det.appendChild(pre);
        div.appendChild(det);
      }
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }

    async function askQuestion(qText) {
      const question = (qText ?? $("questionInput").value).trim();
      if (!question) return;
      if (!qText) $("questionInput").value = "";

      appendMessage("user", question);
      $("askBtn").disabled = true;
      $("askBtn").textContent = "Thinking...";

      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question,
            backend: $("backendSelect").value,
            top_k: 5,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          appendMessage("err", data.error || "Request failed.");
        } else {
          appendMessage("bot", data.answer || "(Empty response)", data);
        }
      } catch (err) {
        appendMessage("err", "Network error: " + err.message);
      } finally {
        $("askBtn").disabled = false;
        $("askBtn").textContent = "Ask";
      }
    }

    $("askBtn").addEventListener("click", () => askQuestion());
    $("questionInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        askQuestion();
      }
    });
    document.querySelectorAll(".chip").forEach(btn => {
      btn.addEventListener("click", () => askQuestion(btn.dataset.q));
    });

    loadOverview();
  </script>
</body>
</html>
"""


class AppState:
    """Thread-safe shared state for dataset tools, vector store, LLM auditor, and eval metrics."""

    def __init__(
        self,
        coco_json: Path,
        metrics_json: Path,
        vector_dir: Path,
        checkpoint_path: Path,
        image_dir: Path,
        default_backend: str = "auto",
    ) -> None:
        self.coco_json = coco_json
        self.metrics_json = metrics_json
        self.vector_dir = vector_dir
        self.checkpoint_path = checkpoint_path
        self.image_dir = image_dir
        self.selected_backend = default_backend

        self.lock = threading.Lock()
        load_dotenv_file()
        self.tools = COCODatasetTools(coco_json, metrics_json)
        self._store: LocalVectorStore | None = None
        self._auditor: AgenticDataAuditor | None = None
        self._auditor_backend: str | None = None
        self._eval_cache: dict[str, Any] | None = None

    def backend_status(self) -> dict[str, Any]:
        load_dotenv_file()
        return {
            "selected_backend": self.selected_backend,
            "has_gemini_key": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
            "has_groq_key": bool(os.getenv("GROQ_API_KEY")),
            "has_openai_key": bool(os.getenv("OPENAI_API_KEY")),
        }

    def configure(self, backend: str | None = None) -> dict[str, Any]:
        with self.lock:
            if backend in {"auto", "gemini", "groq", "openai", "local"}:
                self.selected_backend = backend
            self._auditor = None
            self._auditor_backend = None
            return self.backend_status()

    def get_overview(self) -> dict[str, Any]:
        with self.metrics_json.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        return {
            "backend_status": self.backend_status(),
            "training_metrics": metrics,
            "training_health": self.tools.analyze_training_health(),
            "class_imbalance": self.tools.compute_class_imbalance_report(),
            "bbox_audit": self.tools.compute_bbox_area_audit(),
        }

    def _get_auditor(self, requested_backend: str) -> AgenticDataAuditor:
        if self._store is None:
            store = LocalVectorStore(store_dir=self.vector_dir)
            store.build_or_load(self.coco_json, self.metrics_json, force_rebuild=False)
            self._store = store

        if self._auditor is None or self._auditor_backend != requested_backend:
            backend_name, llm_client = select_llm_backend(requested_backend)
            self._auditor = AgenticDataAuditor(
                coco_json_path=self.coco_json,
                metrics_json_path=self.metrics_json,
                vector_store=self._store,
                llm_backend=llm_client,
                backend_name=backend_name,
            )
            self._auditor_backend = requested_backend
        return self._auditor

    def ask(self, question: str, requested_backend: str | None = None, top_k: int = 5) -> dict[str, Any]:
        load_dotenv_file()
        backend = requested_backend or self.selected_backend
        has_gemini = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        if backend == "auto" and not has_gemini and not os.getenv("GROQ_API_KEY") and not os.getenv("OPENAI_API_KEY"):
            raise ValueError(
                "No GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY is set. Add GEMINI_API_KEY to a local .env file "
                "(or set $env:GEMINI_API_KEY in PowerShell), or switch the backend dropdown to 'Local Qwen2.5 (CPU)'."
            )
        if backend == "gemini" and not has_gemini:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Add it to .env or set $env:GEMINI_API_KEY in PowerShell.")
        if backend == "groq" and not os.getenv("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY is not set. Add it to .env or set $env:GROQ_API_KEY in PowerShell.")
        if backend == "openai" and not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is not set.")

        with self.lock:
            auditor = self._get_auditor(backend)
            return auditor.query(question, top_k=top_k)

    def compute_eval_metrics(self) -> dict[str, Any]:
        with self.lock:
            if self._eval_cache is not None:
                return self._eval_cache

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(self.checkpoint_path, map_location=device, weights_only=False)
            idx_to_cat: dict[int, str] = ckpt["idx_to_cat"]

            _, val_loader, _ = build_dataloaders(
                coco_json_path=self.coco_json,
                image_dir=self.image_dir,
                image_size=(192, 192),
                batch_size=8,
                val_ratio=0.2,
                num_workers=0,
                seed=42,
            )

            model = AuglePCBNet(num_classes=len(idx_to_cat), base_channels=32).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            cls_true: list[int] = []
            cls_pred: list[int] = []
            seg_true: list[np.ndarray] = []
            seg_pred: list[np.ndarray] = []

            with torch.no_grad():
                for images, targets in val_loader:
                    outputs = model(images.to(device))
                    cls_true.extend(targets["primary_label"].cpu().numpy().tolist())
                    cls_pred.extend(torch.argmax(outputs["cls_logits"], dim=1).cpu().numpy().tolist())
                    seg_true.append(targets["seg_mask"].cpu().numpy().reshape(-1))
                    seg_pred.append(torch.argmax(outputs["seg_logits"], dim=1).cpu().numpy().reshape(-1))

            y_true = np.array(cls_true)
            y_pred = np.array(cls_pred)
            s_true = np.concatenate(seg_true)
            s_pred = np.concatenate(seg_pred)

            cls_labels = sorted(idx_to_cat.keys())
            cls_names = [idx_to_cat[i] for i in cls_labels]
            seg_labels = [0, 1, 2, 3, 4]
            fg_labels = [1, 2, 3, 4]

            self._eval_cache = {
                "checkpoint_epoch": ckpt.get("epoch"),
                "primary_classification": {
                    "num_samples": int(len(y_true)),
                    "accuracy": float(accuracy_score(y_true, y_pred)),
                    "macro": {
                        "precision": float(precision_score(y_true, y_pred, labels=cls_labels, average="macro", zero_division=0)),
                        "recall": float(recall_score(y_true, y_pred, labels=cls_labels, average="macro", zero_division=0)),
                        "f1": float(f1_score(y_true, y_pred, labels=cls_labels, average="macro", zero_division=0)),
                    },
                    "weighted": {
                        "precision": float(precision_score(y_true, y_pred, labels=cls_labels, average="weighted", zero_division=0)),
                        "recall": float(recall_score(y_true, y_pred, labels=cls_labels, average="weighted", zero_division=0)),
                        "f1": float(f1_score(y_true, y_pred, labels=cls_labels, average="weighted", zero_division=0)),
                    },
                    "confusion_matrix": confusion_matrix(y_true, y_pred, labels=cls_labels).tolist(),
                    "report": classification_report(y_true, y_pred, labels=cls_labels, target_names=cls_names, output_dict=True, zero_division=0),
                },
                "pixel_segmentation": {
                    "num_pixels": int(len(s_true)),
                    "pixel_accuracy": float(accuracy_score(s_true, s_pred)),
                    "macro": {
                        "precision": float(precision_score(s_true, s_pred, labels=seg_labels, average="macro", zero_division=0)),
                        "recall": float(recall_score(s_true, s_pred, labels=seg_labels, average="macro", zero_division=0)),
                        "f1": float(f1_score(s_true, s_pred, labels=seg_labels, average="macro", zero_division=0)),
                    },
                    "weighted": {
                        "precision": float(precision_score(s_true, s_pred, labels=seg_labels, average="weighted", zero_division=0)),
                        "recall": float(recall_score(s_true, s_pred, labels=seg_labels, average="weighted", zero_division=0)),
                        "f1": float(f1_score(s_true, s_pred, labels=seg_labels, average="weighted", zero_division=0)),
                    },
                    "fg_macro": {
                        "precision": float(precision_score(s_true, s_pred, labels=fg_labels, average="macro", zero_division=0)),
                        "recall": float(recall_score(s_true, s_pred, labels=fg_labels, average="macro", zero_division=0)),
                        "f1": float(f1_score(s_true, s_pred, labels=fg_labels, average="macro", zero_division=0)),
                    },
                },
            }
            return self._eval_cache


def make_handler(state: AppState) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to `state`."""

    class RequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/overview":
                try:
                    self._send_json(HTTPStatus.OK, state.get_overview())
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return
            if path == "/api/eval_metrics":
                try:
                    self._send_json(HTTPStatus.OK, state.compute_eval_metrics())
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
                return

            if path == "/api/config":
                status = state.configure(backend=body.get("backend"))
                self._send_json(HTTPStatus.OK, status)
                return

            if path == "/api/ask":
                question = str(body.get("question", "")).strip()
                if not question:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Question must not be empty."})
                    return
                try:
                    result = state.ask(
                        question=question,
                        requested_backend=body.get("backend"),
                        top_k=int(body.get("top_k", 5)),
                    )
                    self._send_json(HTTPStatus.OK, result)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception as exc:
                    logger.exception("Error handling /api/ask")
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

        def log_message(self, format: str, *args: Any) -> None:
            logger.info("%s - %s", self.address_string(), format % args)

    return RequestHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local web UI for Augle AI training metrics and RAG Q&A.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--coco-json", type=Path, default=Path("data/annotations/instances_pcb.json"))
    parser.add_argument("--metrics-json", type=Path, default=Path("logs/training_metrics.json"))
    parser.add_argument("--vector-dir", type=Path, default=Path("data/vector_store"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--image-dir", type=Path, default=Path("data/raw_images"))
    parser.add_argument("--backend", choices=["auto", "gemini", "groq", "openai", "local"], default="auto")
    return parser.parse_args()


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """HTTP server that forbids dual-binding the same port on Windows."""

    allow_reuse_address = False


if __name__ == "__main__":
    args = parse_args()
    app_state = AppState(
        coco_json=args.coco_json,
        metrics_json=args.metrics_json,
        vector_dir=args.vector_dir,
        checkpoint_path=args.checkpoint,
        image_dir=args.image_dir,
        default_backend=args.backend,
    )
    server = ExclusiveThreadingHTTPServer((args.host, args.port), make_handler(app_state))
    logger.info("Augle AI Web UI listening at http://%s:%d/", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down web server.")
        server.server_close()
