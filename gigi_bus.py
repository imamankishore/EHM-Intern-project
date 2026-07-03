"""
Gigie Camera Viewer — EHM Edition v5 (YOLO On-Click)
------------------------------------------------------
Live GigE camera viewer with real-time electrode defect detection.

Flow:
  1. Camera streams live to canvas (no continuous processing).
  2. User clicks "Analyse" — frame is frozen and sent to YOLO.
  3. YOLO finds the electrode tip mask.
  4. DoG pipeline runs ONLY inside the YOLO mask.
  5. If YOLO finds NO tip → error shown, pipeline does NOT run.

No manual ROI. No full-frame fallback.

Requirements:
    pip install harvesters opencv-python numpy pillow ultralytics

Usage:
    python gigie_ehm_v5.py
"""

import os
import csv
import json
import threading
import datetime
import numpy as np
import cv2
import tkinter as tk
from tkinter import messagebox, filedialog
from PIL import Image, ImageTk
import logging

logging.getLogger("harvesters").setLevel(logging.ERROR)

# ── YOLO model path ───────────────────────────────────────────────────────
YOLO_MODEL_PATH = r"C:\Users\itsam\OneDrive\Desktop\electrode\gigi\best.pt"
_YOLO_MODEL     = None
_YOLO_LOCK      = threading.Lock()
_YOLO_READY     = False   # flips True once background load completes


def _load_yolo():
    global _YOLO_MODEL, _YOLO_READY
    with _YOLO_LOCK:
        if _YOLO_MODEL is not None:
            return _YOLO_MODEL
        if not os.path.exists(YOLO_MODEL_PATH):
            print(f"[EHM] best.pt not found at {YOLO_MODEL_PATH}")
            _YOLO_READY = True
            return None
        try:
            from ultralytics import YOLO
            _YOLO_MODEL = YOLO(YOLO_MODEL_PATH)
            print("[EHM] YOLO model loaded OK")
        except Exception as e:
            print(f"[EHM] YOLO load failed: {e}")
        _YOLO_READY = True
        return _YOLO_MODEL


# Warm-up in background — no penalty on first Analyse click
threading.Thread(target=_load_yolo, daemon=True).start()


# ─────────────────── CONFIG ───────────────────
APP_TITLE  = "Gigie Camera Viewer — EHM v5"
BG         = "#0d1b2a"
ACCENT     = "#00c9a7"
ACCENT2    = "#ff6b6b"
TEXT       = "#e8eaf0"
PANEL_BG   = "#132338"
GOOD_COLOR = "#00e676"
WARN_COLOR = "#ffd740"
BAD_COLOR  = "#ff5252"

FRAME_W, FRAME_H = 640, 480
_DOG_W,  _DOG_H  = 320, 240      # half-res for DoG

OUTPUT_DIR = r"C:\Users\itsam\Downloads\gigi"

CFG = {
    "blur_threshold":     30,
    "min_brightness":     20,
    "max_brightness":     235,
    "sigmas_f":           [1.0, 2.5],
    "sigmas_b":           [20.0, 35.0],
    "ka":                 2.0,
    "min_defect_px":      15,
    "px_per_mm":          10.0,
    "min_solidity":       0.30,
    "edge_margin_frac":   0.08,
}


# ─────────────────── TIP DETECTION ───────────

def detect_tip_yolo(gray):
    """
    Run YOLO on a single grayscale frame.
    Returns (tip_mask uint8, cx, cy, r)  or  None if nothing detected.
    """
    model = _load_yolo()
    if model is None:
        return None
    try:
        h, w   = gray.shape
        bgr    = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        result = model(bgr, verbose=False)[0]

        if result.masks is None or len(result.masks) == 0:
            return None

        best_i   = int(result.boxes.conf.cpu().numpy().argmax())
        seg      = result.masks.data[best_i].cpu().numpy()
        seg      = cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
        tip_mask = (seg > 0.5).astype(np.uint8) * 255

        cnts, _ = cv2.findContours(tip_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        biggest     = max(cnts, key=cv2.contourArea)
        (cx, cy), r = cv2.minEnclosingCircle(biggest)
        return tip_mask, int(cx), int(cy), int(r)

    except Exception as e:
        print(f"[EHM] YOLO inference error: {e}")
        return None


# ─────────────────── PIPELINE ─────────────────

def _quality_gate(gray):
    blur   = cv2.Laplacian(gray, cv2.CV_64F).var()
    bright = float(gray.mean())
    ok     = (blur   >= CFG["blur_threshold"]
              and CFG["min_brightness"] <= bright <= CFG["max_brightness"])
    return ok, blur, bright


def _histogram_stretch(gray):
    return cv2.normalize(gray, None, 0, 255,
                         cv2.NORM_MINMAX).astype(np.uint8)


def _multiscale_dog(gray):
    """DoG at half resolution."""
    small = cv2.resize(gray, (_DOG_W, _DOG_H), interpolation=cv2.INTER_AREA)
    diffs = []
    for sf in CFG["sigmas_f"]:
        fg = cv2.GaussianBlur(small, (0, 0), sf)
        for sb in CFG["sigmas_b"]:
            bg     = cv2.GaussianBlur(small, (0, 0), sb)
            diff   = cv2.subtract(bg, fg)
            diff_n = cv2.normalize(diff, None, 0, 255,
                                   cv2.NORM_MINMAX).astype(np.uint8)
            diffs.append((sf, sb, diff_n))
    return diffs


def _binarize(diffs):
    maps = []
    for sf, sb, diff in diffs:
        t1 = max(float(diff.mean()), 1.0)
        for n in range(1, 4):          # max 3 levels
            t = (2 ** (n - 1)) * t1
            if t > diff.max():
                break
            _, bmap = cv2.threshold(diff, t, 255, cv2.THRESH_BINARY)
            maps.append((sf, sb, t, bmap))
    return maps


def _vote_heatmap(binary_maps, shape):
    """Accumulate at half-res, upscale to full shape (H, W)."""
    H, W = shape
    heat  = np.zeros((_DOG_H, _DOG_W), dtype=np.float32)
    half_min = max(CFG["min_defect_px"] // 4, 3)

    for sf, sb, t, bmap in binary_maps:
        area_thresh = max(CFG["ka"] * (sf / (t + 1e-6)), half_min)
        cnts, _ = cv2.findContours(bmap, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros((_DOG_H, _DOG_W), dtype=np.uint8)
        for c in cnts:
            if cv2.contourArea(c) >= area_thresh:
                cv2.drawContours(mask, [c], -1, 255, -1)
        heat += mask.astype(np.float32) / 255.0

    return cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)


def _final_binary(heat):
    heat_n  = cv2.normalize(heat, None, 0, 255,
                            cv2.NORM_MINMAX).astype(np.uint8)
    nonzero = heat_n[heat_n > 0]
    if len(nonzero) == 0:
        return np.zeros_like(heat_n), heat_n
    p = np.percentile(nonzero, 90)
    _, fb = cv2.threshold(heat_n, p, 255, cv2.THRESH_BINARY)
    return fb.astype(np.uint8), heat_n


def _extract_defects(final_bin, gray, tip_mask, dist_map):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(final_bin, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_NONE)

    defects = []
    for c in cnts:
        area        = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        aspect      = max(w, h) / (min(w, h) + 1e-6)

        if area < 20 and aspect < 4:
            continue

        hull      = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        solidity  = area / (hull_area + 1e-6)
        if solidity < CFG["min_solidity"]:
            continue

        M = cv2.moments(c)
        if M["m00"] > 0:
            cx_d = int(M["m10"] / M["m00"])
            cy_d = int(M["m01"] / M["m00"])
        else:
            cx_d, cy_d = x + w // 2, y + h // 2

        # Reject contours whose centroid is within 8% of tip radius from edge
        if dist_map[cy_d, cx_d] < 0.08 * dist_map.max():
            continue

        mask_d   = np.zeros_like(gray)
        cv2.drawContours(mask_d, [c], -1, 255, -1)
        mean_int  = float(cv2.mean(gray, mask=mask_d)[0])
        perim     = cv2.arcLength(c, True)
        roundness = 4 * np.pi * area / (perim ** 2 + 1e-6)
        area_mm2  = area / (CFG["px_per_mm"] ** 2)

        defects.append({
            "contour":   c,
            "area_px":   area,
            "area_mm2":  area_mm2,
            "roundness": roundness,
            "mean_int":  mean_int,
            "solidity":  solidity,
        })
    return defects


def _health_decision(defects, tip_area_px):
    total_area   = sum(d["area_px"] for d in defects)
    defect_ratio = total_area / max(tip_area_px, 1)
    n            = len(defects)

    if defect_ratio < 0.03:
        state = "GOOD"
        score = max(75, int(100 - defect_ratio * 500))
    elif defect_ratio < 0.12:
        state = "MONITOR"
        score = max(20, int(65 - defect_ratio * 600))
    else:
        state = "REPLACE"
        score = max(0, int(20 - defect_ratio * 200))

    return state, score, n, defect_ratio


def run_pipeline(frame_gray):
    """
    1. YOLO detects tip mask on the frozen frame.
    2. Returns None if YOLO finds no tip (caller shows error).
    3. DoG runs strictly inside tip mask.
    """
    qc_ok, blur, bright = _quality_gate(frame_gray)
    h, w = frame_gray.shape

    # ── YOLO tip detection ───────────────────────────────────────────────
    yolo_result = detect_tip_yolo(frame_gray)
    if yolo_result is None:
        return None                     # caller shows error

    tip_mask, cx, cy, r = yolo_result
    masked_gray = cv2.bitwise_and(frame_gray, frame_gray, mask=tip_mask)
    tip_area_px = int(np.sum(tip_mask > 0))
    dist_map    = cv2.distanceTransform(tip_mask, cv2.DIST_L2, 5)

    # ── DoG pipeline (optimised) ─────────────────────────────────────────
    stretched  = _histogram_stretch(masked_gray)
    diffs      = _multiscale_dog(stretched)
    bmaps      = _binarize(diffs)
    heat       = _vote_heatmap(bmaps, (h, w))
    heat       = cv2.bitwise_and(heat, heat, mask=tip_mask)
    fb, heat_n = _final_binary(heat)
    fb         = cv2.bitwise_and(fb, fb, mask=tip_mask)

    defects = _extract_defects(fb, frame_gray, tip_mask, dist_map)
    state, score, n, ratio = _health_decision(defects, tip_area_px)

    # ── Visualisation ────────────────────────────────────────────────────
    vis = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)

    # Dim background outside tip
    outside = cv2.bitwise_not(tip_mask)
    vis[outside > 0] = (vis[outside > 0] * 0.30).astype(np.uint8)

    # Heat overlay inside tip only
    heat_color = cv2.applyColorMap(heat_n, cv2.COLORMAP_JET)
    heat_color[tip_mask == 0] = 0
    vis = cv2.addWeighted(vis, 0.60, heat_color, 0.40, 0)

    ring_color = {
        "GOOD":    (0, 230, 118),
        "MONITOR": (0, 215, 255),
        "REPLACE": (82,  82, 255),
    }[state]

    # Draw YOLO segmentation contour + centre dot
    cnts2, _ = cv2.findContours(tip_mask, cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts2, -1, ring_color, 3)
    cv2.circle(vis, (cx, cy), 5, ring_color, -1)
    cv2.putText(vis, f"YOLO  r={r}px", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, ring_color, 2)

    # Draw defect contours
    for d in defects:
        cv2.drawContours(vis, [d["contour"]], -1, ring_color, 2)

    return {
        "vis":       vis,
        "state":     state,
        "score":     score,
        "n_defects": n,
        "ratio":     ratio,
        "qc_ok":     qc_ok,
        "blur":      blur,
        "bright":    bright,
        "cx": cx, "cy": cy, "r": r,
    }


# ─────────────────── GUI ──────────────────────

class GigieEHM:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1100x720")
        self.root.configure(bg=BG)
        self.root.resizable(True, True)

        self.cam_url       = tk.StringVar()
        self.stream_active = False
        self._latest_frame = None
        self._frame_lock   = threading.Lock()
        self._imgtk_ref    = None

        self._result_frame = None
        self._show_result  = False
        self._result_lock  = threading.Lock()
        self._last_result  = None

        self._disp_offset = (0, 0)
        self._disp_scale  = 1.0

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        self._build_ui()
        self._poll_yolo_ready()

    # ── YOLO readiness poll ───────────────────
    def _poll_yolo_ready(self):
        if _YOLO_READY:
            if _YOLO_MODEL is not None:
                self._status_var.set("YOLO ready ✓  —  start camera to begin")
            else:
                self._status_var.set(
                    "⚠  YOLO model not found — check YOLO_MODEL_PATH in script")
        else:
            self._status_var.set("Loading YOLO model…")
            self.root.after(500, self._poll_yolo_ready)

    # ─── UI ───────────────────────────────────
    def _build_ui(self):
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill="x", padx=18, pady=(14, 6))
        tk.Label(top, text="⬡  " + APP_TITLE,
                 font=("Consolas", 16, "bold"),
                 bg=BG, fg=ACCENT).pack(side="left")
        self._status_var = tk.StringVar(value="Loading YOLO model…")
        tk.Label(top, textvariable=self._status_var,
                 font=("Segoe UI", 10), bg=BG, fg=TEXT).pack(side="right")

        ctrl = tk.Frame(self.root, bg=PANEL_BG, pady=8)
        ctrl.pack(fill="x", padx=18, pady=4)

        tk.Label(ctrl, text="GenTL (.cti):", bg=PANEL_BG, fg=TEXT,
                 font=("Segoe UI", 10)).pack(side="left", padx=(12, 6))
        tk.Entry(ctrl, textvariable=self.cam_url, width=40,
                 font=("Segoe UI", 10), bg="#1a2e45", fg=TEXT,
                 insertbackground=ACCENT, relief="flat").pack(
                     side="left", padx=(0, 6))

        self._btn(ctrl, "Browse…", self._browse_cti,
                  "#2a4a6a").pack(side="left", padx=3)

        self.start_btn = self._btn(ctrl, "▶  Start Camera",
                                   self._toggle_stream, ACCENT, fg="#000")
        self.start_btn.pack(side="left", padx=3)

        self.analyse_btn = self._btn(ctrl, "🔬  Analyse",
                                     self._analyse,
                                     "#1a6b7a", state="disabled")
        self.analyse_btn.pack(side="left", padx=3)

        self.live_btn = self._btn(ctrl, "↺  Live View",
                                  self._back_to_live,
                                  "#2a4a6a", state="disabled")
        self.live_btn.pack(side="left", padx=3)

        self.save_btn = self._btn(ctrl, "💾  Save Report",
                                  self._save_report,
                                  "#1a6b3a", state="disabled")
        self.save_btn.pack(side="left", padx=3)

        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True, padx=18, pady=8)

        feed_wrap = tk.Frame(main, bg="black", bd=1, relief="solid")
        feed_wrap.pack(side="left", fill="both", expand=True)

        self.cam_canvas = tk.Canvas(feed_wrap, bg="black",
                                    highlightthickness=0)
        self.cam_canvas.pack(fill="both", expand=True)

        self._canvas_img_id = None

        self.result_panel = tk.Frame(main, bg=PANEL_BG, width=240)
        self.result_panel.pack(side="right", fill="y", padx=(10, 0))
        self.result_panel.pack_propagate(False)
        self._build_result_panel()

        sbar = tk.Frame(self.root, bg="#0a1520", pady=4)
        sbar.pack(fill="x")
        self._ts_label = tk.Label(sbar, text="Frame: —",
                                  bg="#0a1520", fg="#607d8b",
                                  font=("Consolas", 9))
        self._ts_label.pack(side="right", padx=12)
        tk.Label(sbar,
                 text="Click Analyse → YOLO detects tip → DoG runs inside tip only.",
                 bg="#0a1520", fg="#546e7a",
                 font=("Segoe UI", 9)).pack(side="left", padx=12)

    def _btn(self, parent, text, cmd, bg, fg=TEXT, state="normal"):
        return tk.Button(parent, text=text, command=cmd,
                         bg=bg, fg=fg, font=("Segoe UI", 10, "bold"),
                         relief="flat", padx=10, pady=5,
                         cursor="hand2", state=state,
                         activebackground=bg, activeforeground=fg)

    def _build_result_panel(self):
        p = self.result_panel
        tk.Label(p, text="ELECTRODE HEALTH", bg=PANEL_BG, fg=ACCENT,
                 font=("Consolas", 11, "bold")).pack(pady=(18, 4))

        self._state_var   = tk.StringVar(value="—")
        self._state_label = tk.Label(p, textvariable=self._state_var,
                                     bg=PANEL_BG, fg=TEXT,
                                     font=("Consolas", 26, "bold"), width=9)
        self._state_label.pack(pady=(6, 2))

        sf = tk.Frame(p, bg=PANEL_BG)
        sf.pack(pady=4, padx=20, fill="x")
        tk.Label(sf, text="Health Score", bg=PANEL_BG, fg="#78909c",
                 font=("Segoe UI", 9)).pack()
        self._score_bar = tk.Canvas(sf, height=20, bg="#1a2e45",
                                    highlightthickness=0)
        self._score_bar.pack(fill="x")
        self._score_lbl = tk.Label(sf, text="—", bg=PANEL_BG, fg=TEXT,
                                   font=("Consolas", 18, "bold"))
        self._score_lbl.pack()

        tk.Frame(p, bg="#1e3a55", height=1).pack(fill="x", padx=12, pady=10)

        mf = tk.Frame(p, bg=PANEL_BG)
        mf.pack(padx=14, fill="x")
        self._mv = {}
        for key, label in [
            ("n_defects",    "Defects found"),
            ("defect_ratio", "Defect area %"),
            ("tip_r",        "Tip radius (px)"),
            ("blur",         "Blur score"),
            ("brightness",   "Brightness"),
            ("qc",           "Quality gate"),
        ]:
            row = tk.Frame(mf, bg=PANEL_BG)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=label + ":", bg=PANEL_BG, fg="#78909c",
                     font=("Segoe UI", 9), anchor="w").pack(side="left")
            v = tk.StringVar(value="—")
            self._mv[key] = v
            tk.Label(row, textvariable=v, bg=PANEL_BG, fg=TEXT,
                     font=("Consolas", 9), anchor="e").pack(side="right")

        tk.Frame(p, bg="#1e3a55", height=1).pack(fill="x", padx=12, pady=10)
        self._analysis_ts = tk.StringVar(value="No analysis yet")
        tk.Label(p, textvariable=self._analysis_ts,
                 bg=PANEL_BG, fg="#546e7a",
                 font=("Segoe UI", 8), wraplength=210).pack(padx=10)

    def _update_result_panel(self, res):
        state = res["state"]
        score = res["score"]
        color = {"GOOD": GOOD_COLOR,
                 "MONITOR": WARN_COLOR,
                 "REPLACE": BAD_COLOR}.get(state, TEXT)

        self._state_var.set(state)
        self._state_label.configure(fg=color)

        cw = self._score_bar.winfo_width() or 200
        self._score_bar.delete("all")
        self._score_bar.create_rectangle(
            0, 0, int(cw * score / 100), 20, fill=color, outline="")
        self._score_lbl.configure(text=f"{score}/100", fg=color)

        self._mv["n_defects"].set(str(res["n_defects"]))
        self._mv["defect_ratio"].set(f"{res['ratio']*100:.2f}%")
        self._mv["tip_r"].set(str(res["r"]))
        self._mv["blur"].set(f"{res['blur']:.0f}")
        self._mv["brightness"].set(f"{res['bright']:.0f}")
        self._mv["qc"].set("PASS ✓" if res["qc_ok"] else "FAIL ✗")
        self._analysis_ts.set(
            f"Analysed at {datetime.datetime.now().strftime('%H:%M:%S')}")

    # ─── Controls ─────────────────────────────
    def _browse_cti(self):
        path = filedialog.askopenfilename(
            title="Select GenTL Producer (.cti)",
            filetypes=[("GenTL Producer", "*.cti"), ("All files", "*.*")])
        if path:
            self.cam_url.set(path)

    def _toggle_stream(self):
        if not self.stream_active:
            if not self.cam_url.get().strip():
                self._status_var.set("⚠  Enter the GenTL (.cti) path first")
                return
            self.stream_active = True
            self.start_btn.configure(text="■  Stop Camera", bg=ACCENT2)
            self.analyse_btn.configure(state="normal")
            self._show_result = False
            self._status_var.set("Streaming ▶  —  click Analyse to inspect a frame")
            threading.Thread(target=self._acquire_loop, daemon=True).start()
            self.root.after(33, self._refresh_display)
        else:
            self.stream_active = False
            self.start_btn.configure(text="▶  Start Camera", bg=ACCENT)
            self.analyse_btn.configure(state="disabled")
            self.live_btn.configure(state="disabled")
            self._status_var.set("Stopped")

    def _analyse(self):
        # Block if YOLO not ready yet
        if not _YOLO_READY:
            self._status_var.set("⏳ YOLO still loading — please wait…")
            return

        if _YOLO_MODEL is None:
            messagebox.showerror(
                "YOLO not available",
                f"Model not found at:\n{YOLO_MODEL_PATH}\n\n"
                "Please check the path and restart.",
                parent=self.root)
            return

        with self._frame_lock:
            frame = (self._latest_frame.copy()
                     if self._latest_frame is not None else None)
        if frame is None:
            messagebox.showwarning("No frame",
                                   "No frame captured yet — try again.",
                                   parent=self.root)
            return

        self._status_var.set("Running YOLO → DoG pipeline…")
        self.analyse_btn.configure(state="disabled")
        self.live_btn.configure(state="disabled")
        self.save_btn.configure(state="disabled")

        def _worker():
            result = run_pipeline(frame)
            self.root.after(0, lambda: self._on_done(result))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_done(self, result):
        if result is None:
            # YOLO found no electrode tip
            self._status_var.set(
                "❌ No electrode tip detected — reposition camera and try again")
            self.analyse_btn.configure(state="normal")

            # Flash red overlay on canvas for 1.5 s
            cw = self.cam_canvas.winfo_width()
            ch = self.cam_canvas.winfo_height()
            self.cam_canvas.create_rectangle(
                0, 0, cw, ch, fill="#ff2222", stipple="gray25",
                tags="err_overlay")
            self.cam_canvas.create_text(
                cw // 2, ch // 2,
                text="No tip detected\nReposition camera",
                fill="white", font=("Consolas", 18, "bold"),
                justify="center", tags="err_overlay")
            self.root.after(1500,
                            lambda: self.cam_canvas.delete("err_overlay"))
            return

        with self._result_lock:
            self._result_frame = result["vis"]
            self._show_result  = True

        self._update_result_panel(result)
        self._status_var.set(
            f"Done — {result['state']}  |  "
            f"tip r={result['r']}px  |  "
            f"{result['n_defects']} defect(s)  |  "
            f"{result['ratio']*100:.2f}% area")
        self.analyse_btn.configure(state="normal")
        self.live_btn.configure(state="normal")
        self.save_btn.configure(state="normal")

        self._last_result = {
            "timestamp":    datetime.datetime.now().isoformat(timespec="seconds"),
            "state":        result["state"],
            "score":        result["score"],
            "n_defects":    result["n_defects"],
            "defect_ratio": round(result["ratio"] * 100, 3),
            "blur_score":   round(result["blur"], 1),
            "brightness":   round(result["bright"], 1),
            "qc_pass":      result["qc_ok"],
            "tip_cx":       result["cx"],
            "tip_cy":       result["cy"],
            "tip_r":        result["r"],
        }

    def _save_report(self):
        if self._last_result is None:
            messagebox.showwarning("Nothing to save",
                                   "Run an analysis first.",
                                   parent=self.root)
            return
        ts        = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        state     = self._last_result["state"]
        base_name = f"EHM_{ts}_{state}"

        with self._result_lock:
            frame = (self._result_frame.copy()
                     if self._result_frame is not None else None)
        img_path = os.path.join(OUTPUT_DIR, f"{base_name}.png")
        if frame is not None:
            cv2.imwrite(img_path, frame)

        report = dict(self._last_result)
        report["image_file"] = os.path.basename(img_path)

        json_path = os.path.join(OUTPUT_DIR, f"{base_name}.json")
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)

        csv_path     = os.path.join(OUTPUT_DIR, "ehm_log.csv")
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(report.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(report)

        self._status_var.set(
            f"Saved → {base_name}.png / .json | Log: ehm_log.csv")
        messagebox.showinfo("Saved",
            f"Image:   {base_name}.png\n"
            f"Report:  {base_name}.json\n"
            f"CSV log: ehm_log.csv\n\n"
            f"Folder:\n{OUTPUT_DIR}", parent=self.root)

    def _back_to_live(self):
        self._show_result = False
        self.live_btn.configure(state="disabled")
        self._status_var.set("Live view  —  click Analyse to inspect next frame")

    # ─── Acquisition loop ─────────────────────
    def _acquire_loop(self):
        h = ia = None
        try:
            from harvesters.core import Harvester
            h = Harvester()
            h.add_file(self.cam_url.get())
            h.update()
            if not h.device_info_list:
                self.root.after(0, lambda: self._status_var.set(
                    "Error: no devices found"))
                self._reset_stream()
                return

            ia = h.create(0)
            try:
                ia.remote_device.node_map.PixelFormat.value = "Mono8"
            except Exception:
                pass
            ia.start_acquisition()

            while self.stream_active:
                with ia.fetch() as buf:
                    comp = buf.payload.components[0]
                    try:
                        W, H = comp.width, comp.height
                    except Exception:
                        W, H = FRAME_W, FRAME_H
                    raw     = comp.data.reshape(H, W)
                    resized = cv2.resize(raw, (FRAME_W, FRAME_H))
                    with self._frame_lock:
                        self._latest_frame = resized.copy()

        except ImportError:
            self.root.after(0, lambda: self._status_var.set(
                "Error: 'harvesters' not installed"))
            self._reset_stream()
        except Exception as e:
            msg = str(e)[:80]
            self.root.after(0, lambda: self._status_var.set(f"Error: {msg}"))
            self._reset_stream()
        finally:
            try:
                if ia:
                    ia.stop_acquisition()
                    ia.destroy()
            except Exception:
                pass
            try:
                if h:
                    h.reset()
            except Exception:
                pass

    def _reset_stream(self):
        self.stream_active = False
        self.root.after(0, lambda: (
            self.start_btn.configure(text="▶  Start Camera", bg=ACCENT),
            self.analyse_btn.configure(state="disabled"),
        ))

    # ─── Display loop ─────────────────────────
    def _refresh_display(self):
        try:
            with self._result_lock:
                show_result  = self._show_result
                result_frame = self._result_frame

            if show_result and result_frame is not None:
                display_bgr = result_frame
            else:
                with self._frame_lock:
                    raw = self._latest_frame
                display_bgr = (cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
                               if raw is not None else None)

            if display_bgr is not None:
                cw = self.cam_canvas.winfo_width()
                ch = self.cam_canvas.winfo_height()
                if cw > 10 and ch > 10:
                    ih, iw = display_bgr.shape[:2]
                    ratio  = min(cw / iw, ch / ih)
                    nw     = max(1, int(iw * ratio))
                    nh     = max(1, int(ih * ratio))
                    ox, oy = (cw - nw) // 2, (ch - nh) // 2
                    self._disp_scale  = ratio
                    self._disp_offset = (ox, oy)

                    resized = cv2.resize(display_bgr, (nw, nh),
                                        interpolation=cv2.INTER_LINEAR)
                    rgb    = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    imgtk  = ImageTk.PhotoImage(image=Image.fromarray(rgb))
                    self._imgtk_ref = imgtk

                    if self._canvas_img_id is None:
                        self._canvas_img_id = self.cam_canvas.create_image(
                            ox, oy, anchor="nw", image=imgtk)
                    else:
                        self.cam_canvas.coords(self._canvas_img_id, ox, oy)
                        self.cam_canvas.itemconfig(
                            self._canvas_img_id, image=imgtk)

                    self._ts_label.configure(
                        text=f"Frame: "
                             f"{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}")
        finally:
            if self.stream_active:
                self.root.after(33, self._refresh_display)


# ─────────────────── ENTRY ────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = GigieEHM(root)
    root.mainloop()