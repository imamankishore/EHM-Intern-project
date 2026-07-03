"""
Gigie Camera Viewer — EHM Edition v7 (Single-Shot Dual Dashboard)
------------------------------------------------------------------
Key behaviour change from v5:
  - Auto mode: ONE analysis per electrode insertion, no continuous scanning
  - State machine: WAITING → (tip stable) → ANALYSE ONCE → LOCKED → (tip gone) → WAITING
  - After both electrodes are scanned, a side-by-side dashboard is shown
  - Manual "Analyse" button still works as before (one-shot on demand)
  - Results auto-saved to OUTPUT_DIR (PNG + JSON + CSV log)

v7.1 fix: Electrode 2 card was getting clipped at the bottom of the right
panel on smaller/default window heights. Fixed by (1) increasing default
window height + setting a sane minsize, and (2) wrapping the two
ElectrodeCard widgets in a scrollable canvas so they are never cut off
regardless of window size.

v7.2 fix: Small/faint defects were being missed by the pipeline. Tuned for
better small-defect sensitivity:
  - Higher DoG working resolution (480x360 instead of 320x240) so small
    defects don't get blurred away by downsampling before detection.
  - Added a finer foreground sigma (0.5) to the multi-scale DoG bank so
    sub-pixel-scale blobs produce a stronger response.
  - Lowered min_defect_px (15 -> 8) and the area floor in
    _extract_defects (20 -> 8) so small contours aren't auto-rejected.
  - Lowered final_binary_percentile (75 -> 62) so weaker-voted (smaller /
    fainter) heatmap regions survive into the final binary mask.
  Expect more sensitivity to noise as a tradeoff — solidity/area checks
  are left in place to keep false positives in check.
"""

import os, csv, json, threading, datetime, math
import numpy as np
import cv2
import tkinter as tk
from tkinter import messagebox, filedialog
from PIL import Image, ImageTk
import logging

logging.getLogger("harvesters").setLevel(logging.ERROR)

# ── YOLO ──────────────────────────────────────────────────────────────────────
YOLO_MODEL_PATH = r"C:\Users\itsam\OneDrive\Desktop\electrode\gigi\best.pt"
_YOLO_MODEL = None
_YOLO_LOCK  = threading.Lock()
_YOLO_READY = False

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

threading.Thread(target=_load_yolo, daemon=True).start()

# ── PALETTE ───────────────────────────────────────────────────────────────────
BG        = "#050d1a"
PANEL     = "#0b1929"
CARD      = "#0f2035"
CARD2     = "#0a1c30"
BORDER    = "#1a3a5c"
COPPER    = "#c8692a"
COPPER_LT = "#d97734"
TEAL      = "#00bcd4"
TEXT      = "#d0dce8"
MUTED     = "#4a6a8a"
GOOD      = "#00e676"
WARN      = "#ffb300"
BAD       = "#f44336"
AUTO_CLR  = "#b388ff"
E1_CLR    = "#4fc3f7"   # light blue — electrode 1 accent
E2_CLR    = "#f48fb1"   # light pink — electrode 2 accent

FONT_MONO    = ("Consolas", 10)
FONT_MONO_SM = ("Consolas", 9)
FONT_MONO_LG = ("Consolas", 20, "bold")
FONT_BODY    = ("Segoe UI", 10)
FONT_BODY_SM = ("Segoe UI", 9)
FONT_TITLE   = ("Consolas", 13, "bold")

# ── PIPELINE CONFIG ───────────────────────────────────────────────────────────
APP_TITLE  = "Gigie  ·  EHM v7  (Dual)"
FRAME_W, FRAME_H = 640, 480
# v7.2: bumped DoG working resolution up from 320x240 so small defects
# survive the downsample step instead of being blurred away.
_DOG_W, _DOG_H   = 480, 360
OUTPUT_DIR = r"C:\Users\itsam\Downloads\gigi"

CFG = {
    "blur_threshold": 30, "min_brightness": 20, "max_brightness": 235,
    # v7.2: added a finer foreground sigma (0.5) so small/faint defects
    # produce a stronger differential response in the DoG bank.
    "sigmas_f": [0.5, 0.7, 1.0, 2.5],
    "sigmas_b": [20.0, 35.0, 50.0],
    "ka": 2.0,
    # v7.2: lowered from 15 -> 8 so small defects aren't filtered out
    "min_defect_px": 8,
    "px_per_mm": 10.0,
    "min_solidity": 0.15,
    "edge_margin_frac": 0.08,
    # v7.2: lowered from 75 -> 62 so weaker-voted (smaller/fainter)
    # regions survive into the final binary mask
    "final_binary_percentile": 62,
    # State machine tuning
    "presence_confirm_frames": 2,   # ticks tip must be present before locking in
    "absence_confirm_frames":  2,   # ticks tip must be absent before resetting
}

# ── PIPELINE ──────────────────────────────────────────────────────────────────
def detect_tip_yolo(gray):
    model = _load_yolo()
    if model is None:
        return None
    try:
        h, w = gray.shape
        bgr  = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        result = model(bgr, verbose=False)[0]
        if result.masks is None or len(result.masks) == 0:
            return None
        best_i = int(result.boxes.conf.cpu().numpy().argmax())
        seg    = result.masks.data[best_i].cpu().numpy()
        seg    = cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
        tip_mask = (seg > 0.5).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(tip_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        biggest = max(cnts, key=cv2.contourArea)
        (cx, cy), r = cv2.minEnclosingCircle(biggest)
        return tip_mask, int(cx), int(cy), int(r)
    except Exception as e:
        print(f"[EHM] YOLO inference error: {e}")
        return None

def _quality_gate(gray):
    blur   = cv2.Laplacian(gray, cv2.CV_64F).var()
    bright = float(gray.mean())
    ok = (blur >= CFG["blur_threshold"]
          and CFG["min_brightness"] <= bright <= CFG["max_brightness"])
    return ok, blur, bright

def _histogram_stretch(gray):
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

def _multiscale_dog(gray):
    small = cv2.resize(gray, (_DOG_W, _DOG_H), interpolation=cv2.INTER_AREA)
    diffs = []
    for sf in CFG["sigmas_f"]:
        fg = cv2.GaussianBlur(small, (0, 0), sf)
        for sb in CFG["sigmas_b"]:
            bg   = cv2.GaussianBlur(small, (0, 0), sb)
            diff = cv2.subtract(bg, fg)
            diff_n = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            diffs.append((sf, sb, diff_n))
    return diffs

def _binarize(diffs):
    maps = []
    for sf, sb, diff in diffs:
        t1 = max(float(diff.mean()), 1.0)
        for n in range(1, 4):
            t = (2 ** (n - 1)) * t1
            if t > diff.max(): break
            _, bmap = cv2.threshold(diff, t, 255, cv2.THRESH_BINARY)
            maps.append((sf, sb, t, bmap))
    return maps

def _vote_heatmap(binary_maps, shape):
    H, W  = shape
    heat  = np.zeros((_DOG_H, _DOG_W), dtype=np.float32)
    half_min = max(CFG["min_defect_px"] // 4, 3)
    for sf, sb, t, bmap in binary_maps:
        area_thresh = max(CFG["ka"] * (sf / (t + 1e-6)), half_min)
        cnts, _ = cv2.findContours(bmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros((_DOG_H, _DOG_W), dtype=np.uint8)
        for c in cnts:
            if cv2.contourArea(c) >= area_thresh:
                cv2.drawContours(mask, [c], -1, 255, -1)
        heat += mask.astype(np.float32) / 255.0
    return cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)

def _final_binary(heat):
    heat_n  = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    nonzero = heat_n[heat_n > 0]
    if len(nonzero) == 0:
        return np.zeros_like(heat_n), heat_n
    p = np.percentile(nonzero, CFG["final_binary_percentile"])
    _, fb = cv2.threshold(heat_n, p, 255, cv2.THRESH_BINARY)
    return fb.astype(np.uint8), heat_n

def _extract_defects(final_bin, gray, tip_mask, dist_map):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(final_bin, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    defects = []
    for c in cnts:
        area        = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        aspect      = max(w, h) / (min(w, h) + 1e-6)
        # v7.2: lowered the small-area cutoff from 20 -> 8 so small
        # defects aren't automatically discarded here.
        if area < 8 and aspect < 4: continue
        hull      = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        solidity  = area / (hull_area + 1e-6)
        if solidity < CFG["min_solidity"] and aspect < 5:
            continue
        M = cv2.moments(c)
        cx_d = int(M["m10"]/M["m00"]) if M["m00"] > 0 else x+w//2
        cy_d = int(M["m01"]/M["m00"]) if M["m00"] > 0 else y+h//2
        if dist_map[cy_d, cx_d] < 0.08 * dist_map.max(): continue
        mask_d = np.zeros_like(gray)
        cv2.drawContours(mask_d, [c], -1, 255, -1)
        mean_int  = float(cv2.mean(gray, mask=mask_d)[0])
        perim     = cv2.arcLength(c, True)
        roundness = 4 * np.pi * area / (perim**2 + 1e-6)
        area_mm2  = area / (CFG["px_per_mm"]**2)
        defects.append({"contour": c, "area_px": area, "area_mm2": area_mm2,
                        "roundness": roundness, "mean_int": mean_int, "solidity": solidity})
    return defects

def _health_decision(defects, tip_area_px):
    total_area   = sum(d["area_px"] for d in defects)
    defect_ratio = total_area / max(tip_area_px, 1)
    n = len(defects)
    if defect_ratio < 0.03:
        state = "GOOD";    score = max(75, int(100 - defect_ratio * 500))
    elif defect_ratio < 0.12:
        state = "MONITOR"; score = max(20, int(65 - defect_ratio * 600))
    else:
        state = "REPLACE"; score = max(0,  int(20 - defect_ratio * 200))
    return state, score, n, defect_ratio

def run_pipeline(frame_gray):
    qc_ok, blur, bright = _quality_gate(frame_gray)
    h, w = frame_gray.shape
    yolo_result = detect_tip_yolo(frame_gray)
    if yolo_result is None:
        return None
    tip_mask, cx, cy, r = yolo_result
    masked_gray = cv2.bitwise_and(frame_gray, frame_gray, mask=tip_mask)
    tip_area_px = int(np.sum(tip_mask > 0))
    dist_map    = cv2.distanceTransform(tip_mask, cv2.DIST_L2, 5)
    stretched   = _histogram_stretch(masked_gray)
    diffs       = _multiscale_dog(stretched)
    bmaps       = _binarize(diffs)
    heat        = _vote_heatmap(bmaps, (h, w))
    heat        = cv2.bitwise_and(heat, heat, mask=tip_mask)
    fb, heat_n  = _final_binary(heat)
    fb          = cv2.bitwise_and(fb, fb, mask=tip_mask)
    defects     = _extract_defects(fb, frame_gray, tip_mask, dist_map)
    state, score, n, ratio = _health_decision(defects, tip_area_px)
    vis = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
    outside = cv2.bitwise_not(tip_mask)
    vis[outside > 0] = (vis[outside > 0] * 0.30).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_n, cv2.COLORMAP_JET)
    heat_color[tip_mask == 0] = 0
    vis = cv2.addWeighted(vis, 0.60, heat_color, 0.40, 0)
    ring_color = {"GOOD": (0, 230, 118), "MONITOR": (0, 215, 255), "REPLACE": (82, 82, 255)}[state]
    cnts2, _ = cv2.findContours(tip_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts2, -1, ring_color, 3)
    cv2.circle(vis, (cx, cy), 5, ring_color, -1)
    cv2.putText(vis, f"YOLO  r={r}px", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ring_color, 2)
    for d in defects:
        cv2.drawContours(vis, [d["contour"]], -1, ring_color, 2)
    return {"vis": vis, "state": state, "score": score, "n_defects": n,
            "ratio": ratio, "qc_ok": qc_ok, "blur": blur, "bright": bright,
            "cx": cx, "cy": cy, "r": r}

# ── HELPERS ───────────────────────────────────────────────────────────────────
def _make_btn(parent, text, cmd, bg=CARD, fg=TEXT,
              font=FONT_BODY, state="normal", pad_x=14, pad_y=6):
    b = tk.Button(parent, text=text, command=cmd,
                  bg=bg, fg=fg, font=font,
                  relief="flat", bd=0,
                  padx=pad_x, pady=pad_y,
                  activebackground=COPPER_LT, activeforeground="#fff",
                  cursor="hand2", state=state,
                  highlightthickness=1, highlightbackground=BORDER,
                  highlightcolor=COPPER)
    return b

def _state_color(state):
    return {"GOOD": GOOD, "MONITOR": WARN, "REPLACE": BAD}.get(state, MUTED)

# ── ELECTRODE CARD WIDGET ─────────────────────────────────────────────────────
class ElectrodeCard:
    """Compact score + metrics card for one electrode."""
    THUMB_W, THUMB_H = 200, 130   # slightly reduced height so both cards fit comfortably

    def __init__(self, parent, label_text, accent_color):
        self.accent = accent_color
        self.frame = tk.Frame(parent, bg=CARD2,
                              highlightthickness=1,
                              highlightbackground=accent_color)
        # Header
        hdr = tk.Frame(self.frame, bg=accent_color)
        hdr.pack(fill="x")
        tk.Label(hdr, text=label_text, font=("Consolas", 10, "bold"),
                 bg=accent_color, fg=BG, padx=10, pady=4).pack(side="left")
        self._ts_lbl = tk.Label(hdr, text="", font=("Consolas", 8),
                                bg=accent_color, fg=BG)
        self._ts_lbl.pack(side="right", padx=8)

        # Arc + state row
        mid = tk.Frame(self.frame, bg=CARD2)
        mid.pack(fill="x", padx=10, pady=8)

        self._arc_canvas = tk.Canvas(mid, width=90, height=90,
                                     bg=CARD2, highlightthickness=0)
        self._arc_canvas.pack(side="left")
        self._draw_arc(None, MUTED)

        right = tk.Frame(mid, bg=CARD2)
        right.pack(side="left", padx=(10, 0), fill="both", expand=True)

        self._state_var = tk.StringVar(value="PENDING")
        tk.Label(right, textvariable=self._state_var,
                 font=("Consolas", 16, "bold"),
                 bg=CARD2, fg=MUTED).pack(anchor="w")

        self._ratio_var = tk.StringVar(value="Defect: —")
        tk.Label(right, textvariable=self._ratio_var,
                 font=FONT_MONO_SM, bg=CARD2, fg=TEXT).pack(anchor="w", pady=(4, 0))

        self._defect_var = tk.StringVar(value="Count:  —")
        tk.Label(right, textvariable=self._defect_var,
                 font=FONT_MONO_SM, bg=CARD2, fg=TEXT).pack(anchor="w")

        self._tip_var = tk.StringVar(value="Tip r:  —")
        tk.Label(right, textvariable=self._tip_var,
                 font=FONT_MONO_SM, bg=CARD2, fg=TEXT).pack(anchor="w")

        self._qc_var = tk.StringVar(value="QC:     —")
        tk.Label(right, textvariable=self._qc_var,
                 font=FONT_MONO_SM, bg=CARD2, fg=TEXT).pack(anchor="w")

        # Bottom thumbnail
        self._thumb_canvas = tk.Canvas(self.frame, width=self.THUMB_W, height=self.THUMB_H,
                                       bg="#020810", highlightthickness=0)
        self._thumb_canvas.pack(padx=10, pady=(0, 10))
        self._thumb_canvas.create_text(self.THUMB_W // 2, self.THUMB_H // 2,
                                       text="awaiting scan",
                                       font=FONT_MONO_SM, fill=MUTED)
        self._imgtk = None

        self._state_label_widget = right.winfo_children()[0]  # the state label

    def _draw_arc(self, score, color):
        c = self._arc_canvas
        c.delete("all")
        cx, cy, r = 45, 45, 36
        c.create_arc(cx-r, cy-r, cx+r, cy+r,
                     start=0, extent=359.9,
                     style="arc", outline="#0d2a3a", width=7)
        if score is not None:
            extent = (score / 100) * 359.9
            if extent > 0:
                c.create_arc(cx-r, cy-r, cx+r, cy+r,
                             start=90, extent=-extent,
                             style="arc", outline=color, width=7)
        c.create_oval(cx-26, cy-26, cx+26, cy+26, fill=CARD2, outline="")
        c.create_text(cx, cy-5, text=str(score) if score is not None else "—",
                      font=("Consolas", 14, "bold"), fill=TEXT)
        c.create_text(cx, cy+10, text="/100", font=("Consolas", 7), fill=MUTED)

    def update(self, record, vis_bgr):
        """Fill card with committed result."""
        state = record["state"]
        score = record["score"]
        color = _state_color(state)

        self._state_var.set(state)
        self._state_label_widget.configure(fg=color)
        self._draw_arc(score, color)
        self.frame.configure(highlightbackground=color)

        self._ratio_var.set(f"Defect: {record['defect_ratio']:.2f}%")
        self._defect_var.set(f"Count:  {record['n_defects']}")
        self._tip_var.set(f"Tip r:  {record['tip_r']} px")
        self._qc_var.set(f"QC:     {'PASS ✓' if record['qc_pass'] else 'FAIL ✗'}")
        self._ts_lbl.configure(text=record["timestamp"][11:])  # just HH:MM:SS

        # Thumbnail
        if vis_bgr is not None:
            h, w = vis_bgr.shape[:2]
            tw, th = self.THUMB_W, self.THUMB_H
            ratio  = min(tw/w, th/h)
            nw, nh = max(1, int(w*ratio)), max(1, int(h*ratio))
            resized = cv2.resize(vis_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            self._imgtk = imgtk
            self._thumb_canvas.delete("all")
            ox, oy = (tw-nw)//2, (th-nh)//2
            self._thumb_canvas.create_image(ox, oy, anchor="nw", image=imgtk)

    def reset(self):
        self._state_var.set("PENDING")
        self._state_label_widget.configure(fg=MUTED)
        self._draw_arc(None, MUTED)
        self.frame.configure(highlightbackground=self.accent)
        self._ratio_var.set("Defect: —")
        self._defect_var.set("Count:  —")
        self._tip_var.set("Tip r:  —")
        self._qc_var.set("QC:     —")
        self._ts_lbl.configure(text="")
        self._thumb_canvas.delete("all")
        self._thumb_canvas.create_text(self.THUMB_W // 2, self.THUMB_H // 2,
                                       text="awaiting scan",
                                       font=FONT_MONO_SM, fill=MUTED)
        self._imgtk = None

# ── GUI ───────────────────────────────────────────────────────────────────────
class GigieEHM:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1260x860")
        self.root.minsize(1100, 760)
        self.root.configure(bg=BG)
        self.root.resizable(True, True)

        self.cam_url       = tk.StringVar()
        self.stream_active = False
        self._latest_frame = None
        self._frame_lock   = threading.Lock()
        self._imgtk_ref    = None
        self._result_frame = None   # BGR frame to show in feed instead of live
        self._show_result  = False
        self._result_lock  = threading.Lock()
        self._disp_offset  = (0, 0)
        self._disp_scale   = 1.0

        # ── pipeline throttle ─────────────────────────────────────────────────
        self._pipeline_busy = False
        self._pipeline_lock = threading.Lock()

        # ── Auto single-shot state machine ────────────────────────────────────
        # WAITING  → no electrode in frame (or just removed)
        # CONFIRM  → tip seen, counting confirmation ticks
        # LOCKED   → analysis committed, waiting for tip to leave
        self._auto_active    = False
        self._scan_state     = "WAITING"   # WAITING | CONFIRM | LOCKED
        self._present_streak = 0
        self._absent_streak  = 0
        self._auto_interval  = tk.IntVar(value=2)   # seconds between ticks

        # ── Electrode slot: 0 = filling slot 1, 1 = filling slot 2, 2 = done ─
        self._current_slot   = 0           # which slot are we filling next (0 or 1)
        self._slot_records   = [None, None]   # committed result dicts
        self._slot_vis       = [None, None]   # committed BGR vis frames

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        self._build_ui()
        self._poll_yolo_ready()

    # ── YOLO readiness ────────────────────────────────────────────────────────
    def _poll_yolo_ready(self):
        if _YOLO_READY:
            msg = ("YOLO ready ✓  —  start camera to begin"
                   if _YOLO_MODEL else
                   "⚠  YOLO model not found — check path in script")
            self._set_status(msg)
            if _YOLO_MODEL:
                self._yolo_dot.configure(bg=GOOD)
        else:
            self._set_status("Loading YOLO model…")
            self.root.after(500, self._poll_yolo_ready)

    # ── TOP BAR ───────────────────────────────────────────────────────────────
    def _build_ui(self):
        top = tk.Frame(self.root, bg=PANEL, height=46)
        top.pack(fill="x")
        top.pack_propagate(False)

        hex_canvas = tk.Canvas(top, width=32, height=32, bg=PANEL, highlightthickness=0)
        hex_canvas.pack(side="left", padx=(14, 0), pady=7)
        pts = []
        for i in range(6):
            a = math.radians(60*i - 30)
            pts += [16 + 13*math.cos(a), 16 + 13*math.sin(a)]
        hex_canvas.create_polygon(pts, outline=COPPER, fill=CARD, width=2)
        hex_canvas.create_oval(11, 11, 21, 21, fill=COPPER, outline="")
        hex_canvas.create_oval(14, 14, 18, 18, fill=BG, outline="")

        tk.Label(top, text="GIGIE  ·  EHM v7",
                 font=FONT_TITLE, bg=PANEL, fg=COPPER).pack(side="left", padx=(8, 2))
        tk.Label(top, text="Dual-Electrode Monitor",
                 font=FONT_BODY_SM, bg=PANEL, fg=MUTED).pack(side="left", padx=(0, 20))

        yolo_frame = tk.Frame(top, bg="#0a1e0a",
                              highlightthickness=1, highlightbackground="#1a4a1a")
        yolo_frame.pack(side="right", padx=14, pady=10)
        self._yolo_dot = tk.Label(yolo_frame, width=2, bg=WARN, relief="flat")
        self._yolo_dot.pack(side="left", padx=(6, 4), pady=4)
        tk.Label(yolo_frame, text="YOLO",
                 font=FONT_MONO_SM, bg="#0a1e0a", fg="#64dd64").pack(side="left", padx=(0, 8), pady=4)

        self._status_var = tk.StringVar(value="Loading YOLO model…")
        tk.Label(top, textvariable=self._status_var,
                 font=FONT_MONO_SM, bg=PANEL, fg=MUTED).pack(side="right", padx=(0, 6))

        # ── CTRL BAR ──────────────────────────────────────────────────────────
        ctrl = tk.Frame(self.root, bg="#081422",
                        highlightthickness=1, highlightbackground=BORDER)
        ctrl.pack(fill="x")

        tk.Label(ctrl, text="GenTL .cti", font=FONT_MONO_SM,
                 bg="#081422", fg=MUTED).pack(side="left", padx=(14, 6), pady=8)

        entry = tk.Entry(ctrl, textvariable=self.cam_url, width=44,
                         font=FONT_MONO_SM, bg="#040d18", fg=TEXT,
                         insertbackground=COPPER, relief="flat",
                         highlightthickness=1, highlightbackground=BORDER,
                         highlightcolor=COPPER)
        entry.pack(side="left", padx=(0, 6), ipady=4)

        _make_btn(ctrl, "Browse…", self._browse_cti, bg=CARD, fg=TEXT).pack(side="left", padx=3)

        self.start_btn = _make_btn(ctrl, "▶  Start camera", self._toggle_stream,
                                   bg=COPPER, fg="#fff")
        self.start_btn.pack(side="left", padx=3)

        self.analyse_btn = _make_btn(ctrl, "⬡  Analyse now", self._analyse,
                                     bg="#0d3d4a", fg=TEAL, state="disabled")
        self.analyse_btn.configure(highlightbackground=TEAL)
        self.analyse_btn.pack(side="left", padx=3)

        self.auto_btn = _make_btn(ctrl, "⟳  Auto: OFF", self._toggle_auto,
                                  bg="#1a0a30", fg=AUTO_CLR, state="disabled")
        self.auto_btn.configure(highlightbackground=AUTO_CLR)
        self.auto_btn.pack(side="left", padx=3)

        tk.Label(ctrl, text="Tick:", font=FONT_MONO_SM,
                 bg="#081422", fg=MUTED).pack(side="left", padx=(10, 2))
        self._interval_lbl = tk.Label(ctrl, text="2 s", font=FONT_MONO_SM,
                                      bg="#081422", fg=AUTO_CLR, width=4)
        self._interval_lbl.pack(side="left")
        tk.Scale(ctrl, variable=self._auto_interval, from_=1, to=10,
                 orient="horizontal", length=80, showvalue=False,
                 bg="#081422", fg=AUTO_CLR, troughcolor="#1a0a30",
                 highlightthickness=0,
                 command=lambda v: self._interval_lbl.configure(
                     text=f"{int(float(v))} s")).pack(side="left", padx=(2, 6))

        self.reset_btn = _make_btn(ctrl, "↺  Reset slots", self._reset_slots,
                                   bg="#1a1a0a", fg=WARN, state="disabled")
        self.reset_btn.configure(highlightbackground=WARN)
        self.reset_btn.pack(side="left", padx=3)

        self.save_btn = _make_btn(ctrl, "⬇  Save both", self._save_report,
                                  bg="#0a2a15", fg=GOOD, state="disabled")
        self.save_btn.configure(highlightbackground="#1a5a2a")
        self.save_btn.pack(side="left", padx=3)

        # ── MAIN AREA ─────────────────────────────────────────────────────────
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True)

        # Camera feed (left, grows)
        feed_wrap = tk.Frame(main, bg="#020810",
                             highlightthickness=1, highlightbackground=BORDER)
        feed_wrap.pack(side="left", fill="both", expand=True, padx=(10, 4), pady=10)
        self.cam_canvas = tk.Canvas(feed_wrap, bg="#020810", highlightthickness=0)
        self.cam_canvas.pack(fill="both", expand=True)
        self._canvas_img_id = None
        self._draw_idle_grid()

        # Right panel: scan status + two electrode cards
        right = tk.Frame(main, bg=PANEL, width=310,
                         highlightthickness=1, highlightbackground=BORDER)
        right.pack(side="right", fill="y", padx=(4, 10), pady=10)
        right.pack_propagate(False)
        self._build_right_panel(right)

        # Status bar
        sbar = tk.Frame(self.root, bg="#030c15", height=28)
        sbar.pack(fill="x")
        sbar.pack_propagate(False)
        self._ts_label = tk.Label(sbar, text="Frame: —",
                                  bg="#030c15", fg="#1a4a6a", font=FONT_MONO_SM)
        self._ts_label.pack(side="right", padx=14)
        self._auto_badge = tk.Label(sbar, text="", bg="#030c15",
                                    fg=AUTO_CLR, font=("Consolas", 9, "bold"))
        self._auto_badge.pack(side="right", padx=8)
        tk.Label(sbar,
                 text="Auto mode: electrode in → scan once → remove → scan next",
                 bg="#030c15", fg="#2a4a6a", font=FONT_MONO_SM).pack(side="left", padx=14)

    # ── RIGHT PANEL ───────────────────────────────────────────────────────────
    def _build_right_panel(self, p):
        tk.Label(p, text="E L E C T R O D E   S C A N S",
                 font=("Consolas", 8, "bold"), bg=PANEL, fg=COPPER).pack(pady=(14, 6))
        tk.Frame(p, bg=BORDER, height=1).pack(fill="x", padx=12)

        # Scan status
        self._scan_status_var = tk.StringVar(value="Start camera & enable Auto")
        tk.Label(p, textvariable=self._scan_status_var,
                 font=("Consolas", 9, "bold"), bg=PANEL, fg=AUTO_CLR,
                 wraplength=285, justify="center").pack(pady=(10, 8))

        # Slot indicator dots
        dot_row = tk.Frame(p, bg=PANEL)
        dot_row.pack()
        self._slot_dots = []
        for i in range(2):
            d = tk.Label(dot_row, text=f"  E{i+1}  ", font=("Consolas", 9, "bold"),
                         bg="#1a1a2a", fg=MUTED, relief="flat", padx=4, pady=2)
            d.pack(side="left", padx=4)
            self._slot_dots.append(d)

        tk.Frame(p, bg=BORDER, height=1).pack(fill="x", padx=12, pady=8)

        # ── Scrollable area for the two electrode cards ────────────────────────
        # This guarantees both cards remain fully visible/reachable even if the
        # window is resized smaller than the natural content height.
        sc_wrap = tk.Frame(p, bg=PANEL)
        sc_wrap.pack(fill="both", expand=True, padx=8)

        sc_canvas = tk.Canvas(sc_wrap, bg=PANEL, highlightthickness=0)
        scrollbar = tk.Scrollbar(sc_wrap, orient="vertical", command=sc_canvas.yview,
                                 bg=PANEL, troughcolor=PANEL)
        cards_frame = tk.Frame(sc_canvas, bg=PANEL)

        cards_frame.bind(
            "<Configure>",
            lambda e: sc_canvas.configure(scrollregion=sc_canvas.bbox("all"))
        )
        cards_window = sc_canvas.create_window((0, 0), window=cards_frame, anchor="nw")

        def _sync_width(event):
            # keep inner frame the same width as the canvas viewport
            sc_canvas.itemconfig(cards_window, width=event.width)
        sc_canvas.bind("<Configure>", _sync_width)

        sc_canvas.configure(yscrollcommand=scrollbar.set)
        sc_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def _on_mousewheel(event):
            sc_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        # Bind wheel scrolling only while hovering this panel (avoid hijacking
        # scroll globally across the whole app window)
        sc_canvas.bind("<Enter>", lambda e: sc_canvas.bind_all("<MouseWheel>", _on_mousewheel))
        sc_canvas.bind("<Leave>", lambda e: sc_canvas.unbind_all("<MouseWheel>"))

        self._cards = [
            ElectrodeCard(cards_frame, "ELECTRODE 1", E1_CLR),
            ElectrodeCard(cards_frame, "ELECTRODE 2", E2_CLR),
        ]
        self._cards[0].frame.pack(fill="x", pady=(0, 6))
        self._cards[1].frame.pack(fill="x", pady=(0, 6))

        tk.Frame(p, bg=BORDER, height=1).pack(fill="x", padx=12, pady=6)

        # Comparison line
        self._compare_var = tk.StringVar(value="")
        tk.Label(p, textvariable=self._compare_var,
                 font=FONT_BODY_SM, bg=PANEL, fg=TEXT,
                 wraplength=285, justify="left").pack(fill="x", padx=14, pady=(0, 10))

        self._update_slot_indicators()

    def _update_slot_indicators(self):
        for i, dot in enumerate(self._slot_dots):
            if self._slot_records[i] is not None:
                color = _state_color(self._slot_records[i]["state"])
                dot.configure(bg=color, fg=BG)
            elif i == self._current_slot and self._auto_active:
                dot.configure(bg=AUTO_CLR, fg=BG)
            else:
                dot.configure(bg="#1a1a2a", fg=MUTED)

    # ── IDLE GRID ─────────────────────────────────────────────────────────────
    def _draw_idle_grid(self):
        self.cam_canvas.delete("grid")
        w = self.cam_canvas.winfo_width()  or 800
        h = self.cam_canvas.winfo_height() or 560
        step = 32
        for x in range(0, w, step):
            self.cam_canvas.create_line(x, 0, x, h, fill="#0a1e30", width=1, tags="grid")
        for y in range(0, h, step):
            self.cam_canvas.create_line(0, y, w, y, fill="#0a1e30", width=1, tags="grid")
        self.cam_canvas.create_text(w//2, h//2, text="Start camera to begin",
                                    font=FONT_MONO, fill="#1a3a5a", tags="grid")

    # ── AUTO MODE ─────────────────────────────────────────────────────────────
    def _toggle_auto(self):
        if not self.stream_active:
            return
        self._auto_active = not self._auto_active
        if self._auto_active:
            self._scan_state     = "WAITING"
            self._present_streak = 0
            self._absent_streak  = 0
            self._scan_status_var.set(
                f"Waiting for electrode {self._current_slot + 1}…")
            self.auto_btn.configure(text="⟳  Auto: ON", bg="#2a0a50", fg=AUTO_CLR)
            self._auto_badge.configure(text="AUTO ●")
            self._set_status(f"Auto-scan ON — presenting electrode {self._current_slot + 1}")
            self._update_slot_indicators()
            self.root.after(200, self._auto_tick)
        else:
            self._stop_auto()

    def _stop_auto(self):
        self._auto_active = False
        self.auto_btn.configure(text="⟳  Auto: OFF", bg="#1a0a30", fg=AUTO_CLR)
        self._auto_badge.configure(text="")
        self._set_status("Auto-scan stopped")
        self._update_slot_indicators()

    def _auto_tick(self):
        if not self._auto_active or not self.stream_active:
            return

        # If both slots filled, stop auto
        if self._current_slot >= 2:
            self._stop_auto()
            self._scan_status_var.set("Both electrodes scanned ✓")
            return

        with self._pipeline_lock:
            if self._pipeline_busy:
                self.root.after(self._auto_interval.get() * 1000, self._auto_tick)
                return
            self._pipeline_busy = True

        with self._frame_lock:
            frame = self._latest_frame.copy() if self._latest_frame is not None else None

        if frame is None:
            with self._pipeline_lock:
                self._pipeline_busy = False
            self.root.after(self._auto_interval.get() * 1000, self._auto_tick)
            return

        def _run():
            result = run_pipeline(frame)
            self.root.after(0, lambda: self._on_auto_tick_done(result))

        threading.Thread(target=_run, daemon=True).start()

    def _on_auto_tick_done(self, result):
        with self._pipeline_lock:
            self._pipeline_busy = False

        tip_present = result is not None

        if self._scan_state == "WAITING":
            if tip_present:
                self._absent_streak  = 0
                self._present_streak += 1
                # Show live result preview while confirming
                with self._result_lock:
                    self._result_frame = result["vis"]
                    self._show_result  = True
                if self._present_streak >= CFG["presence_confirm_frames"]:
                    # COMMIT — fill current slot, move state to LOCKED
                    self._commit_slot(result)
                    self._scan_state = "LOCKED"
                else:
                    self._scan_status_var.set(
                        f"E{self._current_slot+1}: confirming tip "
                        f"({self._present_streak}/{CFG['presence_confirm_frames']})…")
            else:
                self._present_streak = 0
                self._scan_status_var.set(
                    f"Waiting for electrode {self._current_slot + 1}…")

        elif self._scan_state == "LOCKED":
            # Tip already analysed — wait for it to be removed
            if not tip_present:
                self._absent_streak += 1
                if self._absent_streak >= CFG["absence_confirm_frames"]:
                    # Electrode removed — advance slot, reset for next one
                    self._current_slot += 1
                    self._scan_state     = "WAITING"
                    self._present_streak = 0
                    self._absent_streak  = 0
                    self._show_result    = False   # back to live feed
                    if self._current_slot >= 2:
                        self._scan_status_var.set("Both electrodes scanned ✓")
                        self._stop_auto()
                        self.save_btn.configure(state="normal")
                        self._show_comparison()
                        return
                    else:
                        self._scan_status_var.set(
                            f"Electrode {self._current_slot} done — "
                            f"present electrode {self._current_slot + 1}…")
                        self._set_status(
                            f"E{self._current_slot} complete — waiting for E{self._current_slot + 1}")
                        self._update_slot_indicators()
            else:
                self._absent_streak = 0
                # Keep showing the committed result frame (already set)

        # Re-schedule
        if self._auto_active and self.stream_active:
            self.root.after(self._auto_interval.get() * 1000, self._auto_tick)

    def _commit_slot(self, result):
        """Save result into slot, update card, auto-save image."""
        slot = self._current_slot
        ts   = datetime.datetime.now()

        record = {
            "slot":         slot + 1,
            "timestamp":    ts.isoformat(timespec="seconds"),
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
        vis = result["vis"].copy()

        self._slot_records[slot] = record
        self._slot_vis[slot]     = vis
        self._cards[slot].update(record, vis)

        # Show this result in the live feed canvas
        with self._result_lock:
            self._result_frame = vis
            self._show_result  = True

        # Auto-save image
        ts_str = ts.strftime("%Y%m%d_%H%M%S")
        img_path = os.path.join(OUTPUT_DIR, f"EHM_E{slot+1}_{ts_str}_{record['state']}.png")
        cv2.imwrite(img_path, vis)
        record["image_file"] = os.path.basename(img_path)

        self._scan_status_var.set(
            f"E{slot+1} locked: {record['state']}  score={record['score']}  "
            f"({record['defect_ratio']:.2f}%)  —  remove electrode now")
        self._set_status(
            f"E{slot+1} committed → {record['state']}  |  "
            f"tip r={record['tip_r']}px  |  {record['n_defects']} defect(s)")
        self._update_slot_indicators()
        self.reset_btn.configure(state="normal")

    def _show_comparison(self):
        """Update comparison text once both slots are filled."""
        r1, r2 = self._slot_records
        if r1 is None or r2 is None:
            self._compare_var.set("")
            return
        order   = {"GOOD": 0, "MONITOR": 1, "REPLACE": 2}
        trend   = r2["defect_ratio"] - r1["defect_ratio"]
        if "REPLACE" in (r1["state"], r2["state"]):
            bad = 2 if order[r2["state"]] >= order[r1["state"]] else 1
            self._compare_var.set(
                f"⚠ E{bad} is REPLACE-level. Swap before next run.")
        elif abs(trend) > 1.0:
            self._compare_var.set(
                f"Trend: E2 {'worse' if trend>0 else 'better'} by {abs(trend):.2f}% "
                f"vs E1 — {'monitor closely' if trend>0 else 'no action needed'}.")
        else:
            self._compare_var.set("Both electrodes in similar, stable condition.")

    # ── MANUAL ANALYSE ────────────────────────────────────────────────────────
    def _analyse(self):
        if not _YOLO_READY:
            self._set_status("⏳ YOLO still loading…"); return
        if _YOLO_MODEL is None:
            messagebox.showerror("YOLO not available",
                f"Model not found:\n{YOLO_MODEL_PATH}", parent=self.root); return
        with self._frame_lock:
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
        if frame is None:
            messagebox.showwarning("No frame", "No frame yet.", parent=self.root); return
        with self._pipeline_lock:
            if self._pipeline_busy:
                self._set_status("Pipeline busy — try again"); return
            self._pipeline_busy = True

        self._set_status("Running pipeline…")
        self.analyse_btn.configure(state="disabled")

        def _run():
            result = run_pipeline(frame)
            self.root.after(0, lambda: self._on_manual_done(result))

        threading.Thread(target=_run, daemon=True).start()

    def _on_manual_done(self, result):
        with self._pipeline_lock:
            self._pipeline_busy = False
        self.analyse_btn.configure(state="normal")

        if result is None:
            self._set_status("❌ No tip detected — reposition and try again")
            return

        # Fill the next empty slot
        slot = self._current_slot if self._current_slot < 2 else 1  # overwrite E2 if both full
        # Temporarily set slot so _commit_slot works
        saved = self._current_slot
        self._current_slot = slot
        self._commit_slot(result)
        # Advance only if we used the current slot
        if self._current_slot == saved and saved < 2:
            self._current_slot += 1
        if self._slot_records[0] and self._slot_records[1]:
            self.save_btn.configure(state="normal")
            self._show_comparison()

    # ── RESET SLOTS ──────────────────────────────────────────────────────────
    def _reset_slots(self):
        self._slot_records   = [None, None]
        self._slot_vis       = [None, None]
        self._current_slot   = 0
        self._scan_state     = "WAITING"
        self._present_streak = 0
        self._absent_streak  = 0
        self._show_result    = False
        self._cards[0].reset()
        self._cards[1].reset()
        self._compare_var.set("")
        self._scan_status_var.set("Slots cleared — ready for electrode 1")
        self.save_btn.configure(state="disabled")
        self._update_slot_indicators()
        self._set_status("Slots reset — present electrode 1")

    # ── SAVE ─────────────────────────────────────────────────────────────────
    def _save_report(self):
        saved = []
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        for i, (rec, vis) in enumerate(zip(self._slot_records, self._slot_vis)):
            if rec is None:
                continue
            img_path = os.path.join(OUTPUT_DIR,
                f"EHM_E{i+1}_{ts_str}_{rec['state']}.png")
            if vis is not None:
                cv2.imwrite(img_path, vis)
            json_path = os.path.join(OUTPUT_DIR,
                f"EHM_E{i+1}_{ts_str}_{rec['state']}.json")
            rec["image_file"] = os.path.basename(img_path)
            with open(json_path, "w") as f:
                json.dump(rec, f, indent=2)
            saved.append(f"E{i+1}: {os.path.basename(img_path)}")

        # CSV log
        csv_path = os.path.join(OUTPUT_DIR, "ehm_log.csv")
        write_hdr = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            for rec in self._slot_records:
                if rec is None: continue
                writer = csv.DictWriter(f, fieldnames=list(rec.keys()))
                if write_hdr:
                    writer.writeheader()
                    write_hdr = False
                writer.writerow(rec)

        self._set_status(f"Saved → {', '.join(saved)} | Log: ehm_log.csv")
        messagebox.showinfo("Saved",
            "\n".join(saved) + f"\nCSV log: ehm_log.csv\nFolder: {OUTPUT_DIR}",
            parent=self.root)

    # ── CAMERA STREAM ────────────────────────────────────────────────────────
    def _toggle_stream(self):
        if not self.stream_active:
            if not self.cam_url.get().strip():
                self._set_status("⚠  Enter the GenTL (.cti) path first"); return
            self.stream_active = True
            self.start_btn.configure(text="■  Stop camera", bg="#9a2a1a", fg="#fff")
            self.analyse_btn.configure(state="normal")
            self.auto_btn.configure(state="normal")
            self._show_result = False
            self._set_status("Streaming ▶  — click Auto to begin single-shot scanning")
            self.cam_canvas.delete("grid")
            threading.Thread(target=self._acquire_loop, daemon=True).start()
            self.root.after(33, self._refresh_display)
        else:
            self._auto_active  = False
            self.stream_active = False
            self.start_btn.configure(text="▶  Start camera", bg=COPPER, fg="#fff")
            self.analyse_btn.configure(state="disabled")
            self.auto_btn.configure(text="⟳  Auto: OFF", bg="#1a0a30", fg=AUTO_CLR, state="disabled")
            self._auto_badge.configure(text="")
            self._scan_state = "WAITING"
            self._set_status("Stopped")
            self._draw_idle_grid()

    def _acquire_loop(self):
        h = ia = None
        try:
            from harvesters.core import Harvester
            h = Harvester()
            h.add_file(self.cam_url.get())
            h.update()
            if not h.device_info_list:
                self.root.after(0, lambda: self._set_status("Error: no devices found"))
                self._reset_stream(); return
            ia = h.create(0)
            try: ia.remote_device.node_map.PixelFormat.value = "Mono8"
            except Exception: pass
            ia.start_acquisition()
            while self.stream_active:
                with ia.fetch() as buf:
                    comp = buf.payload.components[0]
                    try:    W, H = comp.width, comp.height
                    except: W, H = FRAME_W, FRAME_H
                    raw     = comp.data.reshape(H, W)
                    resized = cv2.resize(raw, (FRAME_W, FRAME_H))
                    with self._frame_lock:
                        self._latest_frame = resized.copy()
        except ImportError:
            self.root.after(0, lambda: self._set_status("Error: 'harvesters' not installed"))
            self._reset_stream()
        except Exception as e:
            msg = str(e)[:80]
            self.root.after(0, lambda: self._set_status(f"Error: {msg}"))
            self._reset_stream()
        finally:
            try:
                if ia: ia.stop_acquisition(); ia.destroy()
            except: pass
            try:
                if h: h.reset()
            except: pass

    def _reset_stream(self):
        self.stream_active = False
        self._auto_active  = False
        self.root.after(0, lambda: (
            self.start_btn.configure(text="▶  Start camera", bg=COPPER, fg="#fff"),
            self.analyse_btn.configure(state="disabled"),
            self.auto_btn.configure(state="disabled"),
        ))

    # ── DISPLAY ───────────────────────────────────────────────────────────────
    def _browse_cti(self):
        path = filedialog.askopenfilename(
            title="Select GenTL Producer (.cti)",
            filetypes=[("GenTL Producer", "*.cti"), ("All files", "*.*")])
        if path:
            self.cam_url.set(path)

    def _set_status(self, msg):
        self._status_var.set(msg)

    def _refresh_display(self):
        try:
            with self._result_lock:
                show_r  = self._show_result
                res_f   = self._result_frame
            if show_r and res_f is not None:
                display_bgr = res_f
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
                    nw = max(1, int(iw * ratio))
                    nh = max(1, int(ih * ratio))
                    ox, oy = (cw - nw) // 2, (ch - nh) // 2
                    resized = cv2.resize(display_bgr, (nw, nh),
                                         interpolation=cv2.INTER_LINEAR)
                    rgb   = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
                    self._imgtk_ref = imgtk
                    if self._canvas_img_id is None:
                        self._canvas_img_id = self.cam_canvas.create_image(
                            ox, oy, anchor="nw", image=imgtk)
                    else:
                        self.cam_canvas.coords(self._canvas_img_id, ox, oy)
                        self.cam_canvas.itemconfig(self._canvas_img_id, image=imgtk)
                    self._ts_label.configure(
                        text=f"Frame: {datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}")
        finally:
            if self.stream_active:
                self.root.after(33, self._refresh_display)

# ── ENTRY ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = GigieEHM(root)
    root.mainloop()