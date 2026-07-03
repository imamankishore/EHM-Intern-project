"""
Gigie Camera Viewer
-------------------
Standalone script for showing live camera output from a GigE / GenTL camera.
Extracted and simplified from the Synchro Cone Gap Measurement application.

Requirements:
    pip install harvesters opencv-python numpy pillow

Usage:
    1. Run the script: python gigie_camera_view.py
    2. Enter the GenTL producer (.cti) file path in the input box
       (e.g. C:/Program Files/MATRIX VISION/mvIMPACT Acquire/bin/x64/mvGenTLProducer.cti)
    3. Click "Start Camera" to begin streaming.
    4. Click "Stop Camera" to end the stream.
"""

import os
import logging
import threading
import datetime
import numpy as np
import cv2
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

# Silence harvester's noisy GenTL feature-probing warnings
# (DSAnnounceCompositeBuffer, DSGetNumFlows, DSGetFlowInfo,
#  DSGetNumBufferSegments, DSGetBufferSegmentInfo - all optional GenTL 1.6+ features
#  that older producers don't implement; safe to ignore).
logging.getLogger("harvesters").setLevel(logging.ERROR)
logging.getLogger("harvesters.core").setLevel(logging.ERROR)


# ---------- Configuration ----------
APP_TITLE = "Gigie Camera Viewer"
APP_BG_COLOR = "#1e3d59"
APP_ACCENT_COLOR = "#ff6e40"
APP_TEXT_COLOR = "#f5f0e1"
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
OUTPUT_DIR = "gigi"


class GigieCameraViewer:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1000x700")
        self.root.configure(bg=APP_BG_COLOR)

        # State
        self.cam_url = tk.StringVar()
        self.status = tk.StringVar(value="Ready - Enter camera GenTL path and click Start")
        self.stream_active = False

        # Folder where recordings get saved (user-selectable)
        self.save_folder = tk.StringVar(value=os.path.abspath(OUTPUT_DIR))

        # Output folder for saved frames
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)

        # Recording state
        self.is_recording = False
        self._video_writer = None
        self._record_lock = threading.Lock()
        self._record_fps = 30
        self._record_path = None

        self._build_ui()

    # ---------------- UI ----------------
    def _build_ui(self):
        # Title
        title = tk.Label(
            self.root, text=APP_TITLE,
            font=("Segoe UI", 18, "bold"),
            bg=APP_BG_COLOR, fg=APP_TEXT_COLOR
        )
        title.pack(pady=(15, 10))

        # Control bar
        control_bar = tk.Frame(self.root, bg=APP_BG_COLOR)
        control_bar.pack(fill="x", padx=20, pady=5)

        tk.Label(
            control_bar, text="GenTL (.cti) Path:",
            bg=APP_BG_COLOR, fg=APP_TEXT_COLOR,
            font=("Segoe UI", 11)
        ).pack(side="left", padx=(0, 8))

        url_entry = tk.Entry(control_bar, textvariable=self.cam_url, width=50,
                             font=("Segoe UI", 11))
        url_entry.pack(side="left", padx=(0, 8), fill="x", expand=True)

        browse_btn = tk.Button(control_bar, text="Browse...",
                               command=self._browse_cti,
                               font=("Segoe UI", 10))
        browse_btn.pack(side="left", padx=(0, 8))

        self.start_button = tk.Button(
            control_bar, text="Start Camera",
            bg=APP_ACCENT_COLOR, fg="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat", padx=15, pady=5,
            command=self.toggle_video_stream
        )
        self.start_button.pack(side="left")

        self.record_button = tk.Button(
            control_bar, text="● Record",
            bg="#c0392b", fg="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat", padx=15, pady=5,
            state="disabled",
            command=self.toggle_recording
        )
        self.record_button.pack(side="left", padx=(8, 0))

        # Save-folder row
        folder_bar = tk.Frame(self.root, bg=APP_BG_COLOR)
        folder_bar.pack(fill="x", padx=20, pady=(0, 5))

        tk.Label(
            folder_bar, text="Save Recordings To:",
            bg=APP_BG_COLOR, fg=APP_TEXT_COLOR,
            font=("Segoe UI", 11)
        ).pack(side="left", padx=(0, 8))

        folder_entry = tk.Entry(folder_bar, textvariable=self.save_folder, width=50,
                                font=("Segoe UI", 11))
        folder_entry.pack(side="left", padx=(0, 8), fill="x", expand=True)

        folder_browse_btn = tk.Button(folder_bar, text="Browse...",
                                      command=self._browse_save_folder,
                                      font=("Segoe UI", 10))
        folder_browse_btn.pack(side="left")
        self.folder_entry = folder_entry
        self.folder_browse_btn = folder_browse_btn

        # Camera display area - Label is double-buffered and won't flicker
        # the way a Canvas with create_image + coords() updates does.
        self.cam_frame = tk.Frame(self.root, bg="black", bd=2, relief="sunken")
        self.cam_frame.pack(fill="both", expand=True, padx=20, pady=15)

        self.cam_label = tk.Label(self.cam_frame, bg="black", borderwidth=0)
        self.cam_label.pack(fill="both", expand=True)

        # Persistent buffer for the latest frame, swapped via main-thread callback
        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self._imgtk_ref = None  # keep a strong reference to prevent GC flicker

        # Status bar
        status_bar = tk.Frame(self.root, bg=APP_BG_COLOR)
        status_bar.pack(fill="x", padx=20, pady=(0, 10))

        tk.Label(status_bar, text="Status:",
                 bg=APP_BG_COLOR, fg=APP_TEXT_COLOR,
                 font=("Segoe UI", 10, "bold")).pack(side="left")

        tk.Label(status_bar, textvariable=self.status,
                 bg=APP_BG_COLOR, fg=APP_ACCENT_COLOR,
                 font=("Segoe UI", 10)).pack(side="left", padx=(8, 0))

        self.timestamp_label = tk.Label(
            status_bar,
            text=f"Last frame: --:--:--",
            bg=APP_BG_COLOR, fg=APP_TEXT_COLOR,
            font=("Segoe UI", 10)
        )
        self.timestamp_label.pack(side="right")

        self.record_label = tk.Label(
            status_bar,
            text="",
            bg=APP_BG_COLOR, fg="#ff5252",
            font=("Segoe UI", 10, "bold")
        )
        self.record_label.pack(side="right", padx=(0, 15))

    def _browse_cti(self):
        """Pick a GenTL .cti file."""
        path = filedialog.askopenfilename(
            title="Select GenTL Producer (.cti)",
            filetypes=[("GenTL Producer", "*.cti"), ("All files", "*.*")]
        )
        if path:
            self.cam_url.set(path)

    def _browse_save_folder(self):
        """Pick the folder where recordings should be saved."""
        path = filedialog.askdirectory(title="Select folder to save recordings")
        if path:
            self.save_folder.set(path)

    # ---------------- Stream control ----------------
    def toggle_video_stream(self):
        if not self.stream_active:
            if not self.cam_url.get().strip():
                self.status.set("Error: please enter the GenTL (.cti) path first")
                return
            self.stream_active = True
            self.start_button.configure(text="Stop Camera")
            self.record_button.configure(state="normal")
            self.status.set("Initializing camera...")
            t = threading.Thread(target=self.video_stream, daemon=True)
            t.start()
            # Begin the display refresh loop on the main thread
            self.root.after(33, self._display_frame)
        else:
            self.stream_active = False
            self.start_button.configure(text="Start Camera")
            self.record_button.configure(state="disabled")
            if self.is_recording:
                self._stop_recording()
            self.status.set("Stopped")

    # ---------------- Recording control ----------------
    def toggle_recording(self):
        if not self.is_recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self):
        folder = self.save_folder.get().strip()
        if not folder:
            messagebox.showerror("No folder", "Please enter or browse to a folder to save the recording.",
                                  parent=self.root)
            return
        try:
            os.makedirs(folder, exist_ok=True)
        except Exception as e:
            messagebox.showerror("Invalid folder", f"Could not use that folder:\n{e}", parent=self.root)
            return

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._record_path = os.path.join(folder, f"recording_{ts}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            self._record_path, fourcc, self._record_fps,
            (FRAME_WIDTH, FRAME_HEIGHT), isColor=False
        )
        if not writer.isOpened():
            self.status.set("Error: could not open video writer")
            messagebox.showerror("Recording failed",
                                  f"Could not start recording to:\n{self._record_path}",
                                  parent=self.root)
            self._record_path = None
            return
        with self._record_lock:
            self._video_writer = writer
            self.is_recording = True
        self.record_button.configure(text="■ Stop Rec", bg="#7f0000")
        self.record_label.configure(text="● RECORDING")
        self.status.set(f"Recording to {self._record_path}")
        self.folder_entry.configure(state="disabled")
        self.folder_browse_btn.configure(state="disabled")

    def _stop_recording(self):
        with self._record_lock:
            self.is_recording = False
            writer = self._video_writer
            self._video_writer = None
        if writer is not None:
            writer.release()
        self.record_button.configure(text="● Record", bg="#c0392b")
        self.record_label.configure(text="")
        self.folder_entry.configure(state="normal")
        self.folder_browse_btn.configure(state="normal")

        path = self._record_path
        self._record_path = None
        if not path:
            return

        # Verify the file actually exists and has real content before
        # telling the user it saved successfully.
        if os.path.exists(path) and os.path.getsize(path) > 1024:
            size_mb = os.path.getsize(path) / (1024 * 1024)
            self.status.set(f"Saved: {path} ({size_mb:.1f} MB)")
            messagebox.showinfo(
                "Recording saved",
                f"✅ Video saved successfully.\n\nLocation:\n{path}\nSize: {size_mb:.1f} MB",
                parent=self.root
            )
        else:
            self.status.set(f"Save failed or empty file: {path}")
            messagebox.showerror(
                "Recording NOT saved",
                f"❌ The recording could not be saved (file missing or empty):\n{path}",
                parent=self.root
            )

    # ---------------- Acquisition loop ----------------
    def video_stream(self):
        """Acquire frames using the Harvester GenTL backend and display them."""
        h = None
        ia = None
        try:
            from harvesters.core import Harvester
            h = Harvester()
            h.add_file(self.cam_url.get())
            h.update()

            if not h.device_info_list:
                self.status.set("Error: no devices found")
                self._reset_button()
                return

            ia = h.create(0)
            try:
                ia.remote_device.node_map.PixelFormat.value = 'Mono8'
            except Exception:
                # Some cameras may not allow setting this; continue with default
                pass
            ia.start_acquisition()

            self.status.set("Camera connected - streaming")

            while self.stream_active:
                with ia.fetch() as buffer:
                    component = buffer.payload.components[0]

                    # Reshape data using actual dimensions from the buffer when possible
                    try:
                        width = component.width
                        height = component.height
                    except Exception:
                        width, height = FRAME_WIDTH, FRAME_HEIGHT

                    frame = component.data.reshape(height, width)
                    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

                    # Save the latest frame to disk for downstream tools
                    cv2.imwrite(os.path.join(OUTPUT_DIR, "current_frame.png"), frame)

                    # If recording is active, append this frame to the video file
                    with self._record_lock:
                        if self.is_recording and self._video_writer is not None:
                            self._video_writer.write(frame)

                    # Hand the frame off to the main thread for display.
                    # Calling Tk image methods directly from this worker thread
                    # is what causes flicker / blinking / occasional crashes.
                    with self._frame_lock:
                        self._latest_frame = frame.copy()

        except ImportError:
            self.status.set("Error: 'harvesters' package not installed (pip install harvesters)")
            self._reset_button()
        except Exception as e:
            self.status.set(f"Error: {str(e)[:60]}")
            self._reset_button()
        finally:
            try:
                if ia is not None:
                    ia.stop_acquisition()
                    ia.destroy()
            except Exception:
                pass
            try:
                if h is not None:
                    h.reset()
            except Exception:
                pass

    def _display_frame(self):
        """Pull the most recent frame and update the Label.
        Runs on the Tk main thread via self.root.after(...)."""
        try:
            frame = None
            with self._frame_lock:
                if self._latest_frame is not None:
                    frame = self._latest_frame
                    self._latest_frame = None  # consume it

            if frame is not None:
                w = self.cam_label.winfo_width()
                h = self.cam_label.winfo_height()
                if w > 10 and h > 10:
                    img_h, img_w = frame.shape[:2]
                    ratio = min(w / img_w, h / img_h)
                    new_w = max(1, int(img_w * ratio))
                    new_h = max(1, int(img_h * ratio))
                    # cv2.resize is much faster than PIL's LANCZOS for live video
                    resized = cv2.resize(frame, (new_w, new_h),
                                         interpolation=cv2.INTER_LINEAR)
                    pil_img = Image.fromarray(resized)
                    imgtk = ImageTk.PhotoImage(image=pil_img)
                    self._imgtk_ref = imgtk  # strong reference - prevents GC flicker
                    self.cam_label.configure(image=imgtk)

                    self.timestamp_label.configure(
                        text=f"Last frame: {datetime.datetime.now().strftime('%H:%M:%S')}"
                    )
        finally:
            # ~30 fps display refresh, regardless of camera frame rate
            if self.stream_active:
                self.root.after(33, self._display_frame)

    def _reset_button(self):
        self.stream_active = False
        self.start_button.configure(text="Start Camera")
        self.record_button.configure(state="disabled")
        if self.is_recording:
            self._stop_recording()


if __name__ == "__main__":
    root = tk.Tk()
    app = GigieCameraViewer(root)
    root.mainloop()