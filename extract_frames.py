"""
Frame Extractor for YOLO Electrode Tip Dataset
-----------------------------------------------
Extracts frames from multiple videos at a fixed interval.
Also auto-balances: skips near-duplicate frames using frame difference.

Usage:
    1. Put all your .mp4 / .avi videos in a folder
    2. Set VIDEO_DIR and OUT_DIR below
    3. python extract_frames.py
"""

import cv2
import os
import numpy as np

# ── CONFIG ──────────────────────────────────────────────────────
VIDEO_DIR = r"C:\Users\itsam\OneDrive\Desktop\electrode\gigi"
OUT_DIR   = r"C:\Users\itsam\One    Drive\Desktop\electrode\gigi\frames"
INTERVAL_S  = 0.3          # extract 1 frame every 0.3 seconds
MIN_DIFF    = 2.0          # skip frame if mean pixel diff < this (near-duplicate)
IMG_EXT     = ".jpg"
JPEG_Q      = 95
# ────────────────────────────────────────────────────────────────

def extract(video_path, out_dir, interval_s, min_diff):
    cap  = cv2.VideoCapture(video_path)
    fps  = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(fps * interval_s))

    name    = os.path.splitext(os.path.basename(video_path))[0]
    i       = 0
    saved   = 0
    skipped_dup = 0
    prev    = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if i % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Skip near-duplicate frames
            if prev is not None:
                diff = np.mean(np.abs(gray.astype(float) - prev.astype(float)))
                if diff < min_diff:
                    skipped_dup += 1
                    i += 1
                    continue

            fname = os.path.join(out_dir, f"{name}_{i:06d}{IMG_EXT}")
            cv2.imwrite(fname, frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
            saved += 1
            prev = gray

        i += 1

    cap.release()
    return saved, skipped_dup


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Find all video files in VIDEO_DIR
    exts   = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
    videos = [
        os.path.join(VIDEO_DIR, f)
        for f in os.listdir(VIDEO_DIR)
        if os.path.splitext(f)[1].lower() in exts
    ]

    if not videos:
        print(f"No video files found in {VIDEO_DIR}")
        return

    total_saved = 0
    for vp in sorted(videos):
        print(f"\nProcessing: {os.path.basename(vp)}")
        saved, dups = extract(vp, OUT_DIR, INTERVAL_S, MIN_DIFF)
        print(f"  Saved: {saved} frames  |  Skipped duplicates: {dups}")
        total_saved += saved

    print("\n" + "-"*40)
    print(f"Total frames extracted : {total_saved}")
    print(f"Output folder          : {OUT_DIR}")
    print(f"\nNext step:")
    print(f"  Upload '{OUT_DIR}' to Roboflow → annotate electrode tip bbox → export YOLOv8 format")


if __name__ == "__main__":
    main()