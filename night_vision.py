# night_vision.py — Enhanced Night Vision + MP4 output (Telegram-compatible)

import cv2
import numpy as np
import time
import os
import subprocess

# ── Shared image-processing objects ─────────────────────────────
_clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))

# Gamma LUT (gamma = 2.0 → brightens mid-tones more than before)
_GAMMA = 2.0
_gamma_lut = np.array(
    [(i / 255.0) ** (1.0 / _GAMMA) * 255 for i in range(256)], dtype=np.uint8
)


# ── Per-frame enhancement ────────────────────────────────────────

def enhance_night_vision(frame: np.ndarray) -> np.ndarray:
    """
    Returns a green-tinted, contrast-enhanced frame suitable for
    night-vision display and recording.
    """
    if frame is None:
        return frame

    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    # CLAHE equalisation + gamma brightening on luma channel
    y = _clahe.apply(y)
    y = cv2.LUT(y, _gamma_lut)

    enhanced = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)

    # Light denoising — skip if performance is tight
    try:
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 6, 6, 7, 15)
    except Exception:
        pass

    # Classic green-channel night-vision tint
    b, g, r = cv2.split(enhanced)
    night_frame = cv2.merge([
        (b.astype(np.uint16) * 40 // 255).astype(np.uint8),
        g,
        (r.astype(np.uint16) * 40 // 255).astype(np.uint8),
    ])
    return night_frame


def boost_for_detection(frame: np.ndarray) -> np.ndarray:
    """
    Brightens and sharpens a frame so MediaPipe can detect poses/hands
    even in poor lighting. Returns BGR frame — does NOT apply NV tint.
    """
    if frame is None:
        return frame

    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y = _clahe.apply(y)
    y = cv2.LUT(y, _gamma_lut)
    boosted = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)

    # Unsharp mask — makes edges (limbs, joints) crisper
    blurred  = cv2.GaussianBlur(boosted, (0, 0), 3)
    sharpened = cv2.addWeighted(boosted, 1.5, blurred, -0.5, 0)
    return sharpened


# ── Clip recorder ────────────────────────────────────────────────

def record_night_vision_clip(
    get_frame,
    duration: int = 10,
    filename: str = "night_clip.mp4",
    cam_id: int = 0,
) -> str:
    """
    Records a night-vision clip.

    Output format: MP4 (H.264 via ffmpeg).
    Workflow: write raw NV frames → temp .avi → ffmpeg → .mp4 → delete .avi.
    Falls back to the raw .avi if ffmpeg is unavailable.

    Returns the path of the final file.
    """
    # Ensure output has .mp4 extension
    if not filename.lower().endswith(".mp4"):
        filename = os.path.splitext(filename)[0] + ".mp4"

    tmp_avi = filename.replace(".mp4", "_nv_tmp.avi")

    # Step 1 — write NV frames to a temporary AVI
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out    = cv2.VideoWriter(tmp_avi, fourcc, 15.0, (640, 480))

    if not out.isOpened():
        print(f"[NV] ERROR: VideoWriter failed to open {tmp_avi}")
        return filename

    start = time.time()
    frames_written = 0
    while time.time() - start < duration:
        frame = get_frame()
        if frame is not None:
            nv  = enhance_night_vision(frame)
            nv  = cv2.resize(nv, (640, 480))
            ts  = time.strftime("%H:%M:%S")
            cv2.putText(nv, f"NV CAM{cam_id}  {ts}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 0), 1)
            out.write(nv)
            frames_written += 1
        time.sleep(1 / 15)
    out.release()

    print(f"[NV] Wrote {frames_written} frames to {tmp_avi}")

    if frames_written == 0:
        print("[NV] No frames captured — skipping conversion.")
        return filename

    # Step 2 — convert to H.264 MP4 so Telegram / most players accept it
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i",  tmp_avi,
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf",  "28",         # quality; lower = bigger file
                "-pix_fmt", "yuv420p", # required for broad compatibility
                filename,
            ],
            capture_output=True,
            timeout=60,
        )
        if result.returncode == 0 and os.path.exists(filename) \
                and os.path.getsize(filename) > 0:
            os.remove(tmp_avi)
            print(f"[NV] MP4 ready: {filename}")
            return filename
        else:
            err = result.stderr.decode(errors="replace")[-300:]
            print(f"[NV] ffmpeg failed (rc={result.returncode}): {err}")
            print(f"[NV] Falling back to AVI: {tmp_avi}")
            return tmp_avi    # send the AVI as fallback

    except FileNotFoundError:
        print("[NV] ffmpeg not found — sending raw AVI. "
              "Install: winget install ffmpeg")
        return tmp_avi
    except subprocess.TimeoutExpired:
        print("[NV] ffmpeg timed out — sending raw AVI.")
        return tmp_avi
    except Exception as e:
        print(f"[NV] Unexpected error during conversion: {e}")
        return tmp_avi


# ── Live night-vision window ─────────────────────────────────────

def night_camera(get_frame, cam_id: int = 0):
    print(f"Night Vision active — Camera {cam_id}  (press n to close)")
    while True:
        frame = get_frame()
        if frame is None:
            continue
        nv = enhance_night_vision(frame)
        cv2.putText(nv, f"NIGHT VISION  CAM {cam_id}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.imshow(f"Night Vision — Cam {cam_id}", nv)
        if cv2.waitKey(1) & 0xFF == ord("n"):
            break
    cv2.destroyWindow(f"Night Vision — Cam {cam_id}")