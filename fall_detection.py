# fall_detection.py — model_complexity=2 + frame boost retry + MP4 night vision

import cv2
import mediapipe as mp
import numpy as np
import time
import threading
from collections import deque

from sos_alert import send_sos
from buzzer import trigger_buzzer
from video_recorder import record_video_with_audio
from night_vision import record_night_vision_clip, boost_for_detection

# ── Mediapipe setup ──────────────────────────────────────────────
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

_NOSE       = mp_pose.PoseLandmark.NOSE
_L_SHOULDER = mp_pose.PoseLandmark.LEFT_SHOULDER
_R_SHOULDER = mp_pose.PoseLandmark.RIGHT_SHOULDER
_L_HIP      = mp_pose.PoseLandmark.LEFT_HIP
_R_HIP      = mp_pose.PoseLandmark.RIGHT_HIP

_BODY_LANDMARKS = [0, 11, 12, 23, 24, 25, 26, 27, 28]

# ── Thresholds ───────────────────────────────────────────────────
SCORE_THRESHOLD  = 3      # 3/5 criteria → fall candidate
CONFIRM_DURATION = 1.5    # seconds score must stay high before alert
COOLDOWN_SECONDS = 15
NO_DETECT_RETRY  = 3      # consecutive missed frames before retrying with boost

# ── Drawing specs ────────────────────────────────────────────────
# Normal: green joints, cyan connections
_LM_NORMAL   = mp_draw.DrawingSpec(color=(0, 255, 0),   thickness=3, circle_radius=5)
_CONN_NORMAL = mp_draw.DrawingSpec(color=(0, 200, 255), thickness=3)
# Alert: red joints, orange connections
_LM_ALERT    = mp_draw.DrawingSpec(color=(0, 0, 255),   thickness=3, circle_radius=5)
_CONN_ALERT  = mp_draw.DrawingSpec(color=(0, 80, 255),  thickness=3)


class FallDetector:
    def __init__(self, cam_id: int = 0, set_annotated_frame=None):
        self.cam_id    = cam_id
        self._set_anno = set_annotated_frame

        # model_complexity=2 is the heavy/accurate model — significantly
        # better at finding people in awkward/low-light poses vs model 1
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.50,
            min_tracking_confidence=0.60,
        )

        self.cooldown          = COOLDOWN_SECONDS
        self.last_sos_time     = 0
        self._prev_hip_y       = None
        self._prev_ts          = None
        self._high_score_since = None
        self._score_history    = deque(maxlen=8)
        self._missed_frames    = 0

    # ── Frame pre-processing ─────────────────────────────────────

    @staticmethod
    def _boost(frame):
        """Sharpen + brighten before handing to MediaPipe (poor-light fallback)."""
        return boost_for_detection(frame)

    # ── Detection with automatic boost retry ─────────────────────

    def _run_pose(self, frame):
        """
        First try on the raw frame.
        If pose is lost for NO_DETECT_RETRY consecutive frames, retry on
        a contrast-boosted copy so the skeleton reappears sooner.
        Always draws on the original (non-boosted) frame.
        """
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        if result.pose_landmarks:
            self._missed_frames = 0
            return result

        self._missed_frames += 1
        if self._missed_frames >= NO_DETECT_RETRY:
            rgb2    = cv2.cvtColor(self._boost(frame), cv2.COLOR_BGR2RGB)
            result2 = self.pose.process(rgb2)
            if result2.pose_landmarks:
                self._missed_frames = 0
                return result2

        return result   # still None.pose_landmarks — nothing found

    # ── Criteria ─────────────────────────────────────────────────

    def _criterion_head_low(self, lm):
        return lm[_NOSE].y > 0.78

    def _criterion_hip_low(self, lm):
        return (lm[_L_HIP].y + lm[_R_HIP].y) / 2 > 0.72

    def _criterion_body_horizontal(self, lm):
        sh_y  = (lm[_L_SHOULDER].y + lm[_R_SHOULDER].y) / 2
        hip_y = (lm[_L_HIP].y    + lm[_R_HIP].y)    / 2
        return abs(sh_y - hip_y) < 0.13

    def _criterion_aspect_ratio(self, lm):
        xs = [lm[i].x for i in _BODY_LANDMARKS if lm[i].visibility > 0.4]
        ys = [lm[i].y for i in _BODY_LANDMARKS if lm[i].visibility > 0.4]
        if len(xs) < 4 or len(ys) < 4:
            return False
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        return (w / (h + 1e-6)) > 1.5

    def _criterion_velocity(self, lm):
        hip_y = (lm[_L_HIP].y + lm[_R_HIP].y) / 2
        now   = time.time()
        hit   = False
        if self._prev_hip_y is not None and self._prev_ts is not None:
            dt = now - self._prev_ts
            if dt > 0:
                hit = (hip_y - self._prev_hip_y) / dt > 1.0
        self._prev_hip_y = hip_y
        self._prev_ts    = now
        return hit

    def _score(self, lm) -> int:
        return sum([
            self._criterion_head_low(lm),
            self._criterion_hip_low(lm),
            self._criterion_body_horizontal(lm),
            self._criterion_aspect_ratio(lm),
            self._criterion_velocity(lm),
        ])

    def _is_confirmed_fall(self, score: int) -> bool:
        now = time.time()
        if score >= SCORE_THRESHOLD:
            if self._high_score_since is None:
                self._high_score_since = now
            elif now - self._high_score_since >= CONFIRM_DURATION:
                return True
        else:
            self._high_score_since = None
        return False

    # ── Main loop ────────────────────────────────────────────────

    def detect_fall(self, get_frame):
        print(f"[FALL] Detection active (complexity=2) — Camera {self.cam_id}")

        while True:
            frame = get_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            result = self._run_pose(frame)

            if result.pose_landmarks:
                lm    = result.pose_landmarks.landmark
                score = self._score(lm)
                self._score_history.append(score)

                # Red skeleton when fall suspected, green otherwise
                lm_spec, conn_spec = (
                    (_LM_ALERT,  _CONN_ALERT)
                    if score >= SCORE_THRESHOLD
                    else (_LM_NORMAL, _CONN_NORMAL)
                )

                mp_draw.draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    lm_spec,
                    conn_spec,
                )

                # Status bar
                if score < 2:
                    colour, status = (0, 220, 0),   "NORMAL"
                elif score < SCORE_THRESHOLD:
                    colour, status = (0, 165, 255), f"WATCH  {score}/5"
                else:
                    held   = (time.time() - self._high_score_since
                              if self._high_score_since else 0.0)
                    colour = (0, 0, 255)
                    status = f"FALL? {held:.1f}/{CONFIRM_DURATION}s"

                cv2.rectangle(frame, (0, 42), (330, 78), (0, 0, 0), -1)
                cv2.putText(frame, f"Fall: {score}/5  {status}",
                            (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.62, colour, 2)

                if self._is_confirmed_fall(score) and \
                   (time.time() - self.last_sos_time > self.cooldown):
                    self._trigger_alert(frame, get_frame)
                    self.last_sos_time     = time.time()
                    self._high_score_since = None

            else:
                self._high_score_since = None
                cv2.rectangle(frame, (0, 42), (260, 78), (0, 0, 0), -1)
                cv2.putText(frame, "Pose: searching...",
                            (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                            (100, 100, 100), 1)

            if self._set_anno is not None:
                self._set_anno(self.cam_id, frame)

            time.sleep(0.05)

    # ── Alert ────────────────────────────────────────────────────

    def _trigger_alert(self, snapshot, get_frame):
        print(f"[FALL] CONFIRMED — Camera {self.cam_id}!")
        photo_path = f"fall_cam{self.cam_id}.jpg"
        video_path = f"fall_cam{self.cam_id}.mp4"
        nv_path    = f"fall_nv_cam{self.cam_id}.mp4"   # MP4, not AVI
        cv2.imwrite(photo_path, snapshot)
        trigger_buzzer()
        threading.Thread(
            target=self._record_and_send,
            args=(get_frame, photo_path, video_path, nv_path),
            daemon=True,
        ).start()

    def _record_and_send(self, get_frame, photo_path, video_path, nv_path):
        print("[FALL] Recording main clip...")
        record_video_with_audio(get_frame, duration=10, filename=video_path)

        print("[FALL] Recording night-vision clip...")
        actual_nv = record_night_vision_clip(
            get_frame, duration=10, filename=nv_path, cam_id=self.cam_id
        )
        # actual_nv may differ from nv_path if ffmpeg falls back to AVI
        time.sleep(2)

        print("[FALL] Sending to Telegram...")
        send_sos(
            message="FALL DETECTED — Person appears to be lying down!",
            photo_path=photo_path,
            video_path=video_path,
            night_vision_path=actual_nv,
            cam_id=self.cam_id,
        )


# ── Entry point ──────────────────────────────────────────────────

def detect_fall(get_frame, cam_id: int = 0, set_annotated_frame=None):
    FallDetector(
        cam_id=cam_id,
        set_annotated_frame=set_annotated_frame,
    ).detect_fall(get_frame)