"""摄像头人脸追踪 - 输出注意力相关信号。

输出三个 0~1 的标量：
- face_score: 是否有人面对设备（检测到人脸 + 居中 + 体面大小）
- distance:   估计距离（米；用 face bbox 高度反推，粗略）
- noise:      暂不通过摄像头判断，保持 None / 0

后台线程独占摄像头，主线程通过 get_signals() / get_frame_bgr() 拉最新值。
"""
from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


# 估距参数：假设普通成人脸高度约 22cm，相机焦距像素 f ≈ 600（笔记本摄像头粗略）
# 距离(m) ≈ (face_height_m * f) / face_pixel_h
_FACE_HEIGHT_M = 0.22
_FOCAL_PX = 600.0


class CameraTracker:
    def __init__(self, cam_index: int = 0, width: int = 640, height: int = 480):
        self.cam_index = cam_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None  # BGR with overlay
        self._face_score: float = 0.0
        self._distance: float = 3.0
        self._noise: float = 0.0
        self._mouth_motion: float = 0.0
        # 给 LipSync 用的回调：每帧调用 cb(timestamp, mouth_motion)
        self._mouth_cb = None
        # 上一帧嘴部 ROI 灰度，用于差分
        self._prev_mouth_gray: Optional[np.ndarray] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._fps = 0.0

    def set_mouth_listener(self, cb):
        """注册口型回调：cb(timestamp_sec: float, mouth_motion: float[0,1])"""
        self._mouth_cb = cb

    # ------ lifecycle ------
    def start(self) -> bool:
        if self._running:
            return True
        self._cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            # fall back to default backend
            self._cap = cv2.VideoCapture(self.cam_index)
        if not self._cap.isOpened():
            self._cap = None
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._running = False
        t = self._thread
        if t is not None:
            t.join(timeout=1.5)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    # ------ snapshots ------
    def get_signals(self) -> Tuple[float, float, float]:
        with self._lock:
            return self._face_score, self._distance, self._noise

    def get_mouth_motion(self) -> float:
        with self._lock:
            return self._mouth_motion

    def get_frame_bgr(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def get_fps(self) -> float:
        return self._fps

    # ------ internal ------
    def _loop(self):
        last_t = time.time()
        ema_fps = 0.0
        # 平滑信号
        face_ema = 0.0
        dist_ema = 3.0
        miss_count = 0
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = self._cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=4,
                minSize=(60, 60),
            )

            if len(faces) > 0:
                # pick largest
                fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                # centeredness: 越靠近中心越高
                cx = fx + fw / 2.0
                cy = fy + fh / 2.0
                dx = abs(cx - w / 2.0) / (w / 2.0)
                dy = abs(cy - h / 2.0) / (h / 2.0)
                centered = max(0.0, 1.0 - 0.7 * (dx + dy) / 2.0)
                # size: 越大越好（脸越大说明越近且正脸）
                size_norm = min(1.0, (fh / h) * 3.0)
                face_raw = float(min(1.0, 0.5 * centered + 0.5 * size_norm + 0.2))
                face_raw = min(1.0, face_raw)
                # 距离估计
                dist_m = (_FACE_HEIGHT_M * _FOCAL_PX) / max(1.0, fh)
                dist_m = float(max(0.2, min(4.0, dist_m)))

                miss_count = 0
                face_ema = 0.6 * face_ema + 0.4 * face_raw
                dist_ema = 0.6 * dist_ema + 0.4 * dist_m

                # ===== 嘴部运动估计（lip-sync）=====
                # 嘴大致在脸下 1/3，水平居中 60%
                my0 = fy + int(fh * 0.62)
                my1 = fy + int(fh * 0.95)
                mx0 = fx + int(fw * 0.20)
                mx1 = fx + int(fw * 0.80)
                my0 = max(0, my0); my1 = min(h, my1)
                mx0 = max(0, mx0); mx1 = min(w, mx1)
                mouth_roi = gray[my0:my1, mx0:mx1]
                mouth_motion = 0.0
                if mouth_roi.size > 0:
                    # 归一到固定大小，避免人远近影响差分尺度
                    mouth_small = cv2.resize(mouth_roi, (60, 30))
                    if (self._prev_mouth_gray is not None
                            and self._prev_mouth_gray.shape == mouth_small.shape):
                        diff = cv2.absdiff(mouth_small, self._prev_mouth_gray)
                        # 平均像素差 / 255，再乘缩放因子
                        mm = float(diff.mean()) / 255.0 * 8.0
                        mouth_motion = float(min(1.0, mm))
                    self._prev_mouth_gray = mouth_small

                # overlay
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
                cv2.rectangle(frame, (mx0, my0), (mx1, my1), (0, 200, 255), 1)
                cv2.putText(frame, f"face={face_ema:.2f} dist={dist_ema:.2f}m mouth={mouth_motion:.2f}",
                            (fx, max(20, fy - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 255, 0), 2)
            else:
                miss_count += 1
                # 渐弱：连续未检测到 → face 衰减
                decay = 0.7 if miss_count < 8 else 0.4
                face_ema = face_ema * decay
                # 距离慢慢回到默认
                dist_ema = 0.95 * dist_ema + 0.05 * 3.0
                self._prev_mouth_gray = None
                mouth_motion = 0.0
                cv2.putText(frame, "no face", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 220), 2)

            # FPS
            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                ema_fps = 0.9 * ema_fps + 0.1 * (1.0 / dt)
            self._fps = ema_fps
            cv2.putText(frame, f"{ema_fps:5.1f} FPS", (w - 130, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            with self._lock:
                self._face_score = face_ema
                self._distance = dist_ema
                self._mouth_motion = float(mouth_motion)
                self._latest_frame = frame

            # 通知 LipSync（不持锁）
            cb = self._mouth_cb
            if cb is not None:
                try:
                    cb(now, float(mouth_motion))
                except Exception:
                    pass
