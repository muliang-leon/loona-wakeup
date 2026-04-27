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

try:
    import mediapipe as mp
    _MP_AVAILABLE = True
except Exception:
    mp = None  # type: ignore
    _MP_AVAILABLE = False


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
        # 优先 MediaPipe FaceMesh (refine_landmarks=True 时含精细唇部 landmarks);
        # FaceMesh 失败时回退 FaceDetection (无 landmarks, 用 ROI 帧差近似嘴动);
        # MediaPipe 整体不可用时回退 Haar Cascade.
        self._use_mesh = _MP_AVAILABLE
        self._mp_mesh = None
        self._mp_detector = None
        if self._use_mesh:
            try:
                self._mp_mesh = mp.solutions.face_mesh.FaceMesh(
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            except Exception:
                self._use_mesh = False
        if not self._use_mesh and _MP_AVAILABLE:
            try:
                self._mp_detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=0,
                    min_detection_confidence=0.5,
                )
            except Exception:
                pass
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        # FaceMesh 嘴部开合度滚动窗口 (landmark 模式专用)
        from collections import deque as _dq
        self._open_buf = _dq(maxlen=20)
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
        # 依次尝试 (index, backend) 组合, 并要求真能 read 到一帧才算成功.
        # 这样能绕过"上一进程未释放" / "默认后端打不开但 MSMF 能开"等问题.
        candidates: list[tuple[int, int, str]] = []
        for idx in (self.cam_index, 0, 1, 2):
            for be, name in (
                (cv2.CAP_DSHOW, "DSHOW"),
                (cv2.CAP_MSMF, "MSMF"),
                (cv2.CAP_ANY, "ANY"),
            ):
                key = (idx, be, name)
                if key not in candidates:
                    candidates.append(key)
        cap = None
        chosen = None
        for idx, be, name in candidates:
            c = cv2.VideoCapture(idx, be)
            if not c.isOpened():
                c.release(); continue
            # 尝试拿一帧确认可用
            got = False
            for _ in range(5):
                ok, fr = c.read()
                if ok and fr is not None:
                    got = True; break
                time.sleep(0.05)
            if got:
                cap = c; chosen = (idx, name); break
            c.release()
        if cap is None:
            self._cap = None
            return False
        self._cap = cap
        self.cam_index = chosen[0]
        self._backend_name = chosen[1]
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

            faces = []
            mesh_lm = None  # 若启用 FaceMesh 且检出, 保存 landmark 列表 (归一化坐标)
            if self._use_mesh and self._mp_mesh is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                try:
                    res = self._mp_mesh.process(rgb)
                except Exception:
                    res = None
                if res is not None and res.multi_face_landmarks:
                    lm = res.multi_face_landmarks[0].landmark
                    mesh_lm = lm
                    xs = [p.x for p in lm]
                    ys = [p.y for p in lm]
                    fx = int(max(0, min(xs) * w))
                    fy = int(max(0, min(ys) * h))
                    fw = int(min(w - fx, (max(xs) - min(xs)) * w))
                    fh = int(min(h - fy, (max(ys) - min(ys)) * h))
                    if fw >= 40 and fh >= 40:
                        faces.append((fx, fy, fw, fh))
            elif self._mp_detector is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                try:
                    res = self._mp_detector.process(rgb)
                except Exception:
                    res = None
                if res is not None and res.detections:
                    for det in res.detections:
                        bb = det.location_data.relative_bounding_box
                        if bb is None: continue
                        fx = int(max(0, bb.xmin * w))
                        fy = int(max(0, bb.ymin * h))
                        fw = int(min(w - fx, bb.width * w))
                        fh = int(min(h - fy, bb.height * h))
                        if fw >= 40 and fh >= 40:
                            faces.append((fx, fy, fw, fh))
            else:
                gray_eq = cv2.equalizeHist(gray)
                rects = self._cascade.detectMultiScale(
                    gray_eq, scaleFactor=1.2, minNeighbors=4,
                    minSize=(60, 60),
                )
                faces = [tuple(r) for r in rects]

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
                mouth_motion = 0.0
                # 嘴 ROI 仅用于 overlay 显示 (FaceMesh 模式下不再用它做检测)
                my0 = fy + int(fh * 0.62)
                my1 = fy + int(fh * 0.95)
                mx0 = fx + int(fw * 0.20)
                mx1 = fx + int(fw * 0.80)
                my0 = max(0, my0); my1 = min(h, my1)
                mx0 = max(0, mx0); mx1 = min(w, mx1)
                if mesh_lm is not None:
                    # ===== FaceMesh landmark 模式 (主路径) =====
                    # landmark 13 = 上内唇中, 14 = 下内唇中.
                    # open_ratio = 上下内唇归一化垂直距离 / 脸高 → 距离/缩放不变.
                    # 闭嘴 ~0.005~0.015, 张嘴说话 ~0.025~0.10.
                    face_h_norm = max(1e-6, max(p.y for p in mesh_lm) - min(p.y for p in mesh_lm))
                    open_ratio = abs(mesh_lm[14].y - mesh_lm[13].y) / face_h_norm
                    self._open_buf.append(open_ratio)
                    if len(self._open_buf) >= 6:
                        # 滚动 range = max-min, 反映"开合幅度"
                        # 说话: 周期性大开合 → range ~0.04~0.10
                        # 闭嘴看屏: 静态 → range ~0.002~0.008
                        # 嚼东西: 较小且无语音同步 → range ~0.01~0.03
                        rng = max(self._open_buf) - min(self._open_buf)
                        mouth_motion = float(min(1.0, rng * 12.0))
                    # 用 landmark 计算的精确嘴框 (仅用于显示)
                    lip_xs = [mesh_lm[i].x for i in (61, 291, 78, 308, 13, 14)]
                    lip_ys = [mesh_lm[i].y for i in (13, 14, 0, 17)]
                    lx0 = int(min(lip_xs) * w); lx1 = int(max(lip_xs) * w)
                    ly0 = int(min(lip_ys) * h); ly1 = int(max(lip_ys) * h)
                    cv2.rectangle(frame, (lx0, ly0), (lx1, ly1), (0, 200, 255), 1)
                    # 上下内唇连线作为可视调试
                    p13 = (int(mesh_lm[13].x * w), int(mesh_lm[13].y * h))
                    p14 = (int(mesh_lm[14].x * w), int(mesh_lm[14].y * h))
                    cv2.line(frame, p13, p14, (0, 255, 255), 1)
                else:
                    # ===== ROI 帧差回退 (Haar / FaceDetection 模式) =====
                    mouth_roi = gray[my0:my1, mx0:mx1]
                    if mouth_roi.size > 0:
                        mouth_small = cv2.resize(mouth_roi, (60, 30))
                        if (self._prev_mouth_gray is not None
                                and self._prev_mouth_gray.shape == mouth_small.shape):
                            diff = cv2.absdiff(mouth_small, self._prev_mouth_gray)
                            mean_diff = float(diff.mean()) / 255.0
                            high_ratio = float((diff > 6).mean())
                            mm = mean_diff * 8.0 + high_ratio * 1.5
                            if not hasattr(self, "_mouth_min_buf"):
                                from collections import deque as _dq
                                self._mouth_min_buf = _dq(maxlen=50)
                            self._mouth_min_buf.append(mm)
                            baseline = min(self._mouth_min_buf)
                            mm_adj = max(0.0, mm - 1.0 * baseline)
                            mouth_motion = float(min(1.0, mm_adj))
                        self._prev_mouth_gray = mouth_small
                    cv2.rectangle(frame, (mx0, my0), (mx1, my1), (0, 200, 255), 1)

                # overlay
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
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
                if hasattr(self, "_mouth_min_buf"):
                    del self._mouth_min_buf
                self._open_buf.clear()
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
