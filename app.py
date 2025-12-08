# app.py
from __future__ import annotations
import cv2
import numpy as np
from collections import deque

def _make_detector(max_features=800):
    if hasattr(cv2, "SIFT_create"):
        return ("SIFT", cv2.SIFT_create(nfeatures=max_features))
    if hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "SIFT_create"):
        return ("SIFT", cv2.xfeatures2d.SIFT_create(nfeatures=max_features))
    return ("ORB", cv2.ORB_create(nfeatures=max_features))

def _estimate_affine(det_name, detector, prev_bgr, curr_bgr):
    prev = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    curr = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

    kp1, desc1 = detector.detectAndCompute(prev, None)
    kp2, desc2 = detector.detectAndCompute(curr, None)
    if desc1 is None or desc2 is None or len(kp1) < 10 or len(kp2) < 10:
        return None

    # ✅ SIFT 用 L2；ORB 用 Hamming
    if det_name == "SIFT":
        bf = cv2.BFMatcher(cv2.NORM_L2)
    else:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    matches = bf.knnMatch(desc1, desc2, k=2)

    good = []
    for pair in matches:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) < 12:
        return None

    pts_src = np.float32([kp1[m.queryIdx].pt for m in good])
    pts_dst = np.float32([kp2[m.trainIdx].pt for m in good])

    M, _ = cv2.estimateAffinePartial2D(
        pts_src, pts_dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=1000,
        confidence=0.99,
        refineIters=10
    )
    return None if M is None else M.astype(np.float32)


def fix_border(frame, scale=1.1):
    h, w = frame.shape[:2]
    T = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale)
    return cv2.warpAffine(frame, T, (w, h), borderMode=cv2.BORDER_REFLECT101)

def _pctl_fast(a: np.ndarray, q: float) -> float:
    if a.size == 0:
        return 0.0
    k = int(np.clip(np.floor(q / 100.0 * (a.size - 1)), 0, a.size - 1))
    return float(np.partition(a, k)[k])

class StabilizerOnline:
    """
    給「已做完 distortion correction」的 frame，輸出 stabilized frame。
    - auto_disp：用最近的 motion 自動估 disp_thresh（10~20），計算很輕量
    - no_crop=True：用 fix_border 填邊，不改解析度
    """
    def __init__(self, ema_alpha=0.2, max_features=800,
                 auto_disp=True, disp_range=(10, 25),
                 no_crop=True, border_scale=1.03,
                 keep_motion_window=60):
        self.ema = float(ema_alpha)
        self.auto_disp = bool(auto_disp)
        self.disp_lo, self.disp_hi = disp_range
        self.no_crop = bool(no_crop)
        self.border_scale = float(border_scale)

        self.det_name, self.detector = _make_detector(max_features)

        self.W = None
        self.H = None

        # camera path（累積）
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0

        # smoothed path
        self.sx = 0.0
        self.sy = 0.0
        self.sth = 0.0

        self.prev = None
        self.motion_buf = deque(maxlen=int(keep_motion_window))
        self.disp_thresh = int(np.clip(15, self.disp_lo, self.disp_hi))

        self._m = np.zeros((2, 3), dtype=np.float32)

    def _update_disp(self):
        if not self.auto_disp or self.W is None or self.H is None or len(self.motion_buf) < 10:
            return

        arr = np.array(self.motion_buf, dtype=np.float32)  # shape (N, 3): dx,dy,dth
        dx = arr[:, 0] - np.median(arr[:, 0])
        dy = arr[:, 1] - np.median(arr[:, 1])
        dth = arr[:, 2] - np.median(arr[:, 2])

        trans95 = _pctl_fast(np.hypot(dx, dy), 95.0)
        r = 0.5 * float(np.hypot(self.W, self.H))
        rot95 = _pctl_fast(np.abs(dth), 95.0) * r

        disp = int(np.round(1.2 * trans95 + 0.6 * rot95))
        self.disp_thresh = int(np.clip(disp, self.disp_lo, self.disp_hi))

    def process(self, frame_corrected):
        if self.prev is None:
            self.prev = frame_corrected
            self.H, self.W = frame_corrected.shape[:2]
            return frame_corrected

        M = _estimate_affine(self.det_name, self.detector, self.prev, frame_corrected)


        if M is None:
            dx = dy = dth = 0.0
        else:
            dx = float(M[0, 2])
            dy = float(M[1, 2])
            dth = float(np.arctan2(M[1, 0], M[0, 0]))

        self.motion_buf.append((dx, dy, dth))
        self._update_disp()

        # 更新 path
        self.x += dx
        self.y += dy
        self.th += dth

        # EMA 平滑 path
        a = self.ema
        self.sx = (1 - a) * self.sx + a * self.x
        self.sy = (1 - a) * self.sy + a * self.y
        self.sth = (1 - a) * self.sth + a * self.th

        # correction = smooth - raw
        cx = self.sx - self.x
        cy = self.sy - self.y
        cth = self.sth - self.th

        m = self._m
        m[0, 0] = np.cos(cth)
        m[0, 1] = -np.sin(cth)
        m[1, 0] = np.sin(cth)
        m[1, 1] = np.cos(cth)
        m[0, 2] = cx
        m[1, 2] = cy

        stable = cv2.warpAffine(frame_corrected, m, (self.W, self.H),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT101)

        #  裁切掉邊緣鏡像，再縮放回原大小（輸出尺寸不變）
        d = int(np.clip(getattr(self, "disp_thresh", 15), 5, 25))
        if 2*d < self.W and 2*d < self.H:
            cropped = stable[d:self.H - d, d:self.W - d]
            stable = cv2.resize(cropped, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

        if self.no_crop:
            stable = fix_border(stable, scale=self.border_scale)
        else:
            d = self.disp_thresh
            stable = stable[d:self.H - d, d:self.W - d, :]

        self.prev = frame_corrected
        return stable
