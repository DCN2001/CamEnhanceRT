import cv2
import numpy as np

import cv2
import numpy as np

class Guided_Sharpener:
    def __init__(self, radius=10, amount=2, eps=1e-2):
        self.radius = radius
        self.amount = amount
        self.eps = eps
    
    def _sharpen_gray(self, gray_u8):
        gray_u8 = np.clip(gray_u8, 0, 255).astype(np.uint8)
        gray = gray_u8.astype(np.float32)

        # Pre-smooth for noise
        gray_s = cv2.bilateralFilter(gray, d=5, sigmaColor=20, sigmaSpace=5)

        base = cv2.ximgproc.guidedFilter(
            guide=gray_s,
            src=gray_s,
            radius=self.radius,
            eps=self.eps
        )

        base = np.nan_to_num(base, nan=0.0, posinf=255.0, neginf=0.0)

        detail = gray - base
        sharp = gray + self.amount * detail

        return np.clip(sharp, 0, 255).astype(np.uint8)

    def process(self, frame):
        if frame.ndim == 2:
            return self._sharpen_gray(frame)

        # LAB sharpening (recommended)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        L, a, b = cv2.split(lab)

        L_sharp = self._sharpen_gray(L)

        lab_sharp = cv2.merge([L_sharp, a, b])
        return cv2.cvtColor(lab_sharp, cv2.COLOR_LAB2BGR)

