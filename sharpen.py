import cv2
import numpy as np

import cv2
import numpy as np

class Guided_Sharpener:
    def __init__(self, radius=8, amount=2.0):
        self.radius = radius
        self.eps = 1e-4
        self.amount = amount
        
    def _sharpen_gray(self, gray_u8: np.ndarray) -> np.ndarray:
        gray = gray_u8.astype(np.float32)

        base = cv2.ximgproc.guidedFilter(
            guide=gray,  
            src=gray,
            radius=self.radius,
            eps=self.eps
        )

        detail = gray - base
        sharp = gray + self.amount * detail

        sharp = np.clip(sharp, 0, 255).astype(np.uint8)
        return sharp

    def process(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:  
            return self._sharpen_gray(frame)

        if frame.ndim == 3 and frame.shape[2] == 3:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            L, a, b = cv2.split(lab)

            L_sharp = self._sharpen_gray(L)

            lab_sharp = cv2.merge([L_sharp, a, b])
            bgr_sharp = cv2.cvtColor(lab_sharp, cv2.COLOR_LAB2BGR)
            return bgr_sharp
        return frame
