import cv2
import numpy as np

class BrightnessCorrector:
    def __init__(self,
                 highlight_thresh=0.65,
                 compress_ratio=0.35,
                 clahe_clip=2.5,
                 clahe_grid=(8, 8)):
        self.highlight_thresh = highlight_thresh
        self.compress_ratio = compress_ratio
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip,
                                     tileGridSize=clahe_grid)

    def process(self, frame):
        """
        frame: BGR uint8
        return: brightness-corrected BGR uint8
        """

        img = frame.astype(np.uint8)

        # ---- 1. BGR → LAB ----
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        L, a, b = cv2.split(lab)

        # ---- 2. 高光壓制（tone compression）----
        L_float = L.astype(np.float32) / 255.0

        # 高亮區壓縮（避免窗戶超亮、避免過曝）
        L_compress = np.where(
            L_float > self.highlight_thresh,
            self.highlight_thresh + (L_float - self.highlight_thresh) * self.compress_ratio,
            L_float
        )

        # ---- 3. CLAHE 提升暗部與局部對比 ----
        L8 = (L_compress * 255).astype(np.uint8)
        L_clahe = self.clahe.apply(L8)

        # ---- 4. 合併回 LAB → BGR ----
        lab_new = cv2.merge((L_clahe, a, b))
        out = cv2.cvtColor(lab_new, cv2.COLOR_LAB2BGR)

        return out