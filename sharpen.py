import cv2
import numpy as np

class UnsharpMask_Sharpener:
    def __init__(self):
        self.radius = 1.2       # Gaussian σ：小，保留細線
        self.amount = 2.0       # 銳化強度：強但不誇張
        self.threshold = 2.0    # edge mask：避免噪聲被放大

    def process(self, frame: np.ndarray) -> np.ndarray:
        img = frame.astype(np.float32)

        # (1) Gaussian 取得 base（模糊影像）
        blur = cv2.GaussianBlur(img, (0, 0), self.radius)

        # (2) detail = 原始 - 模糊
        detail = img - blur

        # (3) edge mask：避免噪聲被放大（關鍵）
        mask = (np.abs(detail) > self.threshold).astype(np.float32)

        # (4) 套用 unsharp（只加在邊緣）
        sharp = img + self.amount * detail * mask

        # (5) clip
        sharp = np.clip(sharp, 0, 255).astype(np.uint8)

        return sharp

class NUM_Sharpener:
    def __init__(self,
                 sv=5,
                 sigma=1e-4,
                 iter_num=20,
                 ce_en=False,
                 gamma_min=1.0,
                 gamma_max=5.0,
                 n=0.5):
        self.sv = int(sv) if sv % 2 == 1 else int(sv) + 1
        self.sigma = float(sigma)
        self.iter_num = int(iter_num)
        self.ce_en = bool(ce_en)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.n = float(n)

    @staticmethod
    def _func(x):
        # 對應 MATLAB 的 func(x) = log((1+x)/(1-x+eps))
        eps = 1e-12
        return np.log((1.0 + x) / (1.0 - x + eps))

    @staticmethod
    def _func_rev(y):
        # 對應 MATLAB 的 funcRev(y) = (exp(y)-1)/(exp(y)+1)
        e = np.exp(y)
        return (e - 1.0) / (e + 1.0 + 1e-12)

    def _edge_preserving_root(self, x):
        """
        近似 hmfm_v33 的 edge-preserving root filtering：
        這裡用多次 medianBlur 迭代來逼近，效能與穩定度比較好。
        x: float32, HxW, [-1,1]
        """
        yk = x.astype(np.float32).copy()
        last = yk
        for _ in range(self.iter_num):
            # OpenCV medianBlur 支援 float32，kernel size 需為奇數
            yk1 = cv2.medianBlur(yk, self.sv)

            # Hnew = mean2(abs(yk1.^2 - yk.^2))
            diff = np.mean(np.abs(yk1 * yk1 - yk * yk))

            if diff < self.sigma:
                last = yk1
                break
            yk = yk1
            last = yk1
        return last

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        輸入：frame_bgr  (uint8, BGR)
        輸出：強化後影像 (uint8, BGR)
        """

        if frame_bgr.ndim == 2:  # 灰階也先轉成 BGR 三通道處理
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)

        img = frame_bgr.copy().astype(np.uint8)

        # 避免極端值 under/over-shoot（對應 MATLAB 的 0→1, 255→254）
        img[img == 0] = 1
        img[img == 255] = 254

        # 正規化到 [0,1]
        imgf = img.astype(np.float32) / 255.0

        # BGR → HSV，取 V channel
        hsv = cv2.cvtColor(imgf, cv2.COLOR_BGR2HSV)
        v = hsv[..., 2]  # [0,1]

        # 映到 [-1,1]
        x = 2.0 * v - 1.0

        # === 1. Edge-preserving root signal y ===
        y = self._edge_preserving_root(x)

        # === 2. 非線性 detail signal d ===
        fx = self._func(x)
        f_minus_y = self._func(-y)
        d = self._func_rev(fx + f_minus_y)

        # === 3. (optional) contrast enhancement on y ===
        if self.ce_en:
            # y 在 [-1,1]，先轉回 [0,1] 再做 CLAHE
            y01 = np.clip((y + 1.0) * 0.5, 0.0, 1.0)
            y_u8 = (y01 * 255.0).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            y_equ = clahe.apply(y_u8).astype(np.float32) / 255.0
            y = 2.0 * y_equ - 1.0

        # === 4. Adaptive gain control ===
        beta = (self.gamma_max - self.gamma_min) / (1.0 - np.exp(-1.0))
        alpha = self.gamma_max - beta
        adapt_gamma = alpha + beta * np.exp(-np.abs(d) ** self.n)

        adapt_dw = self._func_rev(adapt_gamma * self._func(d))

        # === 5. Reconstruct ===
        z2 = self._func_rev(self._func(y) + self._func(adapt_dw))
        z2 = (1.0 + z2) * 0.5  # 回到 [0,1]

        # 把新的 V 填回 HSV，轉回 BGR
        hsv_out = hsv.copy()
        hsv_out[..., 2] = np.clip(z2, 0.0, 1.0)
        out_bgr = cv2.cvtColor(hsv_out, cv2.COLOR_HSV2BGR)

        out_u8 = np.clip(out_bgr * 255.0, 0, 255).astype(np.uint8)
        return out_u8
