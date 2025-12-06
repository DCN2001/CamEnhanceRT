import cv2
import numpy as np


class GuidedFilterSmoother:
    """
    Edge-aware smoother using the guided filter for real-time denoising.
    Each color channel is filtered with the same luminance guidance so edges
    stay crisp while suppressing noise.
    """

    def __init__(self, radius=6, eps=1e-3, guidance_mode="luma"):
        self.radius = int(max(1, radius))
        self.eps = float(max(1e-6, eps))
        self.guidance_mode = guidance_mode
        self._ksize = (2 * self.radius + 1, 2 * self.radius + 1)

    def _box_filter(self, src):
        return cv2.boxFilter(src, -1, self._ksize, borderType=cv2.BORDER_REFLECT101)

    def _prepare_guidance(self, frame):
        if self.guidance_mode == "gray":
            guide = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif self.guidance_mode == "luma":
            guide = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        else:
            guide = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return guide.astype(np.float32) / 255.0

    def _guided_filter_single(self, guide, src):
        mean_g = self._box_filter(guide)
        mean_p = self._box_filter(src)
        mean_gp = self._box_filter(guide * src)
        cov_gp = mean_gp - mean_g * mean_p

        mean_gg = self._box_filter(guide * guide)
        var_g = mean_gg - mean_g * mean_g

        a = cov_gp / (var_g + self.eps)
        b = mean_p - a * mean_g

        mean_a = self._box_filter(a)
        mean_b = self._box_filter(b)
        return mean_a * guide + mean_b

    def process(self, frame, guidance_frame=None):
        if guidance_frame is None:
            guidance_frame = frame

        guide = self._prepare_guidance(guidance_frame)
        src = frame.astype(np.float32) / 255.0

        channels = cv2.split(src)
        filtered = [np.clip(self._guided_filter_single(guide, ch), 0.0, 1.0) for ch in channels]
        out = np.clip(cv2.merge(filtered) * 255.0, 0, 255).astype(np.uint8)
        return out

    __call__ = process
