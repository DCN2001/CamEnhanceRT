import cv2
import numpy as np

"""
DEFAULT_K = np.array([
    [659.01, 0, 340.51],
    [0, 659.88, 257.33],
    [0, 0, 1]
], dtype=np.float32)
"""
DEFAULT_K = np.array([
    [659.67, 0, 341.83],
    [0, 660.35, 256.46],
    [0, 0, 1]
    ], dtype=np.float32)
#DEFAULT_D = np.array([-0.17080483, -0.41626244, -0.00029899, 0.00038767, 0.59050866], dtype=np.float32)
DEFAULT_D = np.array([-0.1814217253676248, -0.33976881927609837, -2.371429338371589e-05, 0.0006310712889170757, 0.43925857540927193], dtype=np.float32)


class LensCorrector:
    def __init__(self, width, height, K=DEFAULT_K, D=DEFAULT_D):
        """
        init
        預先計算 Mapping Tables
        """
        self.width = width
        self.height = height
        self.K = K
        self.D = D
        
        # (alpha=0, 裁切黑邊)
        self.new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, (width, height), 0, (width, height))
        
        # ROI
        self.x, self.y, self.w_roi, self.h_roi = roi
        
        # only init
        self.mapx, self.mapy = cv2.initUndistortRectifyMap(K, D, None, self.new_K, (width, height), 5)
        
        print(f"[LensCorrector] 初始化完成。輸入: {width}x{height} -> 有效ROI: {self.w_roi}x{self.h_roi}")

    def process(self, frame):
        # Remap
        dst = cv2.remap(frame, self.mapx, self.mapy, cv2.INTER_LINEAR)
        
        # corp
        cropped_dst = dst[self.y : self.y + self.h_roi,  self.x : self.x + self.w_roi]
        
        # optional : resize to 640x480 ,corpped 639x479
        final_frame = cv2.resize(cropped_dst, (self.width, self.height))
        
        return final_frame
