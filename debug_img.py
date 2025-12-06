from main import process_frame
from lens_corrector import LensCorrector
from white_balance import *
from brightness import BrightnessCorrector
from sharpen import UnsharpMask_Sharpener
from denoise import GuidedFilterSmoother
import cv2
import os
import numpy as np


org_path = "/home/dcn2001/DIP/samples/red_jacket.png"
save_path = "/home/dcn2001/DIP/samples/red_jacket_processed_v2.png"

img = cv2.imread(org_path)
h, w = img.shape[:2]    

#init lens_corrector
corrector = LensCorrector(width=w, height=h)
#init moire reducer
moire_reducer = MoireReducerYCbCr(
        enable_notch=MOIRE_ENABLE_NOTCH,
        update_interval=MOIRE_UPDATE_INTERVAL,
        keep_center_radius=MOIRE_KEEP_CENTER_RADIUS,
        top_k=MOIRE_TOP_K,
        notch_sigma=MOIRE_NOTCH_SIGMA,
        peak_thresh_percentile=MOIRE_PEAK_THRESH_PERCENTILE,
        chroma_blur_ksize=MOIRE_CHROMA_BLUR_KSIZE,
        enable_chroma_blend=True,
        chroma_blend=CHROMA_BLEND,
    )
#init gain smoother
smoother = GainSmoother(alpha=SMOOTH_ALPHA, max_step=SMOOTH_MAX_STEP)
#init brightness corrector
brightness_corrector = BrightnessCorrector()
#init sharpener
sharpener = UnsharpMask_Sharpener()
#init edge-aware smoother
edge_smoother = GuidedFilterSmoother(radius=6, eps=1.5e-3, guidance_mode="luma")

processed = process_frame(img, corrector, moire_reducer, brightness_corrector, smoother, sharpener, edge_smoother)
cv2.imwrite(save_path, processed)
