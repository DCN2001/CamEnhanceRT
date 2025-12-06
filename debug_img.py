from main import process_frame
from lens_corrector import LensCorrector
from color_light_v2 import *  
from sharpen import UnsharpMask_Sharpener
import cv2
import os 
import numpy as np

org_path = "D:\study_file\EE_DIP\Final\Samples\office_ori.png"
save_path = "D:\study_file\EE_DIP\Final\Samples\office_after_sharp_v2.png"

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
#init sharpener
sharpener = UnsharpMask_Sharpener()
# sharpener = NUM_Sharpener()

processed = process_frame(img, corrector, moire_reducer, smoother, sharpener)
cv2.imshow("Input", img)
cv2.imshow("Processed", processed)
cv2.imwrite(save_path, processed)
cv2.waitKey(0)
cv2.destroyAllWindows()
