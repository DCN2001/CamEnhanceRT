import cv2
from lens_corrector import LensCorrector
from white_balance import *
from brightness import BrightnessCorrector
from sharpen import UnsharpMask_Sharpener
from denoise import GuidedFilterSmoother


def process_frame(frame, corrector, moire_reducer, brightness_corrector, smoother, sharpener, edge_smoother):
    # Correction
    frame = corrector.process(frame)
    # Edge-aware smoothing (guided filter keeps edges sharp while reducing noise)
    if edge_smoother is not None:
        frame = edge_smoother.process(frame)
    # Moire reduceer
    frame = moire_reducer(frame)
    # White balance
    wb_raw = compute_grayworld_gains(frame)
    wb_smooth = smoother.update_wb(wb_raw)
    frame = apply_channel_gains(frame, wb_smooth, gain_cap=WB_GAIN_CAP)
    # Brightness
    frame = brightness_corrector.process(frame)
    # Denoise
    # frame = cv2.bilateralFilter(frame, d=7, sigmaColor=20, sigmaSpace=10)
    # Sharpening
    frame = sharpener.process(frame)
    return frame

#---------------------------------------------------------------------------------------------------------------------------------
def main():
    cap = cv2.VideoCapture(0) # check cam index
    if not cap.isOpened():
        print("無法開啟攝影機")
        return

    ret, frame = cap.read()
    if not ret: return
    
    h, w = frame.shape[:2]
    print(f"攝影機解析度: {w}x{h}")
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

    # init edge-aware smoother
    edge_smoother = GuidedFilterSmoother(radius=6, eps=1.5e-3, guidance_mode="luma")

    while True:
        ret, frame = cap.read()
        if not ret: break

        processed_frame = process_frame(
            frame,
            corrector,
            moire_reducer,
            brightness_corrector,
            smoother,
            sharpener,
            edge_smoother,
        )

        cv2.imshow('Original', frame)
        cv2.imshow('Processed', processed_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
