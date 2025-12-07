import cv2
from lens_corrector import LensCorrector
from brightness import BrightnessCorrector
from sharpen import UnsharpMask_Sharpener
from denoise import GuidedFilterSmoother
from color_light import *
from app import StabilizerOnline


def process_frame(frame, corrector, stabilizer, moire_reducer, brightness_corrector, smoother, sharpener, edge_smoother):
    # distortion
    frame = corrector.process(frame)
    # stabilize（插這裡，符合 distortion -> stabilize -> smooth）
    frame = stabilizer.process(frame)
    # smooth
    frame = edge_smoother.process(frame)
    # moire / WB / brightness / sharpen 原樣
    frame = moire_reducer(frame)
    wb_raw = compute_grayworld_gains(frame)
    wb_smooth = smoother.update_wb(wb_raw)
    frame = apply_channel_gains(frame, wb_smooth, gain_cap=WB_GAIN_CAP)
    frame = brightness_corrector.process(frame)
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
    stabilizer = StabilizerOnline(
        ema_alpha=0.2,
        auto_disp=True, disp_range=(5, 25),
        no_crop=True, border_scale=1.03
    )

    while True:
        ret, frame = cap.read()
        if not ret: break

        processed_frame = process_frame(
            frame,
            corrector,
            stabilizer,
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
