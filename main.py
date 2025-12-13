import cv2
import time
from lens_corrector import LensCorrector
from brightness import BrightnessCorrector
from sharpen import UnsharpMask_Sharpener
from denoise import GuidedFilterSmoother
from color_light import *

OUTPUT_raw_FOLDER = "raw_opencv_data"
os.makedirs(OUTPUT_raw_FOLDER, exist_ok=True)
OUTPUT_FOLDER = "photo"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def process_frame(frame, corrector, moire_reducer, brightness_corrector, smoother, sharpener, edge_smoother):

    
    # Edge-aware smoothing 
    frame = edge_smoother.process(frame)
    # Moire reduceer
    frame = moire_reducer(frame)
    # Correction
    frame = corrector.process(frame)
    # White balance
    #wb_raw = compute_grayworld_gains(frame)
    #wb_smooth = smoother.update_wb(wb_raw)
    #frame = apply_channel_gains(frame, wb_smooth, gain_cap=WB_GAIN_CAP)
    # Brightness
    #frame = brightness_corrector.process(frame)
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
    edge_smoother = GuidedFilterSmoother()

    while True:
        ret, frame = cap.read()
        if not ret: break


        display_frame = corrector.process(frame.copy())
        cv2.imshow('Original', display_frame)


        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        # 處理按鍵事件
        key = cv2.waitKey(1) & 0xFF

        # 'r' 鍵: 開始錄影
        '''
        if key == ord('r'):
            if not is_recording:
                is_recording = True
                recording_start_time = time.time()
                recorded_frames = []
                print(f"🔴 開始擷取原始 Frame... 預計錄製 {RECORDING_DURATION} 秒。")
                '''
        if key == ord('s'):
            processed_frame = process_frame(
                frame,
                corrector,
                moire_reducer,
                brightness_corrector,
                smoother,
                sharpener,
                edge_smoother
            )
            timestamp = int(time.time())
            image_filename = os.path.join(OUTPUT_FOLDER, f"photo_{timestamp}_ori.png")
            # Save as PNG with default compression
            cv2.imwrite(image_filename, frame)
            print(f"已儲存: {image_filename} (格式: .png)")
            ######################        
            #去除barrel effect
            #corrected_frame = corrector.process(frame)
            ######################      
            image_filename = os.path.join(OUTPUT_FOLDER, f"photo_{timestamp}.png")

            cv2.imwrite(image_filename, processed_frame)
            print(f"已儲存: {image_filename} (格式: .png)")
            
            cv2.imshow('ori', frame)
            cv2.imshow('Processed', processed_frame)
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
