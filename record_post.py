import cv2
import torch
import numpy as np
import time
import sys
import os
from datetime import datetime

# 影像強化模組
from ECCV.RIFE_HDv3 import Model
from lens_corrector import LensCorrector
from brightness import BrightnessCorrector
from sharpen import UnsharpMask_Sharpener
from denoise import GuidedFilterSmoother
from color_light import *

# ==========================================
# 設定參數
# ==========================================
RECORD_SECONDS = 8
RESOLUTION = (640, 480) # (W, H)


def process_single_frame_enhance(frame, corrector, moire_reducer, brightness_corrector, smoother, sharpener, edge_smoother):
    # Correction
    frame = corrector.process(frame)

    # Edge-aware smoothing 
    frame = edge_smoother.process(frame)
    # Moire reduceer
    frame = moire_reducer(frame)
    # White balance
    wb_raw = compute_grayworld_gains(frame)
    wb_smooth = smoother.update_wb(wb_raw)
    frame = apply_channel_gains(frame, wb_smooth, gain_cap=WB_GAIN_CAP)
    # Brightness
    # frame = brightness_corrector.process(frame)
    # Sharpening
    frame = sharpener.process(frame)

    return frame

# ==========================================
# 1. 錄影階段
# ==========================================
def capture_phase_interactive():
    raw_frames = []
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Error] Camera not found!")
        return [], 0

    w, h = RESOLUTION
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    if actual_fps == 0: actual_fps = 30

    print("\n================================================")
    print(f"[Phase 1] 攝影機就緒。等待指令...")
    print("          [R] -> 開始錄影")
    print("          [Q] -> 關閉程式")
    print("================================================")

    recording = False
    start_time = 0
    frames_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        display_frame = frame.copy()
        key = cv2.waitKey(1) & 0xFF

        # --- Recording ---
        if recording:
            raw_frames.append(frame) 
            frames_count += 1
            
            elapsed = time.time() - start_time
            remaining = RECORD_SECONDS - elapsed
            
            cv2.circle(display_frame, (30, 30), 10, (0, 0, 255), -1) 
            cv2.putText(display_frame, f"REC {remaining:.1f}s", (50, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            if elapsed >= RECORD_SECONDS:
                print("\n錄影結束")
                break # 跳出 while
                
        # --- Standby ---
        else:
            cv2.putText(display_frame, "STANDBY - Press 'r' to Record", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, "Press 'q' to Quit", (20, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            if key == ord('r'):
                print("\n錄影中...")
                recording = True
                start_time = time.time()
                frames_count = 0 
                raw_frames = [] 

            if key == ord('q'):
                print("\nAbort... ")
                raw_frames = [] # 確保清空
                break

        cv2.imshow('Camera Preview', display_frame)

    cap.release()
    cv2.destroyAllWindows()
    
    # 計算實際 FPS
    total_time = time.time() - start_time if recording else 0
    recorded_fps = frames_count / total_time if total_time > 0 else actual_fps
    
    return raw_frames, recorded_fps

# ==========================================
# 2. 後處理階段 (自動產生檔名)
# ==========================================
def post_processing_phase(raw_frames, src_fps):
    if len(raw_frames) < 2:
        return

    # --- 產生檔名 (ex: result_20251209_163055.mp4) ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"result_{timestamp}.mp4"

    print("------------------------------------------------")
    print(f"[Phase 2] 開始處理: {output_filename}")
    print("------------------------------------------------")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Init Models
    model = Model()
    model.load_model("train_log", -1)
    model.eval()
    model.device()

    h, w = raw_frames[0].shape[:2]
    corrector = LensCorrector(width=w, height=h)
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
    smoother = GainSmoother(alpha=SMOOTH_ALPHA, max_step=SMOOTH_MAX_STEP)
    brightness_corrector = BrightnessCorrector()
    sharpener = UnsharpMask_Sharpener()
    edge_smoother = GuidedFilterSmoother(radius=6, eps=1.5e-3, guidance_mode="luma")

    # Video Writer
    target_fps = src_fps * 2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    video_writer = cv2.VideoWriter(output_filename, fourcc, target_fps, (w, h))

    # Pre-process first frame
    prev_raw = raw_frames[0]
    prev_enhanced_bgr = process_single_frame_enhance(
        prev_raw, corrector, moire_reducer, brightness_corrector, 
        smoother, sharpener, edge_smoother
    )
    prev_img_rgb = cv2.cvtColor(prev_enhanced_bgr, cv2.COLOR_BGR2RGB)
    
    video_writer.write(prev_enhanced_bgr) # Write frame 1

    total_frames = len(raw_frames)
    
    # Processing Loop
    for i in range(1, total_frames):
        curr_raw = raw_frames[i]
        
        # Enhance
        curr_enhanced_bgr = process_single_frame_enhance(
            curr_raw, corrector, moire_reducer, brightness_corrector, 
            smoother, sharpener, edge_smoother
        )
        curr_img_rgb = cv2.cvtColor(curr_enhanced_bgr, cv2.COLOR_BGR2RGB)

        # RIFE Interpolation
        img0 = torch.from_numpy(prev_img_rgb.transpose(2, 0, 1)).to(device, non_blocking=True).unsqueeze(0).float() / 255.
        img1 = torch.from_numpy(curr_img_rgb.transpose(2, 0, 1)).to(device, non_blocking=True).unsqueeze(0).float() / 255.

        with torch.no_grad():
            mid_tensor = model.inference(img0, img1)
        
        mid_frame_rgb = (mid_tensor[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        mid_frame_bgr = cv2.cvtColor(mid_frame_rgb, cv2.COLOR_RGB2BGR)

        # Write
        video_writer.write(mid_frame_bgr)     # 中間幀
        video_writer.write(curr_enhanced_bgr) # 當前幀

        prev_img_rgb = curr_img_rgb

        # Progress
        if i % 5 == 0 or i == total_frames - 1:
            progress = (i / (total_frames - 1)) * 100
            sys.stdout.write(f"\r[Processing] {progress:.1f}% Complete...")
            sys.stdout.flush()

    video_writer.release()
    print(f"\n[Done] 儲存完成: {output_filename}")
    print(">>> 準備回到錄影模式...\n")

# ==========================================
# 主程式 (循環結構)
# ==========================================
if __name__ == "__main__":
    
    print("Initializing")
    
    while True:
        # 錄影階段
        frames, recorded_fps = capture_phase_interactive()
        
        if len(frames) > 0:
            # 有資料 -> 進入後處理
            post_processing_phase(frames, recorded_fps)
        else:
            #  待機時按 Q -> 沒資料 -> 結束程式
            break