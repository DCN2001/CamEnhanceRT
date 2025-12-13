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


def save_raw_video(frames, fps, filename):
    if not frames: return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (w, h))
    
    print(f"   -> 正在儲存原始影片: {filename} ...", end="")
    for f in frames:
        out.write(f)
    out.release()
    print(" [完成]")

def process_single_frame_enhance(frame, corrector, moire_reducer, brightness_corrector, smoother, sharpener, edge_smoother):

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
    corrector = LensCorrector(width=w, height=h)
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
            
        display_frame = corrector.process(frame.copy())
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
    filename_raw = f"raw_{timestamp}.mp4"          # 原始檔名
    filename_enhanced = f"enhanced_{timestamp}.mp4" # 優化檔名
    filename_compare = f"compare_{timestamp}.mp4" # 比較影片檔名
    
    # 儲存原始影片
    save_raw_video(raw_frames, src_fps, filename_raw)

    print("------------------------------------------------")
    print(f"[Phase 2] 開始處理: {filename_enhanced}")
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

    # --- Video Writers  ---
    target_fps = src_fps * 2 # 目標高幀率
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    
    # Writer 1: 純優化版 (正常寬度)
    writer_enhance = cv2.VideoWriter(filename_enhanced, fourcc, target_fps, (w, h))
    
    # Writer 2: 比較版 (兩倍寬度)
    # 解析度設定是 (寬, 高)，所以寬度乘以 2
    writer_compare = cv2.VideoWriter(filename_compare, fourcc, target_fps, (w * 2, h))

    # --- 預處理第一張 ---
    prev_raw = raw_frames[0] # 這裡需要明確保留原始的 prev frame
    prev_enhanced_bgr = process_single_frame_enhance(
        prev_raw, corrector, moire_reducer, brightness_corrector, 
        smoother, sharpener, edge_smoother
    )
    prev_img_rgb = cv2.cvtColor(prev_enhanced_bgr, cv2.COLOR_BGR2RGB)
    
    # 寫入第一張到 enhance 版
    writer_enhance.write(prev_enhanced_bgr)

    # 寫入第一張到 compare 版 (左: Raw Frame 0, 右: Enhanced Frame 0)
    # 使用 np.hstack 水平拼接
    compare_frame_0 = np.hstack([prev_raw, prev_enhanced_bgr])
    writer_compare.write(compare_frame_0)

    total_frames = len(raw_frames)
    
    # --- 主處理迴圈 ---
    for i in range(1, total_frames):
        # 取得當前的原始 Frame
        curr_raw = raw_frames[i]
        
        # A. 影像強化 (CPU)
        curr_enhanced_bgr = process_single_frame_enhance(
            curr_raw, corrector, moire_reducer, brightness_corrector, 
            smoother, sharpener, edge_smoother
        )
        curr_img_rgb = cv2.cvtColor(curr_enhanced_bgr, cv2.COLOR_BGR2RGB)

        # B. RIFE 插偵 (GPU)
        img0 = torch.from_numpy(prev_img_rgb.transpose(2, 0, 1)).to(device, non_blocking=True).unsqueeze(0).float() / 255.
        img1 = torch.from_numpy(curr_img_rgb.transpose(2, 0, 1)).to(device, non_blocking=True).unsqueeze(0).float() / 255.
        with torch.no_grad():
            mid_tensor = model.inference(img0, img1)
        mid_frame_rgb = (mid_tensor[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        mid_frame_bgr = cv2.cvtColor(mid_frame_rgb, cv2.COLOR_RGB2BGR)

        # --- C. 寫入影片  ---
        
        # 時間點 T.5 (插補幀)
        # Enhance版: 寫入中間幀
        writer_enhance.write(mid_frame_bgr)
        # Compare版: 左邊維持「上一張」Raw，右邊顯示「中間」插補幀
        compare_mid = np.hstack([prev_raw, mid_frame_bgr])
        writer_compare.write(compare_mid)

        # 時間點 T.0 (當前幀)
        # Enhance版: 寫入當前優化幀
        writer_enhance.write(curr_enhanced_bgr)
        # Compare版: 左邊更新為「當前」Raw，右邊顯示「當前」優化幀
        compare_curr = np.hstack([curr_raw, curr_enhanced_bgr])
        writer_compare.write(compare_curr)

        # --- D. 更新狀態 ---
        prev_img_rgb = curr_img_rgb
        # 重要：更新 prev_raw，供下一次迴圈的 T.5 時間點使用
        prev_raw = curr_raw 

        # Progress
        if i % 5 == 0 or i == total_frames - 1:
            progress = (i / (total_frames - 1)) * 100
            sys.stdout.write(f"\r[Processing] {progress:.1f}% Complete...")
            sys.stdout.flush()

    # 釋放所有 Writer
    writer_enhance.release()
    writer_compare.release()
    print(f"\n[Done] 全部完成！")
    print(f"       已儲存: {filename_raw}, {filename_enhanced}, {filename_compare}")
    print(">>> 準備回到錄影模式...\n")
    time.sleep(2)

# ==========================================
# 主程式 (循環結構)
# ==========================================
if __name__ == "__main__":
    
    print("Initializing")
    while True:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[Error] Camera not found!")
            time.sleep(1)
        else:
            break
        
    while True:
        # 錄影階段
        frames, recorded_fps = capture_phase_interactive()
        
        if len(frames) > 0:
            # 有資料 -> 進入後處理
            post_processing_phase(frames, recorded_fps)
        else:
            #  待機時按 Q -> 沒資料 -> 結束程式
            break
