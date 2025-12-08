import cv2
import torch
import pygame
import threading
import queue
import time
import numpy as np

from ECCV.RIFE_HDv3 import Model
from frameproc.lens_corrector import LensCorrector
from frameproc.color_light_v2 import *
from frameproc.sharpen import UnsharpMask_Sharpener

# ==========================================
# 全域設定與 Queue 定義
# ==========================================
# 限制佇列大小，確保低延遲。如果處理太慢，舊的 frame 會被丟棄。
raw_queue  = queue.Queue(maxsize=2)  # 存放原始 capture 的 frame
proc_queue = queue.Queue(maxsize=2)  # 存放經過前處理 (Lens correction) 的 frame
disp_queue = queue.Queue(maxsize=2)  # 存放準備好顯示的拼圖 (Original + Interpolated)

stop_flag = False

def process_frame(frame, corrector, moire_reducer, smoother, sharpener):
    # Correction
    frame = corrector.process(frame)
    """
    # Moire reduceer
    frame = moire_reducer(frame)
    # White balance
    wb_raw = compute_grayworld_gains(frame)
    wb_smooth = smoother.update_wb(wb_raw)
    frame = apply_channel_gains(frame, wb_smooth, gain_cap=WB_GAIN_CAP)
    # Brightness
    y_raw = compute_y_gain(frame, target_mean_y=TARGET_MEAN_Y)
    y_smooth = smoother.update_y(y_raw)
    frame = apply_y_gain(frame, y_smooth, gain_cap=Y_GAIN_CAP)
    # Tone map
    frame = tone_map_y_filmic(frame, strength=TM_FILMIC_STRENGTH)
    #Smoothing 
    frame = cv2.bilateralFilter(frame, d=7, sigmaColor=20, sigmaSpace=10)
    #Sharpening
    frame = sharpener.process(frame)
    """
    return frame



# ==========================================
# 1. Capture Thread: 負責讀取攝影機
# ==========================================
def capture_thread():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Error] Camera not found!")
        global stop_flag
        stop_flag = True
        return
    #----------------------
    # init 影像強化
    #----------------------
    h, w = [480,640]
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
    #init sharpener
    sharpener = UnsharpMask_Sharpener()
    print("[Thread 1] 影像強化 Init. OK")
    #---------------------
    #---------------------


    print("[Thread 1] Capture started.")
    while not stop_flag:
        ret, frame = cap.read()
        if not ret:
            continue


        # ---- 影像處理區塊 (CPU bound) ----
        processed_frame = process_frame(frame, corrector, moire_reducer, smoother, sharpener)
        # OpenCV 是 BGR ,pygame吃RGB, RIFE 原始訓練通常是 RGB，這裡轉 RGB。
        processed_frame_RGB = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        # --------------------------------
        
        try:
            proc_queue.put(processed_frame_RGB, block=False)
        except queue.Full:
            try:
                proc_queue.get_nowait()
                proc_queue.put(processed_frame_RGB, block=False)
            except queue.Empty:
                pass

            """
        # 策略：如果 Queue 滿了，丟棄最舊的，放入最新的
        try:
            raw_queue.put(frame, block=False)
        except queue.Full:
            try:
                raw_queue.get_nowait() # 丟棄舊的
                raw_queue.put(frame, block=False)
            except queue.Empty:
                pass # 極端情況下的 race condition 保護
    """
    cap.release()
    print("[Thread 1] Capture stopped.")
    
# ==========================================
# 2. Process Thread: 影像前處理 (Lens Correction 等)
#    此版整併入 Thread 1    
# ==========================================
"""    
def process_thread():
    print("[Thread 2] Process started.")
    while not stop_flag:
        try:
            # 設定 timeout 讓 thread 有機會檢查 stop_flag
            frame = raw_queue.get(timeout=1) 
        except queue.Empty:
            continue

        # ---- 影像處理區塊 (CPU bound) ----
        # 模擬 Lens Correction 或其他濾鏡
        # frame = cv2.GaussianBlur(frame, (3, 3), 0) 
        # 這裡可以直接做 Resize，減少後續 RIFE 的負擔 (如果需要的話)
        # --------------------------------
        
        try:
            proc_queue.put(frame, block=False)
        except queue.Full:
            try:
                proc_queue.get_nowait()
                proc_queue.put(frame, block=False)
            except queue.Empty:
                pass
"""
# ==========================================
# 3. Interpolation Thread: RIFE 推論 (GPU bound)
# ==========================================
def interpolation_thread():
    print("[Thread 3] Loading RIFE Model...")
    
    # 建議：在 Thread 內部初始設定 GPU 相關變數，或是使用全域的 model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 載入模型
    model = Model()
    model.load_model("train_log", -1)
    model.eval()
    model.device()
    
    print("[Thread 3] Model Loaded. RIFE Inference started.")
    
    prev_frame = None
    h, w = [480,640]
    while not stop_flag:
        try:
            curr_frame = proc_queue.get(timeout=1)
        except queue.Empty:
            continue

        if prev_frame is None:
            prev_frame = curr_frame
            continue

        # ==== RIFE Inference Start ====
        # 1. Pre-process: Numpy(BGR) -> Tensor(0-1)
        
        #img1 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)
        #img2 = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2RGB)

        t1 = torch.from_numpy(prev_frame.transpose(2,0,1)).float().unsqueeze(0).to(device) / 255.
        t2 = torch.from_numpy(curr_frame.transpose(2,0,1)).float().unsqueeze(0).to(device) / 255.

        # 2. Inference
        # 使用 torch.no_grad
        with torch.no_grad():
            mid_tensor = model.inference(t1, t2)
            # Post-process: Tensor -> Numpy (RGB)
            mid_frame = (mid_tensor[0].cpu().numpy().transpose(1,2,0) * 255).astype(np.uint8)

        # ==== 準備顯示用的畫面 ====
        # --- 第一幀 (T=0.0) ---
        # 左邊：Frame A, 右邊：Frame A (為了對齊起點)
        frame_step_1 = np.zeros((h, w*2, 3), dtype=np.uint8)
        frame_step_1[:, :w] = prev_frame
        frame_step_1[:, w:] = prev_frame 

        # --- 第二幀 (T=0.5) ---
        # 左邊：Frame A (保持不動), 右邊：Mid
        frame_step_2 = np.zeros((h, w*2, 3), dtype=np.uint8)
        frame_step_2[:, :w] = prev_frame # 左邊依然是 img1 (模擬 30fps 的停頓)
        frame_step_2[:, w:] = mid_frame  # 右邊變成插針結果
        # 將這兩張圖打包成一個 List 放進 Queue
        packet = [frame_step_1, frame_step_2]

        prev_frame = curr_frame # 更新
        # 更新 prev
        prev_frame = curr_frame

        # 放入 Display Queue
        try:
            disp_queue.put(packet, block=False)
        except queue.Full:
            try:
                disp_queue.get_nowait()
                disp_queue.put(packet, block=False)
            except queue.Empty:
                pass

# ==========================================
# Main Thread: Pygame 顯示與事件迴圈
# ==========================================
def main():
    global stop_flag
    
    # 1. 啟動子執行緒
    threads = [
        threading.Thread(target=capture_thread, daemon=True),
        #threading.Thread(target=process_thread, daemon=True),
        threading.Thread(target=interpolation_thread, daemon=True),
    ]
    for t in threads:
        t.start()

    # 2. 初始化 Pygame (必須在 Main Thread)
    pygame.init()
    
    # 這裡我們需要等待第一張圖來設定視窗大小，或者先寫死
    print("Waiting for first frame to init display...")
    # 從 Queue 拿出來的是一個 List: [frame_1, frame_2]
    first_packet = disp_queue.get() 
    
    # 取第一張圖來設定視窗大小
    first_frame = first_packet[0] 
    
    h, w_total, _ = first_frame.shape # first_frame 是 Numpy Array，可以取 shape
    
    win = pygame.display.set_mode((w_total, h))
    pygame.display.set_caption("Real-time RIFE: Original (Left) | Interpolated (Right)")
    clock = pygame.time.Clock()

    print("Display Loop Started.")
    
    # 用來暫存上一張畫面，如果 Queue 空了就顯示舊的，避免閃爍
    current_surface = pygame.surfarray.make_surface(first_frame.swapaxes(0,1))
    current_packet = [] # 用來暫存當前的播放序列
    try:
        while not stop_flag:
            if not current_packet:
                try:
                    # 這裡拿到的 frame_data 是一個 list: [step1, step2]
                    current_packet = disp_queue.get_nowait()
                except queue.Empty:
                    pass # Queue 空了就繼續用舊畫面或空轉
        
            # 如果有畫面要播
            if current_packet:
                # 拿出列表中的第一張
                frame_data = current_packet.pop(0) 
            
                # 轉 Surface 並顯示
                current_surface = pygame.surfarray.make_surface(frame_data.swapaxes(0,1))
                win.blit(current_surface, (0, 0))
                pygame.display.update()

            # 繪圖
            win.blit(current_surface, (0, 0))
            pygame.display.update()
            
            # 控制更新率 (這裡設高一點沒關係，因為實際張數受限於 Inference 速度)
            clock.tick(120)

            # 事件處理
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    stop_flag = True
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q: # 按 Q 退出
                        stop_flag = True

    except KeyboardInterrupt:
        stop_flag = True
    finally:
        print("Stopping...")
        stop_flag = True
        for t in threads:
            t.join(timeout=1.0)
        cap = cv2.VideoCapture(0) # 確保釋放
        cap.release()
        pygame.quit()
        print("Done.")

if __name__ == "__main__":
    main()