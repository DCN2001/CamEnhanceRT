import cv2
import torch
import pygame
import threading
import queue
import time
import numpy as np
import collections

from ECCV.RIFE_HDv3 import Model
# 影像強化模組
from lens_corrector import LensCorrector
from brightness import BrightnessCorrector
from sharpen import UnsharpMask_Sharpener
from denoise import GuidedFilterSmoother
from color_light import *
from app import StabilizerOnline

# ==========================================
# 全域設定與 Queue 定義
# ==========================================
proc_queue = queue.Queue(maxsize=2)  # 存放處理後 frame
disp_queue = queue.Queue(maxsize=2)  # 存放準備好顯示的影像List [(Original + Original),(Original + Interpolated)]

stop_flag = False

def process_frame(frame, corrector, moire_reducer, brightness_corrector, smoother, sharpener, edge_smoother):
    """
    # Edge-aware smoothing 
    frame = edge_smoother.process(frame)
    # Moire reduceer
    frame = moire_reducer(frame)
    """
    # Correction
    frame = corrector.process(frame)
    """
    # White balance
    wb_raw = compute_grayworld_gains(frame)
    wb_smooth = smoother.update_wb(wb_raw)
    frame = apply_channel_gains(frame, wb_smooth, gain_cap=WB_GAIN_CAP)
    # Brightness
    #frame = brightness_corrector.process(frame)
    # Sharpening
    frame = sharpener.process(frame)
    """
    return frame



# ==========================================
# 1. Capture Thread: cap.read() and process_frame()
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
    #init brightness corrector
    brightness_corrector = BrightnessCorrector()
    #init sharpener
    sharpener = UnsharpMask_Sharpener() 
    # init edge-aware smoother
    edge_smoother = GuidedFilterSmoother(radius=6, eps=1.5e-3, guidance_mode="luma")
    print("[Thread 1] 影像強化 Init. OK")
    #---------------------
    #---------------------


    print("[Thread 1] Capture started.")
    while not stop_flag:
        ret, frame = cap.read()
        if not ret:
            continue


        # ---- 影像處理區塊 (CPU bound) ----
        processed_frame = process_frame(
            frame,
            corrector,
            moire_reducer,
            brightness_corrector,
            smoother,
            sharpener,
            edge_smoother,
        )
        # RIFE, pygame吃RGB，OpenCV 是BGR,這裡轉RGB。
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

    cap.release()
    print("[Thread 1] Capture stopped.")
    
# ==========================================
# 2. Interpolation Thread: RIFE  (GPU bound)
# ==========================================
def interpolation_thread():
    print("[Thread 3] Loading RIFE Model...")
    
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

        # RIFE Inference
        # 1. Pre-process: Numpy(BGR) -> Tensor(0-1)

        t1 = torch.from_numpy(prev_frame.transpose(2,0,1)).float().unsqueeze(0).to(device) / 255.
        t2 = torch.from_numpy(curr_frame.transpose(2,0,1)).float().unsqueeze(0).to(device) / 255.

        # 2. Inference
        with torch.no_grad():
            mid_tensor = model.inference(t1, t2)
            # Post-process: Tensor -> Numpy (RGB)
            mid_frame = (mid_tensor[0].cpu().numpy().transpose(1,2,0) * 255).astype(np.uint8)

        # ==== 準備顯示用的畫面 ====
        # --- 第一幀 (T=0.0) ---
        # 左邊：Frame A, 右邊：Frame A (對齊起點)
        frame_step_1 = np.zeros((h, w*2, 3), dtype=np.uint8)
        frame_step_1[:, :w] = prev_frame
        frame_step_1[:, w:] = prev_frame 

        # --- 第二幀 (T=0.5) ---
        # 左邊：Frame A (保持不動), 右邊：Mid
        frame_step_2 = np.zeros((h, w*2, 3), dtype=np.uint8)
        frame_step_2[:, :w] = prev_frame # 左邊未更新
        frame_step_2[:, w:] = mid_frame  # 右邊為插偵結果
        # 將這兩張圖打包成一個 List 放進 Queue
        packet = [frame_step_1, frame_step_2]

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
# Main Thread: Pygame 顯示迴圈
# ==========================================
def main():
    global stop_flag

    while True:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[Error] Camera not found!")
            time.sleep(1)
        else:
            break


    # 1. 啟動子執行緒
    threads = [
        threading.Thread(target=capture_thread, daemon=True),
        #threading.Thread(target=process_thread, daemon=True),
        threading.Thread(target=interpolation_thread, daemon=True),
    ]
    for t in threads:
        t.start()

    # 2. 初始化 Pygame
    pygame.init()
    
    print("Waiting for first frame...")
    first_packet = disp_queue.get() 
    first_frame = first_packet[0] 
    h, w_total, _ = first_frame.shape
    
    win = pygame.display.set_mode((w_total, h))
    pygame.display.set_caption("Adaptive Pacing RIFE")
    clock = pygame.time.Clock()

    # ==========================================
    # 幀率平滑控制變數
    # ==========================================
    current_packet = first_packet # 當前持有的一組 [Frame A, Frame B]
    packet_idx = 0                # 目前播到這組的第幾張 (0 或 1)
    
    last_packet_arrival_time = time.time() # 上一次從 Queue 拿到資料的時間
    last_frame_switch_time = time.time()   # 上一次畫面切換的時間
    
    # 用來計算移動平均的 Buffer (存最近 5 次的間隔)
    arrival_intervals = collections.deque(maxlen=5) 
    
    # 預設每張圖停留時間 (假設 GPU 跑 30fps = 33ms 一組, 每張圖停留 16.5ms)
    estimated_frame_duration = 0.0165 

    # 用來顯示畫面的 Surface
    current_surface = pygame.surfarray.make_surface(current_packet[0].swapaxes(0,1))

    try:
        while not stop_flag:
            now = time.time()
            
            # ==========================================
            # 策略 1: 檢查是否有「更新」的 Packet
            # 如果 Queue 有貨，代表 GPU 算好了，我們必須立刻跟上，不能因為 Delay 而產生延遲
            # ==========================================
            try:
                # 嘗試拿新資料
                new_packet = disp_queue.get_nowait()
                
                # --- 統計與計算平滑時間 ---
                dt = now - last_packet_arrival_time
                last_packet_arrival_time = now
                
                # 過濾極端值 (例如程式剛啟動 dt 會很大)
                if dt < 1.0: 
                    arrival_intervals.append(dt)
                
                # 計算平均生成間隔 (Inference Interval)
                if len(arrival_intervals) > 0:
                    avg_interval = sum(arrival_intervals) / len(arrival_intervals)
                    # 我們一組有 2 張圖，所以每張圖顯示時間應為間隔的一半
                    # 乘上 0.9 是一個「稍微快一點」的係數，避免緩衝區堆積
                    estimated_frame_duration = (avg_interval / 2) * 0.9
                
                # --- 更新當前播放內容 ---
                current_packet = new_packet
                packet_idx = 0 # 重置為第一張 (Frame A)
                
                # 強制立即更新畫面 (減少延遲)
                current_surface = pygame.surfarray.make_surface(current_packet[0].swapaxes(0,1))
                last_frame_switch_time = now
                
            except queue.Empty:
                # ==========================================
                # 策略 2: Queue 沒貨，執行平滑播放邏輯
                # 檢查是否該切換到同一組的第 2 張圖 (Mid Frame)
                # ==========================================
                if packet_idx == 0:
                    # 如果距離上次更新已經過了「預估時間」
                    if (now - last_frame_switch_time) >= estimated_frame_duration:
                        # 切換到 Frame B (Mid)
                        packet_idx = 1
                        current_surface = pygame.surfarray.make_surface(current_packet[1].swapaxes(0,1))
                        last_frame_switch_time = now
                
                # 如果 packet_idx == 1，代表這組播完了，
                # 但 Queue 還是空的 (GPU 變慢了)，我們只能繼續顯示這張圖等待...
                pass

            # ==========================================
            # 繪圖與 Pygame 更新
            # ==========================================
            win.blit(current_surface, (0, 0))
            pygame.display.update()

            # 避免 CPU 100% 空轉
            clock.tick(200) 

            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                    stop_flag = True

    except KeyboardInterrupt:
        stop_flag = True
    finally:
        print("Stopping...")
        stop_flag = True
        for t in threads:
            t.join(timeout=1.0)
        cap = cv2.VideoCapture(0)
        cap.release()
        pygame.quit()
        print("Done.")

if __name__ == "__main__":
    main()
