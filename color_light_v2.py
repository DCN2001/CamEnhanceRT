import cv2
import numpy as np
import os
import glob

INPUT_FOLDER = "./raw_opencv_data"
VIDEO_FILE_PATTERN = os.path.join(INPUT_FOLDER, "raw_video_*.npz")
WINDOW_NAME = "Processed Viewer (q: stop/quit, a/d: switch file)"

# 播放
TARGET_FPS = 30
DELAY_MS = int(1000 / TARGET_FPS)

# 功能開關
ENABLE_MOIRE_REDUCTION = True
ENABLE_WB = True
ENABLE_BRIGHTNESS = True
ENABLE_TONEMAP = True

# output
EXPORT_AVI = True
OUTPUT_AVI_FOLDER = "./output_avi"
OUTPUT_FOURCC = "XVID"  # 可改 "MJPG"

# brightness 目標
TARGET_MEAN_Y = 115

#（WB/Brightness gain smoothing）
SMOOTH_ALPHA = 0.95
SMOOTH_MAX_STEP = 0.03
WB_GAIN_CAP = (0.6, 1.8)
Y_GAIN_CAP = (0.8, 1.4)

# ====== Moire 波紋 reducer 參數 ======
MOIRE_ENABLE_NOTCH = True
MOIRE_UPDATE_INTERVAL = 10
MOIRE_KEEP_CENTER_RADIUS = 18
MOIRE_TOP_K = 6                 
MOIRE_NOTCH_SIGMA = 5           
MOIRE_PEAK_THRESH_PERCENTILE = 99.85  # >99.7
MOIRE_CHROMA_BLUR_KSIZE = 1     # 1 = 不blur

# 色彩保留
ENABLE_CHROMA_BLEND = True
CHROMA_BLEND = 0.7              # 0.6~0.8

# ====== Tone mapping 設定（只動Y）======
TONEMAP_METHOD = "filmic"
TM_FILMIC_STRENGTH = 0.65  # 0.65~0.85

TM_CLAHE_CLIP = 1.6             # 1.2~2.0
TM_CLAHE_TILE = (8, 8)


# =========================
#  工具：確保 uint8 BGR
# =========================
def ensure_uint8_bgr(frame):
    if frame.dtype != np.uint8:
        f = frame.astype(np.float32)
        if f.max() <= 1.5:
            f = f * 255.0
        frame = np.clip(f, 0, 255).astype(np.uint8)
    if not frame.flags["C_CONTIGUOUS"]:
        frame = np.ascontiguousarray(frame)
    return frame


# =========================
#  gain smoothing
# =========================
class GainSmoother:
    def __init__(self, alpha=0.95, max_step=0.03):
        self.alpha = alpha
        self.max_step = max_step
        self.wb = None
        self.y_gain = None

    def _smooth(self, prev, cur):
        if prev is None:
            return cur
        sm = self.alpha * prev + (1 - self.alpha) * cur
        sm = np.clip(sm, prev * (1 - self.max_step), prev * (1 + self.max_step))
        return sm

    def update_wb(self, gains_bgr):
        gains = np.array(gains_bgr, dtype=np.float32)
        self.wb = self._smooth(self.wb, gains)
        return self.wb

    def update_y(self, gain):
        gain = float(gain)
        self.y_gain = self._smooth(self.y_gain, gain)
        return float(self.y_gain)


# =========================
#  白平衡：gray-world
# =========================

def compute_grayworld_gains(img_bgr,
                            order=1,          
                            p=6,              
                            sigma=1.5,        
                            exclude_sat=True  
                           ):

    img = img_bgr.astype(np.float32)

    if sigma and sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

    if order == 1:
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)  
    elif order == 2:
        gxx = cv2.Sobel(img, cv2.CV_32F, 2, 0, ksize=3)
        gyy = cv2.Sobel(img, cv2.CV_32F, 0, 2, ksize=3)
        grad = np.sqrt(gxx * gxx + gyy * gyy)
    else:
        raise ValueError("order must be 1 or 2")

    if exclude_sat:
        y = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
        mask = (y < 245).astype(np.float32)  
        grad = grad * mask[:, :, None]

    eps = 1e-6
    g = np.maximum(grad, 0.0)
    gp = np.power(g + eps, p)
    Ec = np.power(np.mean(gp, axis=(0, 1)) + eps, 1.0 / p)  

    meanE = float(np.mean(Ec))
    gains = meanE / (Ec + eps)  

    return gains.tolist()


def apply_channel_gains(img_bgr, gains_bgr, gain_cap=(0.6, 1.8)):
    gb, gg, gr = gains_bgr
    gb = float(np.clip(gb, gain_cap[0], gain_cap[1]))
    gg = float(np.clip(gg, gain_cap[0], gain_cap[1]))
    gr = float(np.clip(gr, gain_cap[0], gain_cap[1]))

    img = img_bgr.astype(np.float32)
    b, g, r = cv2.split(img)
    b *= gb; g *= gg; r *= gr
    out = cv2.merge([b, g, r])
    return np.clip(out, 0, 255).astype(np.uint8)


# =========================
#  Brightness：轉YCbCr，只動 Y
# =========================
def compute_y_gain(img_bgr, target_mean_y=TARGET_MEAN_Y, p=60):
    #y = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    #cur = max(float(np.mean(y)), 1.0)
    #return float(target_mean_y / cur)
    y = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
    ref = np.percentile(y, p)  
    ref = max(ref, 1.0)
    return float(target_mean_y / ref)
def apply_y_gain(img_bgr, y_gain, gain_cap=Y_GAIN_CAP):
    y_gain = float(np.clip(y_gain, gain_cap[0], gain_cap[1]))
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32) * y_gain
    ycrcb[:, :, 0] = np.clip(y, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


# =========================
#  tone mapping
# =========================
def tone_map_y_clahe(img_bgr, clip_limit=1.6, tile_grid_size=(8, 8)):
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    y2 = clahe.apply(y)
    return cv2.cvtColor(cv2.merge([y2, cr, cb]), cv2.COLOR_YCrCb2BGR)

def tone_map_y_filmic(img_bgr, strength=0.85):
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    y_f = y.astype(np.float32) / 255.0
    k = 0.35
    y_tm = y_f / (y_f + k)
    y_out = (1 - strength) * y_f + strength * y_tm

    y2 = np.clip(y_out * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([y2, cr, cb]), cv2.COLOR_YCrCb2BGR)


# =========================
#  明暗波紋處理（不確定是不是Moire波）
# =========================
def _fftshift2(x):
    return np.fft.fftshift(x, axes=(0, 1))

def _ifftshift2(x):
    return np.fft.ifftshift(x, axes=(0, 1))

def _dft2_real(img_float32):
    dft = cv2.dft(img_float32, flags=cv2.DFT_COMPLEX_OUTPUT)  # HxWx2
    return _fftshift2(dft)

def _idft2_real(dft_shifted):
    dft = _ifftshift2(dft_shifted)
    out = cv2.idft(dft, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    return out

def _build_notch_mask(mag, keep_center_radius=18, top_k=6, notch_sigma=5, peak_thresh_percentile=99.85):
    H, W = mag.shape
    cy, cx = H // 2, W // 2

    yy, xx = np.ogrid[:H, :W]
    rr2 = (yy - cy) ** 2 + (xx - cx) ** 2
    mag2 = mag.copy()
    mag2[rr2 <= keep_center_radius ** 2] = 0

    thr = np.percentile(mag2, peak_thresh_percentile)
    if thr <= 0:
        return np.ones((H, W), np.float32)

    candidates = np.argwhere(mag2 >= thr)
    if candidates.size == 0:
        return np.ones((H, W), np.float32)

    vals = mag2[candidates[:, 0], candidates[:, 1]]
    order = np.argsort(vals)[::-1]
    candidates = candidates[order[:top_k]]

    mask = np.ones((H, W), np.float32)

    def gaussian_notch(center_y, center_x, sigma):
        dy2 = (yy - center_y) ** 2
        dx2 = (xx - center_x) ** 2
        return np.exp(-(dy2 + dx2) / (2 * sigma * sigma)).astype(np.float32)

    for (py, px) in candidates:
        sy, sx = (2 * cy - py) % H, (2 * cx - px) % W
        mask *= (1.0 - gaussian_notch(py, px, notch_sigma))
        mask *= (1.0 - gaussian_notch(sy, sx, notch_sigma))

    return np.clip(mask, 0.2, 1.0)

class MoireReducerYCbCr:
    def __init__(
        self,
        enable_notch=True,
        update_interval=10,
        keep_center_radius=18,
        top_k=6,
        notch_sigma=5,
        peak_thresh_percentile=99.85,
        chroma_blur_ksize=1,
        enable_chroma_blend=True,
        chroma_blend=0.7,
    ):
        self.enable_notch = enable_notch
        self.update_interval = update_interval
        self.keep_center_radius = keep_center_radius
        self.top_k = top_k
        self.notch_sigma = notch_sigma
        self.peak_thresh_percentile = peak_thresh_percentile
        self.chroma_blur_ksize = chroma_blur_ksize
        self.enable_chroma_blend = enable_chroma_blend
        self.chroma_blend = float(chroma_blend)

        self.frame_count = 0
        self.mask = None
        self.shape = None

    def _maybe_update_mask(self, chroma_plane_float32):
        H, W = chroma_plane_float32.shape
        if (self.mask is None) or (self.shape != (H, W)) or (self.frame_count % self.update_interval == 0):
            dft = _dft2_real(chroma_plane_float32)
            mag = cv2.magnitude(dft[:, :, 0], dft[:, :, 1])
            mag = cv2.GaussianBlur(mag, (0, 0), 2.0)
            self.mask = _build_notch_mask(
                mag,
                keep_center_radius=self.keep_center_radius,
                top_k=self.top_k,
                notch_sigma=self.notch_sigma,
                peak_thresh_percentile=self.peak_thresh_percentile
            )
            self.shape = (H, W)

    def _apply_notch(self, plane_float32):
        dft = _dft2_real(plane_float32)
        dft[:, :, 0] *= self.mask
        dft[:, :, 1] *= self.mask
        return _idft2_real(dft)

    def __call__(self, frame_bgr_uint8):
        self.frame_count += 1

        ycrcb = cv2.cvtColor(frame_bgr_uint8, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)

        cr0 = cr.astype(np.float32)
        cb0 = cb.astype(np.float32)

        cr_f = cr0 - 128.0
        cb_f = cb0 - 128.0

        if self.enable_notch:
            self._maybe_update_mask(cb_f)
            cb_f2 = self._apply_notch(cb_f)
            cr_f2 = self._apply_notch(cr_f)
        else:
            cb_f2, cr_f2 = cb_f, cr_f

        cb_f2 += 128.0
        cr_f2 += 128.0

        k = self.chroma_blur_ksize
        if k and k >= 3 and k % 2 == 1:
            cb_f2 = cv2.GaussianBlur(cb_f2, (k, k), 0)
            cr_f2 = cv2.GaussianBlur(cr_f2, (k, k), 0)

        # ✅ chroma blend：保留原始色彩避免“不鮮明”
        if self.enable_chroma_blend:
            a = np.clip(self.chroma_blend, 0.0, 1.0)
            cb_mix = a * cb_f2 + (1 - a) * cb0
            cr_mix = a * cr_f2 + (1 - a) * cr0
        else:
            cb_mix, cr_mix = cb_f2, cr_f2

        cb2 = np.clip(cb_mix, 0, 255).astype(np.uint8)
        cr2 = np.clip(cr_mix, 0, 255).astype(np.uint8)

        out = cv2.merge([y, cr2, cb2])
        return cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)


# =========================
#  處理順序：moire -> WB -> brightness -> tone mapping
# =========================
# def process_frame(frame_bgr, moire_reducer, smoother):
#     img = frame_bgr

#     if ENABLE_MOIRE_REDUCTION and moire_reducer is not None:
#         img = moire_reducer(img)

#     if ENABLE_WB and smoother is not None:
#         wb_raw = compute_grayworld_gains(img)
#         wb_smooth = smoother.update_wb(wb_raw)
#         img = apply_channel_gains(img, wb_smooth, gain_cap=WB_GAIN_CAP)

#     if ENABLE_BRIGHTNESS and smoother is not None:
#         y_raw = compute_y_gain(img, target_mean_y=TARGET_MEAN_Y)
#         y_smooth = smoother.update_y(y_raw)
#         img = apply_y_gain(img, y_smooth, gain_cap=Y_GAIN_CAP)

#     if ENABLE_TONEMAP:
#         if TONEMAP_METHOD == "clahe":
#             img = tone_map_y_clahe(img, clip_limit=TM_CLAHE_CLIP, tile_grid_size=TM_CLAHE_TILE)
#         elif TONEMAP_METHOD == "filmic":
#             img = tone_map_y_filmic(img, strength=TM_FILMIC_STRENGTH)

#     return img


# =========================
#  播放 + 切檔
# =========================
def load_and_play_video(filename, file_index, total_files):
    print(f"\n▶️ 正在載入影片檔案: {os.path.basename(filename)} ({file_index + 1}/{total_files})...")

    try:
        data = np.load(filename)
        frame_names = sorted(data.files)
        total_frames = len(frame_names)

        if total_frames == 0:
            print(f"⚠️ 警告: 檔案 {filename} 中沒有找到任何 Frame。")
            return 'continue'

        first_frame = ensure_uint8_bgr(data[frame_names[0]])
        if first_frame.ndim != 3 or first_frame.shape[2] != 3:
            raise ValueError(f"Frame格式不是BGR彩色影像，shape={first_frame.shape}")
        h, w = first_frame.shape[:2]

        # 每個檔案重置狀態（不要跨檔延續）
        smoother = GainSmoother(alpha=SMOOTH_ALPHA, max_step=SMOOTH_MAX_STEP)

        moire_reducer = MoireReducerYCbCr(
            enable_notch=MOIRE_ENABLE_NOTCH,
            update_interval=MOIRE_UPDATE_INTERVAL,
            keep_center_radius=MOIRE_KEEP_CENTER_RADIUS,
            top_k=MOIRE_TOP_K,
            notch_sigma=MOIRE_NOTCH_SIGMA,
            peak_thresh_percentile=MOIRE_PEAK_THRESH_PERCENTILE,
            chroma_blur_ksize=MOIRE_CHROMA_BLUR_KSIZE,
            enable_chroma_blend=ENABLE_CHROMA_BLEND,
            chroma_blend=CHROMA_BLEND,
        ) if ENABLE_MOIRE_REDUCTION else None

        writer = None
        if EXPORT_AVI:
            os.makedirs(OUTPUT_AVI_FOLDER, exist_ok=True)
            base = os.path.splitext(os.path.basename(filename))[0]
            out_avi_path = os.path.join(OUTPUT_AVI_FOLDER, f"{base}_processed.avi")
            fourcc = cv2.VideoWriter_fourcc(*OUTPUT_FOURCC)
            writer = cv2.VideoWriter(out_avi_path, fourcc, TARGET_FPS, (w, h))
            if not writer.isOpened():
                writer = None
                print("⚠️ 無法建立 VideoWriter，將只播放不輸出。")
            else:
                print(f"💾 會輸出AVI到：{out_avi_path}")

        print(f"共 {total_frames} 幀，開始播放...")

        for i, name in enumerate(frame_names):
            frame_data = ensure_uint8_bgr(data[name])

            processed = process_frame(frame_data, moire_reducer, smoother)

            # 顯示資訊
            show = processed.copy()
            info_text = f"File: {file_index + 1}/{total_files} | Frame: {i + 1}/{total_frames}"
            cv2.putText(
                show, info_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 0), 2
            )

            cv2.imshow(WINDOW_NAME, show)

            if writer is not None:
                writer.write(processed)

            key = cv2.waitKey(DELAY_MS) & 0xFF
            if key == ord('q'):
                print("⏸️ 影片播放中斷，進入檔案切換模式。")
                if writer is not None:
                    writer.release()
                return 'switch'

        if writer is not None:
            writer.release()

        print("🎬 影片播放完畢。進入檔案切換模式。")
        return 'switch'

    except Exception as e:
        print(f"❌ 載入或播放檔案失敗: {filename}. 錯誤: {e}")
        return 'continue'


def main():
    video_files = sorted(glob.glob(VIDEO_FILE_PATTERN))
    if not video_files:
        print("-" * 50)
        print(f"❌ 錯誤: 在 '{INPUT_FOLDER}' 中找不到任何 .npz 原始影片檔案。")
        print("-" * 50)
        return

    current_file_index = 0
    total_files = len(video_files)

    print("-" * 50)
    print(f"找到 {total_files} 個原始影片檔案 (.npz)。")
    print("播放中: 按 'q' 停止當前播放並進入檔案切換模式，再按 'q' 退出程式。")
    print("切換模式: 按 'd' -> 下一個檔案, 'a' -> 上一個檔案")
    print("-" * 50)

    while True:
        filename = video_files[current_file_index]
        status = load_and_play_video(filename, current_file_index, total_files)

        if status == 'switch':
            print("等待輸入 ('a'/'d' 切換, 'q' 退出)...")
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key == ord('d'):
                    current_file_index = (current_file_index + 1) % total_files
                    break
                elif key == ord('a'):
                    current_file_index = (current_file_index - 1) % total_files
                    break
                elif key == ord('q'):
                    print("程式退出。")
                    cv2.destroyAllWindows()
                    return

        elif status == 'continue':
            current_file_index = (current_file_index + 1) % total_files
            if total_files == 1:
                print("程式退出。")
                cv2.destroyAllWindows()
                return

#--------------------------------------------------------------------------------------
# # if __name__ == "__main__":
#     main()
