import argparse
import re
from pathlib import Path

import cv2
import numpy as np

try:
    import cvxpy as cp
except Exception:
    cp = None
'''
可一次處理資料夾內所有mp4格式影片並輸出
執行指令(path要改):
python deshake_batch.py --input_dir "C:\Users\ASUS\Downloads\DIP_finnal\input" `
  --pattern "*.mp4" `
  --regex "^raw_video_\d+\.mp4$" `
  --output_dir "C:\Users\ASUS\Downloads\DIP_final\output" `
  --no_crop
'''
def make_feature_detector(max_features=2000):
    if hasattr(cv2, "SIFT_create"):
        return ("SIFT", cv2.SIFT_create(max_features))

    if hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "SIFT_create"):
        return ("SIFT", cv2.xfeatures2d.SIFT_create(max_features))

    return ("ORB", cv2.ORB_create(nfeatures=max_features))


DET_NAME, DETECTOR = make_feature_detector(2000)


def estimate_affine(prev_bgr, curr_bgr):
    prev = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    curr = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

    kp1, desc1 = DETECTOR.detectAndCompute(prev, None)
    kp2, desc2 = DETECTOR.detectAndCompute(curr, None)
    if desc1 is None or desc2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None

    # matcher
    if DET_NAME == "SIFT":
        bf = cv2.BFMatcher(cv2.NORM_L2)
    else:  # ORB
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    matches = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for pair in matches:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 10:
        return None

    pts_src = np.float32([kp1[m.queryIdx].pt for m in good])
    pts_dst = np.float32([kp2[m.trainIdx].pt for m in good])

    # RANSAC
    M, inliers = cv2.estimateAffinePartial2D(
        pts_src, pts_dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
        refineIters=10
    )
    if M is None:
        return None
    return M.astype(np.float32)


def point_matching(video_path: Path):

    transforms = [[], [], [], []]
    cap = cv2.VideoCapture(str(video_path))
    ok, prev = cap.read()
    if not ok or prev is None:
        cap.release()
        raise RuntimeError(f"Cannot read first frame: {video_path}")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        M = estimate_affine(prev, frame)
        if M is None:
            dx = dy = dth = 0.0
            ds = 1.0
        else:
            dx = float(M[0, 2])
            dy = float(M[1, 2])
            dth = float(np.arctan2(M[1, 0], M[0, 0]))
            ds = float(np.sqrt(M[1, 0] ** 2 + M[0, 0] ** 2))

        transforms[0].append(dx)
        transforms[1].append(dy)
        transforms[2].append(dth)
        transforms[3].append(ds)

        prev = frame

    cap.release()
    return np.array(transforms, dtype=np.float32)


def smooth_trajectory_cvxpy(trajectory, disp_thresh=10, solver_prefer=("ECOS", "OSQP", "SCS")):

    if cp is None:
        raise RuntimeError("cvxpy not installed")

    n = trajectory.shape[1]
    fx = cp.Variable(n)
    fy = cp.Variable(n)
    fth = cp.Variable(n)
    fs = cp.Variable(n)

    lbd1 = 10000
    lbd2 = 1000
    lbd3 = 100000

    constraints = [
        cp.abs(fx - trajectory[0]) <= disp_thresh,
        cp.abs(fy - trajectory[1]) <= disp_thresh,
        cp.abs(fth - trajectory[2]) <= 0.05,
        cp.abs(fs - trajectory[3]) <= 0.01,
    ]

    obj = 0
    obj += cp.sum_squares(trajectory[0] - fx)
    obj += cp.sum_squares(trajectory[1] - fy)
    obj += cp.sum_squares(trajectory[2] - fth)
    obj += cp.sum_squares(trajectory[3] - fs)

    # 一階差分 (n-1)
    obj += lbd1 * (
        cp.norm1(fx[1:] - fx[:-1]) +
        cp.norm1(fy[1:] - fy[:-1]) +
        cp.norm1(fth[1:] - fth[:-1]) +
        cp.norm1(fs[1:] - fs[:-1])
    )

    # 二階差分 (n-2)
    obj += lbd2 * (
        cp.norm1(fx[2:] - 2*fx[1:-1] + fx[:-2]) +
        cp.norm1(fy[2:] - 2*fy[1:-1] + fy[:-2]) +
        cp.norm1(fth[2:] - 2*fth[1:-1] + fth[:-2]) +
        cp.norm1(fs[2:] - 2*fs[1:-1] + fs[:-2])
    )

    # 三階差分 (n-3)
    obj += lbd3 * (
        cp.norm1(fx[3:] - 3*fx[2:-1] + 3*fx[1:-2] - fx[:-3]) +
        cp.norm1(fy[3:] - 3*fy[2:-1] + 3*fy[1:-2] - fy[:-3]) +
        cp.norm1(fth[3:] - 3*fth[2:-1] + 3*fth[1:-2] - fth[:-3]) +
        cp.norm1(fs[3:] - 3*fs[2:-1] + 3*fs[1:-2] - fs[:-3])
    )


    prob = cp.Problem(cp.Minimize(obj), constraints)

    installed = set(cp.installed_solvers())
    chosen = None
    for s in solver_prefer:
        if s in installed:
            chosen = s
            break
    if chosen is None:
        raise RuntimeError(f"No solver available. installed_solvers={sorted(installed)}")

    prob.solve(solver=getattr(cp, chosen))
    return np.array([fx.value, fy.value, fth.value, fs.value], dtype=np.float32)


def smooth_trajectory_moving_average(trajectory, radius=60):

    n = trajectory.shape[1]
    r = int(max(1, min(radius, n - 1)))
    window = 2 * r + 1
    kernel = np.ones(window, dtype=np.float32) / window

    out = trajectory.copy()
    for k in range(4):
        pad = np.pad(trajectory[k], (r, r), mode="edge")
        out[k] = np.convolve(pad, kernel, mode="same")[r:-r]
    return out

def _pctl_fast(a: np.ndarray, q: float) -> float:
    if a.size == 0:
        return 0.0
    k = int(np.clip(np.floor(q / 100.0 * (a.size - 1)), 0, a.size - 1))
    return float(np.partition(a, k)[k])

def auto_disp_thresh_from_transforms(transforms: np.ndarray, W: int, H: int,
                                     lo: int = 5, hi: int = 25) -> int:
    """
    依影片晃動程度自動調整disp_thresh（像素），輸出限制在 [lo, hi]。
    """
    dx = transforms[0]
    dy = transforms[1]
    dth = transforms[2]

    if dx.size == 0:
        return lo

    dx0 = dx - np.median(dx)
    dy0 = dy - np.median(dy)
    dth0 = dth - np.median(dth)

    trans95 = _pctl_fast(np.hypot(dx0, dy0), 95.0)  # 高頻平移抖動
    r = 0.5 * float(np.hypot(W, H))                 # 角落到中心的距離
    rot95 = _pctl_fast(np.abs(dth0), 95.0) * r      # 旋轉換算成角落的位移

    # 權重：translation 佔多一點；rotation 有抖動時也會拉高 disp
    disp = int(np.round(1.2 * trans95 + 0.6 * rot95))

    disp = int(np.clip(disp, lo, hi))

    disp = min(disp, max(0, W // 2 - 2), max(0, H // 2 - 2))
    return disp

def fix_border(img, scale=1.03):
    h, w = img.shape[:2]
    T = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale)
    return cv2.warpAffine(img, T, (w, h), borderMode=cv2.BORDER_REFLECT101)

def process_one_video(in_path: Path, out_path: Path, no_crop=True, disp_thresh=0, use_cvxpy=True):
    transforms = point_matching(in_path)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {in_path}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # disp_thresh範圍鎖在 5~25
    if disp_thresh <= 0:
        disp_thresh = auto_disp_thresh_from_transforms(transforms, W, H, lo=5, hi=25)
        print(f"  auto disp_thresh={disp_thresh}")
    else:
        disp_thresh = int(np.clip(disp_thresh, 5, 25))

    disp_thresh = min(disp_thresh, max(0, W // 2 - 2), max(0, H // 2 - 2))

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # trajectory & smooth
    trajectory = np.cumsum(transforms, axis=1)

    if use_cvxpy and cp is not None:
        smooth_traj = smooth_trajectory_cvxpy(trajectory, disp_thresh=disp_thresh)
    else:
        smooth_traj = smooth_trajectory_moving_average(trajectory, radius=60)

    diff = trajectory - smooth_traj
    smooth_transforms = transforms - diff

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 輸出大小：裁切模式才用 disp_thresh
    if no_crop:
        out_size = (W, H)
    else:
        out_size = (W - 2 * disp_thresh, H - 2 * disp_thresh)

    fourcc = cv2.VideoWriter_fourcc(*("XVID" if out_path.suffix.lower() == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, out_size)
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open writer: {out_path}")

    m = np.zeros((2, 3), dtype=np.float32)

    for i in range(min(n_frames - 1, smooth_transforms.shape[1])):
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        dx = float(smooth_transforms[0, i])
        dy = float(smooth_transforms[1, i])
        th = float(smooth_transforms[2, i])
        s = float(smooth_transforms[3, i])

        m[0, 0] = s * np.cos(th)
        m[0, 1] = -s * np.sin(th)
        m[1, 0] = s * np.sin(th)
        m[1, 1] = s * np.cos(th)
        m[0, 2] = dx
        m[1, 2] = dy

        stable = cv2.warpAffine(
            frame, m, (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT101
        )

        if no_crop:
            stable = fix_border(stable, scale=1.03)
            writer.write(stable)
        else:
            box = stable[disp_thresh:H - disp_thresh, disp_thresh:W - disp_thresh, :]
            writer.write(box)

    cap.release()
    writer.release()



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="影片資料夾")
    ap.add_argument("--pattern", default="*.mp4", help='glob，例如 "raw_video_*.mp4"')
    ap.add_argument("--regex", default=None, help=r'可選：regex 過濾，例如 "^raw_video_\d+\.mp4$"')
    ap.add_argument("--output_dir", required=True, help="輸出資料夾")
    ap.add_argument("--output_ext", default=".avi", choices=[".avi", ".mp4"], help="輸出副檔名")
    ap.add_argument("--no_crop", action="store_true", help="不裁切（建議開啟，避免畫面變小）")
    ap.add_argument("--disp_thresh", type=int, default=10, help="裁切邊界（只有裁切模式才用）")
    ap.add_argument("--no_cvxpy", action="store_true", help="不用 cvxpy，改用簡單平滑（避免 solver 問題）")
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    if not in_dir.exists():
        raise SystemExit(f"❌ input_dir 不存在：{in_dir}")

    rx = re.compile(args.regex) if args.regex else None
    files = sorted(in_dir.glob(args.pattern))
    if rx:
        files = [p for p in files if rx.search(p.name)]

    if not files:
        raise SystemExit("❌ 找不到符合條件的影片")

    print(f"Found {len(files)} videos. Feature={DET_NAME}. cvxpy={'ON' if (cp is not None and not args.no_cvxpy) else 'OFF'}")

    for idx, in_path in enumerate(files, 1):
        out_name = f"video_deshake_{in_path.stem}{args.output_ext}"
        out_path = out_dir / out_name
        print(f"[{idx}/{len(files)}] {in_path.name} -> {out_path.name}")

        try:
            process_one_video(
                in_path=in_path,
                out_path=out_path,
                no_crop=args.no_crop,
                disp_thresh=args.disp_thresh,
                use_cvxpy=(not args.no_cvxpy)
            )
        except Exception as e:
            print(f"  ⚠️ FAILED: {in_path.name} ({e})")

    print("✅ All done.")


if __name__ == "__main__":
    main()



