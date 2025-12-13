import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
import os

# 嘗試引入 PIL (Pillow) 以處理圖片，如果沒有安裝則提示
try:
    from PIL import Image, ImageTk
except ImportError:
    print("請安裝 Pillow 套件以支援圖片背景: pip install pillow")
    sys.exit(1)

# ==========================================
# 設定區
# ==========================================
SCRIPT_REALTIME_N = "realtime_fi_n.py"    
SCRIPT_REALTIME = "realtime_fi.py"
SCRIPT_Record = "record_post.py"
SCRIPT_SHOT = "main.py"
IMG_BACKGROUND = "launcher.png"  # 介面圖片檔名

class ImageLauncher:
    def __init__(self, root):
        self.root = root
        self.root.title("System Launcher")
        
        # 1. 載入背景圖片
        if not os.path.exists(IMG_BACKGROUND):
            messagebox.showerror("錯誤", f"找不到背景圖片: {IMG_BACKGROUND}")
            sys.exit(1)
            
        self.original_image = Image.open(IMG_BACKGROUND)
        self.bg_image = ImageTk.PhotoImage(self.original_image)
        
        # 設定視窗大小與圖片相同
        w, h = self.original_image.size
        self.root.geometry(f"{w}x{h}")
        self.root.resizable(False, False) # 固定大小以免跑版

        # 2. 建立 Canvas 並放置圖片
        self.canvas = tk.Canvas(root, width=w, height=h, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_image(0, 0, image=self.bg_image, anchor="nw")


        # --- Button 1: Real-Time Display W/O Enhancement (Green Top) ---
        self.add_overlay_button(x=995, y=45, w=250, h=80, 
                                text="Real-Time Display \nW/O Enhancement", 
                                cmd=lambda: self.run_script(SCRIPT_REALTIME_N))

        # --- Button 2: Real-Time Display With Enhancement (Green Bottom) ---
        self.add_overlay_button(x=995, y=155, w=250, h=80, 
                                text="Real-Time Display \nWith Enhancement", 
                                cmd=lambda: self.run_script(SCRIPT_REALTIME))

        # --- Button 3: Video Output (Pink Top) ---
        # 對應: "record_post.py" (但可能是錄影模式)
        self.add_overlay_button2(x=995, y=320, w=250, h=80, 
                                text="Recording", 
                                cmd=lambda: self.run_script(SCRIPT_Record))

        # --- Button 4: Image Output (Pink Bottom) ---
        # 拍照模式
        self.add_overlay_button2(x=995, y=440, w=250, h=80, 
                                text="啟動 (靜態拍照)", 
                                cmd=lambda: self.run_script(SCRIPT_SHOT))

    def add_overlay_button(self, x, y, w, h, text, cmd):
        """
        在 Canvas 上指定位置放置一個按鈕
        """

        btn = tk.Button(self.root, text=text, command=cmd, 
                        font=("Microsoft JhengHei", 12, "bold"),
                        bg="#00C957", fg="white") # alpha 僅在某些系統支援，通常用顏色區分
        
        
        btn.place(x=x, y=y, width=w, height=h)
    def add_overlay_button2(self, x, y, w, h, text, cmd):
        """
        在 Canvas 上指定位置放置一個按鈕
        """

        btn = tk.Button(self.root, text=text, command=cmd, 
                        font=("Microsoft JhengHei", 12, "bold"),
                        bg="#FF6EB4", fg="white") # alpha 僅在某些系統支援，通常用顏色區分
        
        
        btn.place(x=x, y=y, width=w, height=h)

    def run_script(self, script_name, args=[]):
        """
        執行外部 Python 程式
        """
        if not os.path.exists(script_name):
            messagebox.showerror("錯誤", f"找不到檔案: {script_name}")
            return

        print(f"[Launcher] Running {script_name} with args: {args}")
        self.root.withdraw() # 隱藏 Launcher

        try:
            # 組合指令: python main_realtime.py --mode xxx
            cmd = [sys.executable, script_name] + args
            subprocess.run(cmd, check=True)
        except Exception as e:
            messagebox.showerror("錯誤", f"程式執行失敗:\n{e}")
        finally:
            self.root.deiconify() # 子程式結束後，顯示 Launcher

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageLauncher(root)
    root.mainloop()
