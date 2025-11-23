import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import json, os

# ====== LOAD MODEL ======
model = tf.keras.models.load_model("model_fruit360.h5")

# ====== LOAD CLASS NAMES ======
with open("class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)

# ====== WINDOW ======
window = tk.Tk()
window.title("Fruit Image Classification AI")

# Dapatkan ukuran layar
screen_width = window.winfo_screenwidth()
screen_height = window.winfo_screenheight()

# Hitung ukuran window responsif (80% dari layar, min 800x700)
window_width = max(800, int(screen_width * 0.8))
window_height = max(700, int(screen_height * 0.85))

# Set geometry dan posisi di tengah
x_position = (screen_width - window_width) // 2
y_position = (screen_height - window_height) // 2
window.geometry(f"{window_width}x{window_height}+{x_position}+{y_position}")

window.configure(bg="#F0F4F8")
window.minsize(600, 550)  # Ukuran minimum

# ====== TITLE dengan Gradien Effect ======
title_frame = tk.Frame(window, bg="#6366F1")
title_frame.pack(fill="x")

title = tk.Label(
    title_frame,
    text=" Sistem Identifikasi Jenis Buah Berbasis Citra Digital",
    font=("Segoe UI", 26, "bold"),
    fg="white",
    bg="#6366F1"
)
title.pack(pady=12)

subtitle = tk.Label(
    title_frame,
    text="Berbasis Citra Digital & Deep Learning",
    font=("Segoe UI", 12),
    fg="#E0E7FF",
    bg="#6366F1"
)
subtitle.pack(pady=(0, 12))

# ====== CONTAINER UTAMA dengan Shadow Effect ======
main_container = tk.Frame(window, bg="#F0F4F8")
main_container.pack(pady=20, expand=True)

# Fungsi untuk resize gambar responsif
def get_responsive_image_size():
    container_width = window.winfo_width()
    container_height = window.winfo_height()
    
    # Hitung ukuran gambar berdasarkan ukuran window
    max_img_width = min(500, int(container_width * 0.6))
    max_img_height = min(500, int(container_height * 0.5))
    
    # Pastikan minimal 250x250
    img_size = max(250, min(max_img_width, max_img_height))
    
    return img_size

# Shadow Frame (ilusi bayangan) - akan diresize
shadow_frame = tk.Frame(
    main_container,
    bg="#CBD5E1"
)
shadow_frame.pack()

# ====== FRAME GAMBAR (RESPONSIF) ======
frame_img = tk.Frame(
    shadow_frame,
    bg="white",
    bd=0,
    relief="flat"
)
frame_img.place(x=5, y=5)
frame_img.pack_propagate(False)

# Border dekoratif dengan rounded effect
border_deco = tk.Frame(
    frame_img,
    bg="#E0E7FF",
    bd=3,
    relief="flat"
)
border_deco.place(relwidth=1, relheight=1)

label_img = tk.Label(border_deco, bg="white", text="📷\n\nBelum ada gambar\n\nSilakan upload", 
                     font=("Segoe UI", 14), fg="#94A3B8")
label_img.pack(expand=True, fill="both", padx=3, pady=3)

# ====== LABEL HASIL dengan Card Design ======
result_card = tk.Frame(window, bg="white", bd=0)
result_card.pack(pady=15)

result_inner = tk.Frame(result_card, bg="white", padx=30, pady=20)
result_inner.pack()

icon_label = tk.Label(
    result_inner,
    text="🔍",
    font=("Segoe UI", 32),
    bg="white"
)
icon_label.grid(row=0, column=0, rowspan=2, padx=(0, 20))

label_result_name = tk.Label(
    result_inner,
    text="Jenis Buah: -",
    font=("Segoe UI", 16, "bold"),
    bg="white",
    fg="#1E293B",
    anchor="w"
)
label_result_name.grid(row=0, column=1, sticky="w", pady=(0, 5))

label_result_conf = tk.Label(
    result_inner,
    text="Confidence: -",
    font=("Segoe UI", 14),
    bg="white",
    fg="#64748B",
    anchor="w"
)
label_result_conf.grid(row=1, column=1, sticky="w")

# ====== PREDICT FUNCTION ======
def predict(path):
    img = Image.open(path).resize((100, 100))
    x = np.expand_dims(np.array(img) / 255.0, 0)

    pred = model.predict(x)[0]
    idx = np.argmax(pred)
    conf = float(pred[idx])
    fruit_name = CLASS_NAMES[idx]

    label_result_name.config(text=f"Jenis Buah: {fruit_name}")
    label_result_conf.config(text=f"Confidence: {conf:.2%}")
    
    # Update icon berdasarkan confidence
    if conf > 0.9:
        icon_label.config(text="✅")
    elif conf > 0.7:
        icon_label.config(text="⚡")
    else:
        icon_label.config(text="⚠️")

# ====== OPEN IMAGE ======
def open_img():
    path = filedialog.askopenfilename()
    if not path:
        return

    img = Image.open(path)
    
    # Get ukuran frame saat ini
    frame_width = frame_img.winfo_width()
    frame_height = frame_img.winfo_height()
    
    # Thumbnail sesuai ukuran frame dengan padding
    max_size = (frame_width - 10, frame_height - 10)
    img.thumbnail(max_size)

    img_tk = ImageTk.PhotoImage(img)
    label_img.configure(image=img_tk, text="")
    label_img.image = img_tk

    predict(path)

# ====== FUNGSI RESIZE RESPONSIF ======
def on_resize(event=None):
    # Update ukuran gambar frame
    img_size = get_responsive_image_size()
    
    shadow_frame.config(width=img_size + 10, height=img_size + 10)
    frame_img.config(width=img_size, height=img_size)
    
    # Update font size berdasarkan ukuran window
    window_width = window.winfo_width()
    
    if window_width < 700:
        title.config(font=("Segoe UI", 20, "bold"))
        subtitle.config(font=("Segoe UI", 10))
        label_result_name.config(font=("Segoe UI", 14, "bold"))
        label_result_conf.config(font=("Segoe UI", 12))
        btn.config(font=("Segoe UI", 13, "bold"), padx=25, pady=10)
    elif window_width < 900:
        title.config(font=("Segoe UI", 24, "bold"))
        subtitle.config(font=("Segoe UI", 11))
        label_result_name.config(font=("Segoe UI", 15, "bold"))
        label_result_conf.config(font=("Segoe UI", 13))
        btn.config(font=("Segoe UI", 14, "bold"), padx=30, pady=11)
    else:
        title.config(font=("Segoe UI", 26, "bold"))
        subtitle.config(font=("Segoe UI", 12))
        label_result_name.config(font=("Segoe UI", 16, "bold"))
        label_result_conf.config(font=("Segoe UI", 14))
        btn.config(font=("Segoe UI", 15, "bold"), padx=35, pady=12)

# Bind resize event
window.bind("<Configure>", on_resize)

# Set ukuran awal
window.after(100, on_resize)

# ====== BUTTON EFFECTS ======
def on_enter(e):
    btn.config(bg="#818CF8", fg="white", relief="raised")

def on_leave(e):
    btn.config(bg="#6366F1", fg="white", relief="flat")

def on_click(e):
    btn.config(relief="sunken")
    window.after(100, lambda: btn.config(relief="raised"))

# ====== BUTTON — Modern & Stylish ======
btn = tk.Button(
    window,
    text="📁  Upload Gambar",
    font=("Segoe UI", 15, "bold"),
    command=open_img,
    bg="#6366F1",
    fg="white",
    activebackground="#818CF8",
    activeforeground="white",
    bd=0,
    relief="flat",
    padx=35,
    pady=12,
    cursor="hand2"
)
btn.pack(pady=20)

# Bind hover effects
btn.bind("<Enter>", on_enter)
btn.bind("<Leave>", on_leave)
btn.bind("<Button-1>", on_click)

# ====== FOOTER ======
footer = tk.Label(
    window,
    text="Powered by TensorFlow & Deep Learning 🚀",
    font=("Segoe UI", 10),
    fg="#94A3B8",
    bg="#F0F4F8"
)
footer.pack(side="bottom", pady=10)

window.mainloop()