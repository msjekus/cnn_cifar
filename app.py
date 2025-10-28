import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = "model.h5"
class_names = [
    'літак', 'автомобіль', 'птах', 'кіт', 'олень',
    'собака', 'жаба', 'кінь', 'корабель', 'вантажівка'
]

# Спроба імпорту tkinterdnd2 для drag&drop (необов'язково)
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    DND_AVAILABLE = True
except Exception:
    DND_AVAILABLE = False

def preprocess_image(path):
    # Открываем, масштабируем до 32x32, нормалізуємо
    img = Image.open(path).convert('RGB')
    img = img.resize((32, 32))
    arr = np.array(img).astype('float32') / 255.0
    return arr

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Recognizer")
        self.root.geometry("480x420")
        self.model = None
        self.image_panel = tk.Label(root, text="Drop or load an image", bg="lightgray", width=40, height=12)
        self.image_panel.pack(pady=10)

        btn_frame = tk.Frame(root)
        btn_frame.pack()
        load_btn = tk.Button(btn_frame, text="Load image", command=self.load_image)
        load_btn.grid(row=0, column=0, padx=5)
        predict_btn = tk.Button(btn_frame, text="Predict", command=self.predict)
        predict_btn.grid(row=0, column=1, padx=5)
        load_model_btn = tk.Button(btn_frame, text="Load model", command=self.load_model)
        load_model_btn.grid(row=0, column=2, padx=5)
        self.result_label = tk.Label(root, text="", font=("Arial", 16))
        self.result_label.pack(pady=8)

        self.img_path = None
        # Drag & Drop support if tkinterdnd2 available
        if DND_AVAILABLE:
            try:
                self.root.drop_target_register(DND_FILES)
                self.root.dnd_bind('<<Drop>>', self.handle_drop)
            except Exception:
                pass

    def handle_drop(self, event):
        # event.data може містити кілька шляхів
        path = event.data
        if path:
            # на Windows шлях може бути у фігурних дужках
            path = path.strip('{}')
            self.set_image(path)

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")])
        if path:
            self.set_image(path)

    def set_image(self, path):
        self.img_path = path
        img = Image.open(path).convert('RGB')
        img_thumb = img.resize((280, 280))
        self.photo = ImageTk.PhotoImage(img_thumb)
        self.image_panel.config(image=self.photo, text="")
        self.result_label.config(text="")

    def load_model(self):
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror("Error", f"Model file {MODEL_PATH} not found. Train model first.")
            return
        self.model = load_model(MODEL_PATH)
        messagebox.showinfo("Model", "Model loaded successfully.")

    def predict(self):
        if self.img_path is None:
            messagebox.showwarning("No image", "Load an image first.")
            return
        if self.model is None:
            # автозавантаження моделі якщо є
            if os.path.exists(MODEL_PATH):
                self.model = load_model(MODEL_PATH)
            else:
                messagebox.showerror("Model", "Model is not loaded and model file not found.")
                return
        arr = preprocess_image(self.img_path)
        pred = self.model.predict(arr.reshape(1,32,32,3))
        idx = np.argmax(pred)
        name = class_names[int(idx)]
        prob = float(np.max(pred))
        self.result_label.config(text=f"{name} ({prob:.2f})")

if __name__ == "__main__":
    if DND_AVAILABLE:
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
    app = App(root)
    root.mainloop()