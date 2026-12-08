"""Small window: pick a surface, make a good or a damaged sample (or open your own picture) and see where the model
suspects a defect. Left: the image. Right: the anomaly map (orange or brighter = alarm)."""

import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageTk

from .detect import heatmap_rgb, inspect_array, load_gray
from .synth import DEFECTS, TEXTURES, defective, normal

ZOOM = 5


class App:
    def __init__(self, root):
        self.root, self.rng = root, np.random.default_rng()
        root.title("Surface inspector")
        self.texture = tk.StringVar(value=TEXTURES[0])
        top = ttk.Frame(root, padding=8)
        top.pack()
        ttk.OptionMenu(top, self.texture, TEXTURES[0], *TEXTURES).pack(side="left")
        ttk.Button(top, text="Good sample", command=lambda: self.show(normal(self.texture.get(), self.rng))).pack(side="left", padx=4)
        ttk.Button(top, text="Damaged sample", command=self.damaged).pack(side="left", padx=4)
        ttk.Button(top, text="Open image…", command=self.open_file).pack(side="left", padx=4)
        self.canvas = tk.Label(root)
        self.canvas.pack(padx=8)
        self.verdict = ttk.Label(root, font=("Helvetica", 14))
        self.verdict.pack(pady=8)

    def damaged(self):
        kind = self.rng.choice(DEFECTS)
        self.show(defective(self.texture.get(), kind, self.rng)[0])

    def open_file(self):
        path = filedialog.askopenfilename()
        if path:
            self.show(load_gray(path))

    def show(self, image):
        result = inspect_array(image, self.texture.get())
        grey = np.stack([(image * 255).astype(np.uint8)] * 3, -1)
        both = np.concatenate([grey, heatmap_rgb(result["map"], result["threshold"])], axis=1)
        self.photo = ImageTk.PhotoImage(Image.fromarray(both).resize((both.shape[1] * ZOOM, both.shape[0] * ZOOM), Image.NEAREST))
        self.canvas.configure(image=self.photo)
        self.verdict.configure(text="DEFECT SUSPECTED" if result["defective"] else "Looks good",
                               foreground="#c62828" if result["defective"] else "#2e7d32")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()
