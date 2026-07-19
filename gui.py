from tkinter import filedialog
from PIL import Image, ImageTk
import cv2

from modules.preprocessing import ImagePreprocessing
from modules.segmentation import ImageSegmentation
from modules.feature import FeatureExtraction
from modules.recognition import PatternRecognition

import customtkinter as ctk

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

class PCDApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.original_image = None
        self.result_image = None
        self.knn = PatternRecognition()
        
        self.title("🌸 PCD APP - Erva Wahyuni")
        self.state("zoomed")
        self.configure(fg_color="#FFF5F7")

        self._header()
        self._body()
        self._status()
        self.train_model()
    def _header(self):
        header = ctk.CTkFrame(self, fg_color="#FF69B4", corner_radius=0, height=90)
        header.pack(fill="x")

        ctk.CTkLabel(
            header,
            text="🌸 PCD APP - COMPUTER VISION",
            font=("Segoe UI",26,"bold"),
            text_color="white"
        ).pack(pady=(12,0))

        ctk.CTkLabel(
            header,
            text="Pengolahan Citra Digital",
            font=("Segoe UI",15),
            text_color="white"
        ).pack()

        ctk.CTkLabel(
            header,
            text="Erva Wahyuni | NIM : 24041005 | Kelas : 4D",
            font=("Segoe UI",13,"bold"),
            text_color="white"
        ).pack(pady=(0,10))

    def _body(self):
        body = ctk.CTkFrame(self, fg_color="#FFF5F7")
        body.pack(fill="both", expand=True, padx=10, pady=10)

        sidebar = ctk.CTkScrollableFrame(
        body,
        width=280,
        fg_color="#FFD9E8",
        corner_radius=15
     )
        sidebar.pack(side="left", fill="both", padx=(0,10))

        ctk.CTkLabel(sidebar, text="MENU", font=("Segoe UI",22,"bold"),
                     text_color="#C2185B").pack(pady=15)

        sections = [
            ("📁 FILE", ["📂 Load Image","💾 Save Result"]),
            ("🖼 PREPROCESS", [
                "Gaussian Blur","Sharpen","Histogram Equalization",
                "Adaptive Threshold","Denoising","Edge Detection","Morphology"
            ]),
            ("✂ SEGMENTATION", ["K-Means Clustering"]),
            ("📊 FEATURE", ["Extract Feature"]),
            ("🤖 RECOGNITION", ["Recognize (KNN)"])
        ]

        for title, buttons in sections:
            ctk.CTkLabel(sidebar, text=title,
                         font=("Segoe UI",15,"bold"),
                         text_color="#C2185B").pack(anchor="w", padx=18, pady=(12,4))
            for b in buttons:
              ctk.CTkButton(
                  sidebar,
                  text=b,
                  width=220,
                  height=36,
                  fg_color="#FF99C8",
                  hover_color="#FF69B4",
                  corner_radius=10,
                  command=lambda name=b: self.menu_click(name)
             ).pack(pady=3)

        right = ctk.CTkFrame(body, fg_color="#FFF5F7")
        right.pack(side="left", fill="both", expand=True)

        top = ctk.CTkFrame(right, fg_color="#FFF5F7")
        top.pack(fill="both", expand=True)

        left_img = ctk.CTkFrame(top, fg_color="white", corner_radius=15)
        left_img.pack(side="left", fill="both", expand=True, padx=(0,5))

        right_img = ctk.CTkFrame(top, fg_color="white", corner_radius=15)
        right_img.pack(side="left", fill="both", expand=True, padx=(5,0))

        ctk.CTkLabel(left_img, text="Original Image",
                     font=("Segoe UI",18,"bold")).pack(pady=10)

        self.original_label = ctk.CTkLabel(left_img, text="Belum ada gambar", width=400, height=300)
        self.original_label.pack(expand=True)

        ctk.CTkLabel(right_img, text="Result Image",
                     font=("Segoe UI",18,"bold")).pack(pady=10)

        self.result_label = ctk.CTkLabel(right_img, text="Belum ada hasil", width=400, height=300)
        self.result_label.pack(expand=True)

        feature = ctk.CTkFrame(right, fg_color="white", corner_radius=15)
        feature.pack(fill="both",expand=True, pady=10)

        ctk.CTkLabel(feature,
                     text="Feature Extraction",
                     font=("Segoe UI",18,"bold")).pack(pady=10)

        fields = [
            "Area","Perimeter","Circularity","Aspect Ratio",
            "Mean R","Mean G","Mean B","Prediction"
        ]

        grid = ctk.CTkScrollableFrame(
        feature,
        fg_color="white",
        height=500
       )

        grid.pack(fill="both", expand=True, padx=10, pady=10)

        self.feature_labels = {}

        for f in fields:
            row = ctk.CTkFrame(grid, fg_color="white")
            row.pack(anchor="w", pady=2)
            ctk.CTkLabel(row, text=f"{f:15}", width=150,
                         anchor="w").pack(side="left")
            val = ctk.CTkLabel(row, text="-", width=200, anchor="w")
            val.pack(side="left")
            self.feature_labels[f] = val

    def _status(self):
        self.status = ctk.CTkLabel(
            self,
            text="Status : Ready",
            fg_color="#FF69B4",
            text_color="white",
            height=32
        )
        self.status.pack(fill="x")

    def set_status(self, text):
        self.status.configure(text=f"Status : {text}")
    def menu_click(self, menu):

     if menu == "📂 Load Image":
        self.load_image()

     elif menu == "💾 Save Result":
        self.save_result()

     elif menu == "Gaussian Blur":
        self.process(ImagePreprocessing.gaussian_blur)

     elif menu == "Sharpen":
        self.process(ImagePreprocessing.sharpen)

     elif menu == "Histogram Equalization":
        self.process(ImagePreprocessing.histogram_equalization)

     elif menu == "Adaptive Threshold":
        self.process(ImagePreprocessing.adaptive_threshold)

     elif menu == "Denoising":
        self.process(ImagePreprocessing.denoising)

     elif menu == "Edge Detection":
        self.process(ImagePreprocessing.edge_detection)

     elif menu == "Morphology":
        self.process(ImagePreprocessing.morphology)

     elif menu == "K-Means Clustering":
        self.process(ImageSegmentation.segmented_object)

     elif menu == "Extract Feature":
        self.extract_feature()

     elif menu == "Recognize (KNN)":

      self.recognize()

    def load_image(self):

     path = filedialog.askopenfilename(
        filetypes=[
            ("Image", "*.jpg *.png *.jpeg *.bmp")
        ]
     )

     if not path:
        return

     self.original_image = cv2.imread(path)

     self.show_image(self.original_image, self.original_label)

     self.result_label.configure(image=None, text="Belum ada hasil")

     self.result_image = None

     self.set_status("Image Loaded")

    def show_image(self, image, label):

     rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

     img = Image.fromarray(rgb)

     img.thumbnail((450,350))

     photo = ImageTk.PhotoImage(img)

     label.configure(image=photo, text="")

     label.image = photo

    def process(self, func):

     if self.original_image is None:

        self.set_status("Load gambar terlebih dahulu")

        return

     self.result_image = func(self.original_image)

     self.show_image(self.result_image, self.result_label)

     self.set_status("Processing selesai")

    def extract_feature(self):

     if self.result_image is None:

        self.set_status("Belum ada hasil")

        return

     feature = FeatureExtraction.extract(self.result_image)

     if feature is None:

        self.set_status("Objek tidak ditemukan")

        return

     for key, value in feature.items():

        self.feature_labels[key].configure(text=str(value))

     self.feature_labels["Prediction"].configure(text="-")

     self.set_status("Feature berhasil diekstrak")

    def save_result(self):

     if self.result_image is None:

        self.set_status("Tidak ada hasil")

        return

     path = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[
            ("PNG", "*.png"),
            ("JPEG", "*.jpg")
        ]
    )

     if path:

        cv2.imwrite(path, self.result_image)

        self.set_status("Gambar berhasil disimpan")

    def train_model(self):

     self.set_status("Training KNN...")

     self.knn.train_from_folder("dataset")

     self.set_status("Training selesai")

    def recognize(self):

     if self.result_image is None:

        self.set_status("Belum ada gambar hasil")

        return

     feature = FeatureExtraction.extract(self.result_image)

     if feature is None:

         self.set_status("Objek tidak ditemukan")

         return

     hasil = self.knn.predict(feature)

     self.feature_labels["Prediction"].configure(
        text=hasil.capitalize()
    )

     self.set_status("Recognition selesai")