"""
==========================================================
RECOGNITION.PY
Project UAS Pengolahan Citra Digital

Nama  : Erva Wahyuni
NIM   : 24041005
==========================================================
"""
import os
import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from modules.feature import FeatureExtraction


class PatternRecognition:

    def __init__(self):

        
        self.model = KNeighborsClassifier(n_neighbors=1)

        self.is_trained = False

    # ==================================================
    # TRAIN DARI DATASET
    # ==================================================

    def train_from_folder(self, dataset_path):

        feature_list = []
        label_list = []

        if not os.path.exists(dataset_path):
            print("Folder dataset tidak ditemukan")
            return

        for label in os.listdir(dataset_path):

            folder = os.path.join(dataset_path, label)

            if not os.path.isdir(folder):
                continue

            for file in os.listdir(folder):

                if not file.lower().endswith(
                    (".png", ".jpg", ".jpeg", ".bmp")
                ):
                    continue

                path = os.path.join(folder, file)

                image = cv2.imread(path)

                if image is None:
                    continue

                feature = FeatureExtraction.extract(image)

                if feature is None:
                    continue

                feature_vector = [

                    feature["Area"],
                    feature["Perimeter"],
                    feature["Circularity"],
                    feature["Aspect Ratio"],
                    feature["Mean R"],
                    feature["Mean G"],
                    feature["Mean B"]

                ]

                feature_list.append(feature_vector)

                label_list.append(label)

        if len(feature_list) == 0:

            print("Dataset kosong")

            return

        self.model.fit(feature_list, label_list)

        self.is_trained = True

        print("==========================")
        print("TRAINING SELESAI")
        print("Jumlah data :", len(feature_list))
        print("Kelas :", set(label_list))
        print("==========================")

    # ==================================================
    # PREDICT
    # ==================================================

    def predict(self, feature):

        if not self.is_trained:

            return "Model belum dilatih"

        x = [[

            feature["Area"],
            feature["Perimeter"],
            feature["Circularity"],
            feature["Aspect Ratio"],
            feature["Mean R"],
            feature["Mean G"],
            feature["Mean B"]

        ]]

        hasil = self.model.predict(x)

        return hasil[0]

    # ==================================================
    # CONFIDENCE
    # ==================================================

    def confidence(self, feature):

        if not self.is_trained:

            return 0

        if not hasattr(self.model, "predict_proba"):

            return 100

        x = [[

            feature["Area"],
            feature["Perimeter"],
            feature["Circularity"],
            feature["Aspect Ratio"],
            feature["Mean R"],
            feature["Mean G"],
            feature["Mean B"]

        ]]

        prob = self.model.predict_proba(x)

        return round(np.max(prob) * 100, 2)