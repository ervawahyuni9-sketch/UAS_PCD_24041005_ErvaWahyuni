"""
==========================================================
FEATURE.PY
Project UAS Pengolahan Citra Digital

Nama  : Erva Wahyuni
NIM   : 24041005
==========================================================
"""

import cv2
import numpy as np

from modules.segmentation import ImageSegmentation


class FeatureExtraction:

    @staticmethod
    def extract(image):
        """
        Ekstraksi fitur menggunakan hasil segmentasi K-Means
        """

        # ==========================================
        # Mengambil mask dari hasil segmentasi
        # ==========================================
        mask = ImageSegmentation.largest_contour(image)

        # Cari contour
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            return None

        # Contour terbesar
        contour = max(contours, key=cv2.contourArea)

        # ==========================================
        # AREA
        # ==========================================
        area = cv2.contourArea(contour)

        # ==========================================
        # PERIMETER
        # ==========================================
        perimeter = cv2.arcLength(contour, True)

        # ==========================================
        # CIRCULARITY
        # ==========================================
        if perimeter != 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)
        else:
            circularity = 0

        # ==========================================
        # ASPECT RATIO
        # ==========================================
        x, y, w, h = cv2.boundingRect(contour)

        if h != 0:
            aspect_ratio = w / h
        else:
            aspect_ratio = 0

        # ==========================================
        # MASK UNTUK MEAN RGB
        # ==========================================
        rgb_mask = np.zeros(mask.shape, dtype=np.uint8)

        cv2.drawContours(
            rgb_mask,
            [contour],
            -1,
            255,
            -1
        )

        # ==========================================
        # MEAN RGB
        # ==========================================
        mean_b = cv2.mean(image[:, :, 0], mask=rgb_mask)[0]
        mean_g = cv2.mean(image[:, :, 1], mask=rgb_mask)[0]
        mean_r = cv2.mean(image[:, :, 2], mask=rgb_mask)[0]

        # ==========================================
        # RETURN FEATURE
        # ==========================================
        return {

            "Area": round(area, 2),

            "Perimeter": round(perimeter, 2),

            "Circularity": round(circularity, 4),

            "Aspect Ratio": round(aspect_ratio, 4),

            "Mean R": round(mean_r, 2),

            "Mean G": round(mean_g, 2),

            "Mean B": round(mean_b, 2)

        }

    @staticmethod
    def print_feature(feature):

        if feature is None:

            print("Tidak ada objek terdeteksi")

            return

        print("=" * 40)
        print("FEATURE EXTRACTION")
        print("=" * 40)

        for key, value in feature.items():
            print(f"{key:15} : {value}")