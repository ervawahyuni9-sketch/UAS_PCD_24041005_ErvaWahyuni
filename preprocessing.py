"""
==========================================================
PREPROCESSING.PY
Project UAS Pengolahan Citra Digital

Nama  : Erva Wahyuni
NIM   : 24041005
==========================================================
"""

import cv2
import numpy as np


class ImagePreprocessing:

    # ==============================
    # Gaussian Blur
    # ==============================
    @staticmethod
    def gaussian_blur(image, kernel_size=5):
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    # ==============================
    # Sharpen
    # ==============================
    @staticmethod
    def sharpen(image):

        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        return cv2.filter2D(image, -1, kernel)

    # ==============================
    # Histogram Equalization
    # ==============================
    @staticmethod
    def histogram_equalization(image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        equalized = cv2.equalizeHist(gray)

        return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)

    # ==============================
    # Adaptive Threshold
    # ==============================
    @staticmethod
    def adaptive_threshold(image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        thresh = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

        return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    # ==============================
    # Denoising
    # ==============================
    @staticmethod
    def denoising(image):

        return cv2.fastNlMeansDenoisingColored(
            image,
            None,
            10,
            10,
            7,
            21
        )

    # ==============================
    # Edge Detection
    # ==============================
    @staticmethod
    def edge_detection(image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        edge = cv2.Canny(gray, 100, 200)

        return cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)

    # ==============================
    # Morphology
    # ==============================
    @staticmethod
    def morphology(image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        kernel = np.ones((5,5), np.uint8)

        morph = cv2.morphologyEx(
            gray,
            cv2.MORPH_OPEN,
            kernel
        )

        return cv2.cvtColor(morph, cv2.COLOR_GRAY2BGR)