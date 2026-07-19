"""
==========================================================
SEGMENTATION.PY
Project UAS Pengolahan Citra Digital

Nama  : Erva Wahyuni
NIM   : 24041005
==========================================================
"""

import cv2
import numpy as np


class ImageSegmentation:

    @staticmethod
    def kmeans_segmentation(image, k=2):
        """
        Segmentasi menggunakan K-Means pada ruang warna HSV
        """

        # Gaussian Blur
        blur = cv2.GaussianBlur(image, (5, 5), 0)

        # Konversi ke HSV
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

        # Ambil hanya channel H dan S
        data = hsv[:, :, :2]

        data = data.reshape((-1, 2))
        data = np.float32(data)

        # Parameter K-Means
        criteria = (
            cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            100,
            0.2
        )

        _, labels, centers = cv2.kmeans(
            data,
            k,
            None,
            criteria,
            10,
            cv2.KMEANS_PP_CENTERS
        )

        labels = labels.flatten()

        segmented = labels.reshape(image.shape[:2])

        # Pilih cluster terbesar sebagai background
        unique, counts = np.unique(segmented, return_counts=True)

        background = unique[np.argmax(counts)]

        mask = np.where(segmented == background, 0, 255).astype(np.uint8)

        # Morphology Opening
        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel,
            iterations=2
        )

        # Morphology Closing
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=2
        )

        return mask


    @staticmethod
    def largest_contour(image):
        """
        Mengambil objek terbesar
        """

        mask = ImageSegmentation.kmeans_segmentation(image)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        result = np.zeros(mask.shape, dtype=np.uint8)

        if len(contours) > 0:

            largest = max(contours, key=cv2.contourArea)

            cv2.drawContours(
                result,
                [largest],
                -1,
                255,
                -1
            )

        return result


    @staticmethod
    def contour_segmentation(image):
        """
        Menampilkan contour objek
        """

        mask = ImageSegmentation.largest_contour(image)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        result = image.copy()

        if len(contours) > 0:

            largest = max(contours, key=cv2.contourArea)

            cv2.drawContours(
                result,
                [largest],
                -1,
                (0, 255, 0),
                3
            )

        return result


    @staticmethod
    def segmented_object(image):
        """
        Menghasilkan objek hasil segmentasi
        """

        mask = ImageSegmentation.largest_contour(image)

        result = cv2.bitwise_and(
            image,
            image,
            mask=mask
        )

        return result


    @staticmethod
    def binary_mask(image):
        """
        Menampilkan mask biner hasil segmentasi
        """

        return ImageSegmentation.largest_contour(image)