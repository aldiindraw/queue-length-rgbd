"""Align depth map ke resolusi dan frame referensi RGB."""
from typing import Tuple

import numpy as np
import cv2

from config import (
    RGB_WIDTH, RGB_HEIGHT, DEPTH_WIDTH, DEPTH_HEIGHT,
    RGB_FX, RGB_FY, RGB_CX, RGB_CY,
    DEPTH_FX, DEPTH_FY, DEPTH_CX, DEPTH_CY,
)


class DepthAligner:
    """Align depth ke RGB menggunakan intrinsik kamera."""

    def __init__(self):
        self.rgb_size = (RGB_WIDTH, RGB_HEIGHT)
        self.depth_size = (DEPTH_WIDTH, DEPTH_HEIGHT)

        # Matriks intrinsik
        self.K_rgb = np.array([
            [RGB_FX, 0, RGB_CX],
            [0, RGB_FY, RGB_CY],
            [0, 0, 1]
        ], dtype=np.float64)

        self.K_depth = np.array([
            [DEPTH_FX, 0, DEPTH_CX],
            [0, DEPTH_FY, DEPTH_CY],
            [0, 0, 1]
        ], dtype=np.float64)

        # Asumsi tidak ada rotasi antar kamera (hanya translasi kecil).
        # Untuk D435i, RGB dan depth hampir sejajar.
        self.R = np.eye(3, dtype=np.float64)
        self.T = np.array([0.0148, -0.00005, 0.0001], dtype=np.float64)  # meter

        # Precompute map untuk remap
        self._map_x, self._map_y = self._create_warp_maps()

    def _create_warp_maps(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Buat map untuk cv2.remap: setiap piksel RGB dipetakan ke piksel depth
        yang mengandung informasi kedalaman untuk piksel tersebut.
        """
        map_x = np.zeros((RGB_HEIGHT, RGB_WIDTH), dtype=np.float32)
        map_y = np.zeros((RGB_HEIGHT, RGB_WIDTH), dtype=np.float32)

        # Untuk setiap piksel di RGB, cari koordinat depth yang sesuai
        # Karena tidak ada data 3D dari depth, kita lakukan pendekatan invers:
        # piksel RGB -> 3D ray di frame RGB -> transform ke depth frame -> proyeksi ke depth image

        u_rgb = np.arange(RGB_WIDTH)
        v_rgb = np.arange(RGB_HEIGHT)
        u_grid, v_grid = np.meshgrid(u_rgb, v_rgb)

        # Normalisasi koordinat RGB
        x_rgb = (u_grid - RGB_CX) / RGB_FX
        y_rgb = (v_grid - RGB_CY) / RGB_FY

        # Transformasi ke frame depth (dengan asumsi z=1 untuk ray direction)
        # x_d = R * x_rgb + T
        # Karena R=I dan T kecil, kita aproksimasi:
        # x_d ≈ x_rgb + T_x / z, y_d ≈ y_rgb + T_y / z
        # Untuk sederhananya, kita abaikan translasi karena sangat kecil (1.5 cm).
        # Lebih penting adalah perbedaan resolusi dan intrinsik.

        # Proyeksi ke image plane depth
        # u_d = DEPTH_FX * x_d + DEPTH_CX
        # v_d = DEPTH_FY * y_d + DEPTH_CY

        # Karena tidak ada rotasi dan translasi kecil, kita hanya perlu
        # skala dan offset berdasarkan perbedaan FOV dan resolusi.

        # Pendekatan lebih sederhana: gunakan hubungan FOV
        # FOV_x_rgb = 2 * atan(W/(2*fx)), FOV_x_depth = 2 * atan(W/(2*fx))

        # Sebenarnya karena D435i RGB dan depth sudah aligned oleh hardware,
        # kita bisa menggunakan pendekatan resize yang lebih akurat dengan
        # mempertimbangkan perbedaan intrinsik.

        # Gunakan remap berdasarkan normalisasi koordinat
        x_norm = x_rgb
        y_norm = y_rgb

        # Asumsikan depth dan RGB melihat arah yang sama (R=I)
        # Transformasi ke depth frame dengan translasi
        # Untuk setiap ray, kita tidak tahu z, jadi tidak bisa pakai T secara akurat.
        # Tapi untuk alignment coarse, kita bisa pakai proyeksi langsung.

        u_depth = DEPTH_FX * x_norm + DEPTH_CX
        v_depth = DEPTH_FY * y_norm + DEPTH_CY

        map_x = u_depth.astype(np.float32)
        map_y = v_depth.astype(np.float32)

        return map_x, map_y

    def align(self, depth: np.ndarray) -> np.ndarray:
        """
        Align depth map ke resolusi RGB.

        Args:
            depth: depth map (DEPTH_HEIGHT, DEPTH_WIDTH) dalam satuan apa pun.

        Returns:
            depth_aligned: depth map (RGB_HEIGHT, RGB_WIDTH) dengan nilai depth
                           yang sesuai untuk setiap piksel RGB.
        """
        if depth.shape != (DEPTH_HEIGHT, DEPTH_WIDTH):
            raise ValueError(
                f"Depth shape {depth.shape} tidak sesuai, "
                f"seharusnya ({DEPTH_HEIGHT}, {DEPTH_WIDTH})"
            )

        depth_aligned = cv2.remap(
            depth.astype(np.float32),
            self._map_x,
            self._map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        return depth_aligned.astype(depth.dtype)

    def align_simple_resize(self, depth: np.ndarray) -> np.ndarray:
        """
        Alternatif sederhana: resize depth ke resolusi RGB.
        Cepat tapi kurang akurat karena tidak mempertimbangkan perbedaan intrinsik.
        """
        depth_resized = cv2.resize(
            depth,
            (RGB_WIDTH, RGB_HEIGHT),
            interpolation=cv2.INTER_NEAREST
        )
        return depth_resized


if __name__ == "__main__":
    # Test dengan depth dummy
    aligner = DepthAligner()
    dummy_depth = np.arange(DEPTH_WIDTH * DEPTH_HEIGHT, dtype=np.uint16).reshape(DEPTH_HEIGHT, DEPTH_WIDTH)
    aligned = aligner.align(dummy_depth)
    print(f"Input depth : {dummy_depth.shape}, dtype={dummy_depth.dtype}")
    print(f"Output align: {aligned.shape}, dtype={aligned.dtype}")
    print(f"Sample value: input[100,100]={dummy_depth[100,100]}, output[150,150]={aligned[150,150]}")
