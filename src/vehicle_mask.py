"""Fase 2 — Deteksi kendaraan sebagai objek yang "naik di atas bidang jalan".

Menggantikan pendekatan background subtraction yang rapuh. Kendaraan dideteksi
secara GEOMETRIS: piksel yang permukaannya berada cukup tinggi di atas bidang
jalan (hasil Fase 1). Pendekatan ini:
  - tidak butuh melihat "jalan kosong" (kebal scene ramai),
  - kebal kendaraan diam (geometri tak peduli objek bergerak/diam),
  - tidak menandai aspal kosong (tinggi ~ 0 di bidang jalan).

Semua perhitungan di frame RGB (depth sudah di-align ke RGB).
"""
from typing import Optional

import numpy as np
import cv2

from src.ground_plane import (
    GroundPlane, fit_from_depth, fit_road_plane_via_trotoar, ray_plane_intersection,
)
from config import (
    ROI_RGB, RGB_FX, RGB_FY, RGB_CX, RGB_CY,
    DEPTH_MIN_M, DEPTH_MAX_M, VEHICLE_HEIGHT_MIN_M, VEHICLE_EDGE_GRAD_M, VEHICLE_BLEED_DIFF_M,
    GROUND_PLANE_THRESHOLD_M, GROUND_FIT_Z_MIN_M, GROUND_FIT_Z_MAX_M,
    STOP_LINE_PIXEL, LANE_HALF_WIDTH_M,
    GROUND_PLANE_SOURCE, TROTOAR_FIT_REGION_RGB, KERB_HEIGHT_M,
    CAMERA_HEIGHT_ABOVE_ROAD_M,
)

# Region fit bidang di frame RGB. Harus mencakup rentang jalan DEKAT sampai JAUH
# supaya pitch bidang benar di seluruh ROI (fit hanya-dekat menyimpang di jauh
# sehingga aspal jauh salah terdeteksi sebagai "di atas bidang"). (x0, y0, x1, y1).
GROUND_FIT_REGION_RGB = (300, 230, 870, 645)


class VehicleMaskDetector:
    """Mask kendaraan berbasis tinggi di atas bidang jalan (frame RGB)."""

    def __init__(
        self,
        plane: GroundPlane,
        height_min: float = VEHICLE_HEIGHT_MIN_M,
        height_max: float = 4.0,
        roi=ROI_RGB,
    ):
        self.plane = plane
        self.height_min = height_min      # ambang bawah: 0.3 m (motor/mobil)
        self.height_max = height_max      # ambang atas: buang noise/tiang/tembok tinggi
        self.roi = roi
        self._grid_shape = None
        self._coef = None                 # koefisien tinggi per-piksel (precompute)

        # Arah sumbu jalan (proyeksi sumbu optik ke bidang) + titik acuan garis
        # henti -- dipakai untuk filter LAJUR berbasis geometri 3D (bukan kotak
        # ROI piksel). ROI kotak salah memotong sisi kiri saat jalan menyempit
        # ke arah kejauhan (efek perspektif); filter lajur ini benar mengikuti
        # perspektif karena dihitung di bidang jalan, sama seperti di queue_extent.
        n = plane.normal
        z_axis = np.array([0.0, 0.0, 1.0])
        u = z_axis - (z_axis @ n) * n
        self.road_dir = u / np.linalg.norm(u)
        self.stop_ground = ray_plane_intersection(
            STOP_LINE_PIXEL, RGB_FX, RGB_FY, RGB_CX, RGB_CY, n, plane.d
        )

    @classmethod
    def calibrate(cls, depth_aligned_m: np.ndarray, source=None, **kwargs) -> "VehicleMaskDetector":
        """Fit bidang jalan dari satu depth frame (RGB-aligned, meter) lalu buat detector.

        `source` ("aspal"/"trotoar") menimpa GROUND_PLANE_SOURCE bila diisi --
        dipakai skrip pembanding untuk menguji kedua sumber pada frame yang sama.
        """
        if (source or GROUND_PLANE_SOURCE) == "trotoar":
            plane = fit_road_plane_via_trotoar(
                depth_aligned_m, RGB_FX, RGB_FY, RGB_CX, RGB_CY,
                TROTOAR_FIT_REGION_RGB, KERB_HEIGHT_M,
                GROUND_FIT_Z_MIN_M, GROUND_FIT_Z_MAX_M,
                GROUND_PLANE_THRESHOLD_M,
                camera_height_above_road_m=CAMERA_HEIGHT_ABOVE_ROAD_M,
            )
        else:
            plane = fit_from_depth(
                depth_aligned_m, RGB_FX, RGB_FY, RGB_CX, RGB_CY,
                GROUND_FIT_REGION_RGB, GROUND_FIT_Z_MIN_M, GROUND_FIT_Z_MAX_M,
                GROUND_PLANE_THRESHOLD_M,
            )
        return cls(plane, **kwargs)

    def _ensure_coef(self, shape):
        """Precompute koefisien agar tinggi = Z*coef + d (vectorized, cepat)."""
        if self._grid_shape == shape:
            return
        h, w = shape
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        xn = (uu - RGB_CX) / RGB_FX
        yn = (vv - RGB_CY) / RGB_FY
        n = self.plane.normal
        # height = n·[X,Y,Z] + d, dgn X=xn*Z, Y=yn*Z  →  Z*(n0*xn+n1*yn+n2) + d
        self._coef = (n[0] * xn + n[1] * yn + n[2]).astype(np.float32)
        self._grid_shape = shape

    def height_map(self, depth_aligned_m: np.ndarray) -> np.ndarray:
        """Peta tinggi tiap piksel di atas bidang jalan (meter)."""
        self._ensure_coef(depth_aligned_m.shape)
        return depth_aligned_m * self._coef + self.plane.d

    def detect(self, depth_aligned_m: np.ndarray) -> np.ndarray:
        """Hasilkan mask kendaraan (uint8 0/255) di frame RGB."""
        H = self.height_map(depth_aligned_m)
        valid = (depth_aligned_m > DEPTH_MIN_M) & (depth_aligned_m < DEPTH_MAX_M)
        mask = (valid & (H > self.height_min) & (H < self.height_max)).astype(np.uint8) * 255

        # --- Buang piksel di tepi diskontinuitas depth (anti "bleeding" siluet) ---
        # Di tepi siluet kendaraan, depth loncat ke latar jauh; piksel campuran ini
        # membuat panjang antrean melonjak palsu. Kita buang dua sumbernya:
        #  (1) piksel bersebelahan dgn depth invalid (lubang), dan
        #  (2) piksel dgn gradien depth besar (loncatan jarak).
        invalid = (~valid).astype(np.uint8)
        near_invalid = cv2.dilate(invalid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        depth_for_grad = np.where(valid, depth_aligned_m, 0).astype(np.float32)
        gx = cv2.Sobel(depth_for_grad, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(depth_for_grad, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        edge = (grad > VEHICLE_EDGE_GRAD_M) | (near_invalid > 0)
        mask[edge] = 0

        #  (3) piksel "bocor": depth-nya jauh lebih besar dari tetangga terdekat.
        #      Artinya ada permukaan lebih dekat di sekitar -> piksel ini LATAR di
        #      balik tepi kendaraan, bukan badan kendaraan. Ini yang bikin END lompat.
        depth_for_min = np.where(valid, depth_aligned_m, 1e6).astype(np.float32)
        local_min = cv2.erode(depth_for_min, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        bleed = valid & ((depth_aligned_m - local_min) > VEHICLE_BLEED_DIFF_M)
        mask[bleed] = 0

        # Batasi vertikal (buang langit/tembok atas & dashboard bawah) -- lebar
        # TIDAK lagi dipotong kotak (itu memotong sisi kiri saat jalan menyempit
        # ke kejauhan). Batas lebar memakai filter LAJUR 3D di bawah.
        _, y0, _, y1 = self.roi
        roi_mask = np.zeros_like(mask)
        roi_mask[y0:y1, :] = 255
        mask = cv2.bitwise_and(mask, roi_mask)

        # Filter LAJUR (geometri 3D, ikut perspektif): buang piksel yang lateral-
        # nya jauh dari sumbu jalan (trotoar kiri/kanan, lajur lain), berapa pun
        # posisi x-nya di gambar. Ini menggantikan batas x0/x1 ROI yang kaku.
        h, w = depth_aligned_m.shape
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        xn = (uu - RGB_CX) / RGB_FX
        yn = (vv - RGB_CY) / RGB_FY
        Z = depth_aligned_m
        X = xn * Z
        Y = yn * Z
        n = self.plane.normal
        Gx = X - H * n[0]
        Gy = Y - H * n[1]
        Gz = Z - H * n[2]
        relx = Gx - self.stop_ground[0]
        rely = Gy - self.stop_ground[1]
        relz = Gz - self.stop_ground[2]
        s = relx * self.road_dir[0] + rely * self.road_dir[1] + relz * self.road_dir[2]
        latx = relx - s * self.road_dir[0]
        laty = rely - s * self.road_dir[1]
        latz = relz - s * self.road_dir[2]
        lateral = np.sqrt(latx ** 2 + laty ** 2 + latz ** 2)
        lane_ok = (lateral < LANE_HALF_WIDTH_M) & (s >= -1.0)
        mask[~lane_ok] = 0

        # Morfologi RINGAN (bukan agresif seperti versi lama).
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        return mask
