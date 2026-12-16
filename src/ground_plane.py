"""Fase 1 — Kalibrasi bidang jalan (RANSAC ground plane) dari depth map.

Modul ini memperkirakan persamaan bidang jalan ax+by+cz+d=0 di dalam sistem
koordinat kamera depth, lengkap dengan tinggi kamera di atas jalan dan sudut
kemiringan (pitch). Bidang ini menjadi fondasi untuk:
  - deteksi kendaraan sebagai objek yang "naik di atas bidang jalan" (Fase 2),
  - transformasi road-aligned / BEV dan pengukuran panjang antrean (Fase 3-4).

Metode sesuai proposal subbab 3.4.2 (RANSAC ground plane fitting).
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import open3d as o3d


@dataclass
class GroundPlane:
    """Hasil fitting bidang jalan di frame kamera depth."""
    normal: np.ndarray          # vektor normal satuan (a, b, c)
    d: float                    # koefisien d pada ax+by+cz+d=0
    camera_height_m: float      # jarak kamera (origin) ke bidang jalan
    pitch_deg: float            # sudut turun sumbu optik kamera terhadap bidang
    inlier_ratio: float         # proporsi titik inlier (kualitas fit)
    rms_residual_m: float       # RMS jarak inlier ke bidang (meter)

    def height_above(self, points: np.ndarray) -> np.ndarray:
        """Jarak bertanda titik 3D (N,3) di atas bidang jalan (meter).

        Positif = di sisi kamera (mengarah ke atas dari jalan), sehingga
        permukaan kendaraan bernilai positif dan permukaan jalan ~ 0.
        """
        return points @ self.normal + self.d


def ray_plane_intersection(
    px, fx: float, fy: float, cx: float, cy: float, normal: np.ndarray, d: float,
) -> np.ndarray:
    """Perpotongan sinar piksel dengan bidang jalan (murni geometri, tanpa depth)."""
    u, v = px
    r = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    t = -d / (normal @ r)
    return t * r


def backproject(
    depth_m: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    region: Optional[Tuple[int, int, int, int]] = None,
    z_min: float = 0.5, z_max: float = 30.0,
) -> np.ndarray:
    """Ubah depth map (meter) menjadi titik 3D (N,3) di frame kamera.

    Args:
        depth_m: depth map (H, W) dalam meter (0 = invalid).
        fx, fy, cx, cy: intrinsik kamera untuk depth map ini.
        region: (x0, y0, x1, y1) batas piksel yang dipakai (opsional).
        z_min, z_max: rentang depth valid (meter).

    Returns:
        points (N, 3) dalam meter.
    """
    h, w = depth_m.shape
    x0, y0, x1, y1 = region if region is not None else (0, 0, w, h)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)

    sub = depth_m[y0:y1, x0:x1]
    us = np.arange(x0, x1)
    vs = np.arange(y0, y1)
    uu, vv = np.meshgrid(us, vs)

    valid = (sub > z_min) & (sub < z_max)
    z = sub[valid]
    u = uu[valid]
    v = vv[valid]

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def fit_plane_ransac(
    points: np.ndarray,
    threshold: float = 0.08,
    iterations: int = 1000,
) -> GroundPlane:
    """Fit bidang dominan (jalan) dengan RANSAC (Open3D) lalu turunkan metrik.

    Menggunakan `open3d.geometry.PointCloud.segment_plane` yang teruji dan
    sesuai dengan pustaka yang dirancang di proposal.

    Args:
        points: titik 3D (N, 3) dalam meter.
        threshold: jarak inlier ke bidang (meter).
        iterations: jumlah iterasi RANSAC.
    """
    if len(points) < 3:
        raise ValueError("Butuh minimal 3 titik untuk fitting bidang.")

    # Kunci seed RANSAC agar hasil reproducible (penting untuk validasi tesis).
    try:
        o3d.utility.random.seed(0)
    except Exception:
        pass

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points)
    # probability=1.0 MEMATIKAN penghentian dini RANSAC. Dengan nilai default
    # (0.99999999) Open3D berhenti lebih awal begitu target probabilitas
    # tercapai; jumlah iterasi yang benar-benar dijalankan lalu bergantung pada
    # penjadwalan thread, sehingga hasil BERBEDA antar-proses walau seed dikunci
    # (terukur: tinggi kamera 2,72 m vs 2,67 m pada frame yang sama).
    model, inlier_idx = pc.segment_plane(
        distance_threshold=threshold, ransac_n=3, num_iterations=iterations,
        probability=1.0,
    )
    a, b, c, d = model
    normal = np.array([a, b, c], dtype=np.float64)
    norm = np.linalg.norm(normal)
    normal /= norm
    d = float(d / norm)

    # Penghalusan least-squares pada inlier: RANSAC hanya memilih bidang dari 3
    # titik acak, sehingga hasilnya masih dipengaruhi pilihan sampel. Fit ulang
    # memakai SELURUH inlier (via PCA/SVD) membuat bidang lebih stabil dan
    # mengurangi sensitivitas terhadap keacakan.
    inlier_pts = points[inlier_idx]
    if len(inlier_pts) >= 3:
        centroid = inlier_pts.mean(axis=0)
        # Vektor singular terkecil = arah normal bidang paling pas (least-squares).
        _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
        refined = vt[-1]
        refined /= np.linalg.norm(refined)
        if refined @ normal < 0:            # jaga orientasi tetap sama
            refined = -refined
        normal = refined
        d = float(-(normal @ centroid))

    # Orientasikan normal agar kamera (origin) berada di sisi positif,
    # sehingga height_above() bernilai positif untuk objek di atas jalan.
    if d < 0:
        normal = -normal
        d = -d

    inlier_pts = points[inlier_idx]
    residual = np.abs(inlier_pts @ normal + d)
    rms = float(np.sqrt(np.mean(residual ** 2)))
    camera_height = float(abs(d))  # |normal·0 + d| dengan normal satuan

    # Pitch: sudut turun sumbu optik (+Z) terhadap bidang jalan.
    z_axis = np.array([0.0, 0.0, 1.0])
    ang_normal_z = np.degrees(np.arccos(np.clip(abs(normal @ z_axis), -1, 1)))
    pitch = 90.0 - ang_normal_z

    return GroundPlane(
        normal=normal,
        d=d,
        camera_height_m=camera_height,
        pitch_deg=float(pitch),
        inlier_ratio=float(len(inlier_idx) / len(points)),
        rms_residual_m=rms,
    )


def fit_from_depth(
    depth_m: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    region: Tuple[int, int, int, int],
    z_min: float = 0.5, z_max: float = 15.0,
    threshold: float = 0.08, iterations: int = 1000,
) -> GroundPlane:
    """Praktis: back-project region depth lalu fit bidang jalan sekaligus."""
    pts = backproject(depth_m, fx, fy, cx, cy, region=region, z_min=z_min, z_max=z_max)
    return fit_plane_ransac(pts, threshold=threshold, iterations=iterations)


def shift_plane(plane: GroundPlane, drop_m: float) -> GroundPlane:
    """Geser bidang TURUN (menjauhi kamera) sejauh drop_m meter, arah tetap.

    Normal berorientasi sehingga kamera ada di sisi positif (d > 0) dan -normal
    menunjuk ke bawah/ke dalam tanah. Menambah d berarti bidang bergeser sejauh
    drop_m searah -normal, yaitu turun, tanpa mengubah kemiringannya.

    Dipakai untuk mengubah bidang hasil fit TROTOAR menjadi bidang JALAN:
    orientasinya dipinjam dari trotoar (terbaca bersih oleh depth), posisinya
    diturunkan sejauh tinggi kerb sehingga berada di permukaan tempat kendaraan
    benar-benar berdiri.
    """
    return GroundPlane(
        normal=plane.normal.copy(),
        d=float(plane.d + drop_m),
        camera_height_m=float(plane.camera_height_m + drop_m),
        pitch_deg=plane.pitch_deg,
        inlier_ratio=plane.inlier_ratio,
        rms_residual_m=plane.rms_residual_m,
    )


def set_plane_height(plane: GroundPlane, height_m: float) -> GroundPlane:
    """Kunci tinggi kamera ke nilai terukur fisik, orientasi bidang tetap.

    Memisahkan dua besaran yang sering tercampur: ORIENTASI (kemiringan bidang,
    diambil dari fit depth) dan SKALA (tinggi kamera, paling andal bila diukur
    langsung dengan meteran saat pemasangan). Dengan memisahkannya, kesalahan
    pada salah satu tidak menyamarkan kesalahan pada yang lain saat diuji.
    """
    return GroundPlane(
        normal=plane.normal.copy(),
        d=float(height_m),
        camera_height_m=float(height_m),
        pitch_deg=plane.pitch_deg,
        inlier_ratio=plane.inlier_ratio,
        rms_residual_m=plane.rms_residual_m,
    )


def fit_road_plane_via_trotoar(
    depth_m: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    trotoar_region: Tuple[int, int, int, int],
    kerb_height_m: float,
    z_min: float = 0.5, z_max: float = 15.0,
    threshold: float = 0.08, iterations: int = 1000,
    camera_height_above_road_m: Optional[float] = None,
) -> GroundPlane:
    """Bidang JALAN yang orientasinya diambil dari permukaan TROTOAR.

    Alasannya: depth D435i terbaca bersih di paving trotoar (bertekstur) tetapi
    tidak andal di aspal (gelap, minim tekstur), sehingga fit langsung ke aspal
    menghasilkan kemiringan yang meleset. Lihat catatan GROUND_PLANE_SOURCE di
    config.py untuk bukti dan angkanya.

    Hasil akhirnya TETAP bidang jalan -- kendaraan tetap diukur pada permukaan
    tempat ia berdiri; hanya kemiringannya yang dipinjam dari trotoar lalu
    diturunkan sejauh tinggi kerb.
    """
    trotoar = fit_from_depth(depth_m, fx, fy, cx, cy, trotoar_region,
                             z_min=z_min, z_max=z_max,
                             threshold=threshold, iterations=iterations)
    road = shift_plane(trotoar, kerb_height_m)
    if camera_height_above_road_m is not None:
        road = set_plane_height(road, camera_height_above_road_m)
    return road
