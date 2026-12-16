"""Estimasi ARAH JALAN dari arah gerak kendaraan (kalibrasi mandiri, portabel).

Masalah metode lama: arah jalan diambil dari proyeksi sumbu optik kamera ke
bidang jalan. Itu hanya benar bila kamera menghadap LURUS menyusuri jalan.
Kamera penelitian ini dipasang di tepi jalan MENYERONG ke badan jalan, sehingga
arahnya meleset dan jarak "sepanjang jalan" ikut salah.

Gagasan perbaikan: kendaraan bergerak MENYUSURI jalan, jadi arah dominan
perpindahan kendaraan di bidang jalan = arah jalan. Cukup dihitung SEKALI di
awal dari beberapa ratus frame, lalu dipakai seterusnya.

Terbukti lebih benar (scripts/uji_arah_jalan.py, 600 frame). Marka lakban
menempel pada tepi trotoar yang sejajar jalan, jadi jarak menyampingnya
terhadap sumbu jalan harus hampir sama semua:

    metode                          sudut   std lateral   rentang lateral
    lama (sumbu optik kamera)        +0,0    4,13 m        1,60 - 15,82 m
    dari gerak kendaraan            +24,3    0,49 m        0,07 -  1,81 m
    acuan (paling seragam)          +27,5    0,02 m        0,11 -  0,20 m

Rentang 1,60-15,82 m pada metode lama mustahil secara fisik untuk titik-titik
yang berada pada SATU GARIS LURUS. Metode gerak kendaraan meleset hanya 3,2
derajat dari acuan, dan tidak memerlukan marka fisik apa pun di lokasi baru --
sehingga lakban tetap murni alat validasi, bukan sumber pengukuran.
"""
from typing import Optional

import numpy as np

from src.ground_plane import GroundPlane, ray_plane_intersection
from config import (
    RGB_FX, RGB_FY, RGB_CX, RGB_CY,
    ROAD_DIR_CALIB_FRAMES, ROAD_DIR_MIN_GESER_M, ROAD_DIR_MIN_VEKTOR,
    MAX_JARAK_UKUR_M,
)


def arah_dari_sumbu_optik(plane: GroundPlane) -> np.ndarray:
    """Arah jalan cara lama: proyeksi sumbu optik kamera ke bidang jalan."""
    n = plane.normal
    z = np.array([0.0, 0.0, 1.0])
    u = z - (z @ n) * n
    return u / np.linalg.norm(u)


def arah_dari_gerak_kendaraan(plane: GroundPlane, reader, detector,
                              n_frame: int = ROAD_DIR_CALIB_FRAMES) -> Optional[np.ndarray]:
    """Arah jalan dari arah dominan perpindahan kendaraan di bidang jalan.

    Args:
        plane: bidang jalan hasil RANSAC.
        reader: pembaca rekaman (dibaca ulang dari awal khusus untuk kalibrasi).
        detector: detektor YOLO TERPISAH -- jangan pakai detektor lintasan utama
            supaya keadaan tracker-nya tidak tercemar oleh pra-lintasan ini.

    Returns:
        Vektor satuan arah jalan, atau None bila data gerak tidak cukup
        (mis. jalan sepi) -- pemanggil harus kembali ke sumbu optik.
    """
    n, d = plane.normal, plane.d
    prev, vecs = {}, []

    for i, (_, rgb, _) in enumerate(reader.iter_synced()):
        if i >= n_frame:
            break
        for b in detector.track(rgb):
            G = ray_plane_intersection(b.ground_contact, RGB_FX, RGB_FY,
                                       RGB_CX, RGB_CY, n, d)
            # Pengaman zona nyaris-sejajar horizon (pola sama dengan
            # MAX_JARAK_UKUR_M di queue_yolo.py). Tanpa ini, objek jauh yang
            # posisi pikselnya kebetulan dekat horizon hasil kalibrasi bisa
            # menghasilkan G dengan jarak tidak masuk akal dari goyangan
            # piksel yang sepenuhnya wajar -- vektor "gerak" itu lalu
            # mendominasi SVD di bawah (magnitudo besar = bobot besar) dan
            # membajak seluruh estimasi arah jalan. Terbukti nyata di
            # Rekaman_01: satu motor diam di baris piksel ~240 menghasilkan
            # vektor 29.758 m, arah jalan meleset 159,8 deg dari yang benar.
            if np.linalg.norm(G) > MAX_JARAK_UKUR_M:
                prev.pop(b.track_id, None)
                continue
            if b.track_id in prev:
                v = G - prev[b.track_id]
                if np.linalg.norm(v) > ROAD_DIR_MIN_GESER_M:
                    vecs.append(v)
            prev[b.track_id] = G

    if len(vecs) < ROAD_DIR_MIN_VEKTOR:
        return None

    # Buang komponen tegak lurus bidang, lalu cari arah dominan (SVD/PCA).
    V = np.array(vecs)
    Vp = V - np.outer(V @ n, n)
    Vp = Vp[np.linalg.norm(Vp, axis=1) > ROAD_DIR_MIN_GESER_M]
    if len(Vp) < ROAD_DIR_MIN_VEKTOR:
        return None

    _, _, vt = np.linalg.svd(Vp, full_matrices=False)
    arah = vt[0] / np.linalg.norm(vt[0])

    # SVD tidak menentukan tanda; samakan agar MENJAUHI kamera.
    jauh = ray_plane_intersection((RGB_CX, 200), RGB_FX, RGB_FY, RGB_CX, RGB_CY, n, d)
    if arah @ (jauh - (-d * n)) < 0:
        arah = -arah
    return arah
