"""Fungsi bersama untuk uji revisi 2.2, 2.1, dan 1.2d (hanya membaca rekaman).

- buka rekaman dan ambil pasangan RGB/depth untuk nomor frame tertentu;
- penyelarasan depth ke RGB dengan atau tanpa rotasi antarsensor (cara seperti rs.align);
- arah jalan dari cache deteksi (rumus sama dengan src/road_direction.py);
- putar ulang jendela sampel dengan bidang jalan tertentu (src/queue_yolo.py apa adanya).
"""
import bisect
import json
import pickle
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from komposisi_kelas import GT, SUMBER, TS, baca_csv  # noqa: E402
from config import (DEPTH_CX, DEPTH_CY, DEPTH_FX, DEPTH_FY, MAX_JARAK_UKUR_M,  # noqa: E402
                    RGB_CX, RGB_CY, RGB_FX, RGB_FY, ROAD_DIR_MIN_GESER_M,
                    ROAD_DIR_MIN_VEKTOR)
from src.alignment import DepthAligner  # noqa: E402
from src.ground_plane import GroundPlane, ray_plane_intersection  # noqa: E402
from src.queue_yolo import QueueYoloEstimator  # noqa: E402
from src.vehicle_mask import VehicleMaskDetector  # noqa: E402
from src.yolo_detector import TrackedBox  # noqa: E402

HASIL = ROOT / "data/output/analisis_paper"
CACHE = HASIL / "cache"
RGB = "/device_0/sensor_1/Color_0/image/data"
DEPTH = "/device_0/sensor_0/Depth_0/image/data"
PENGGANTI = {"03": "02", "06": "08", "07": "08"}   # sesi dan kamera yang sama
REKAMAN = ["02", "03", "04", "05", "06", "07", "08", "09"]


class Rekaman:
    def __init__(self, rek):
        self.rek = rek
        self.baris = baca_csv(rek)
        self.db = sqlite3.connect(SUMBER[rek].as_uri() + "?mode=ro", uri=True)
        self.id = {}
        for tid, nama, tipe in self.db.execute("select id, name, type from topics"):
            self.id[nama] = (tid, tipe)
        self.t_depth = [t for (t,) in self.db.execute(
            "select timestamp from messages where topic_id=? order by timestamp", (self.id[DEPTH][0],))]

    def _pesan(self, topik, t):
        tid, tipe = self.id[topik]
        r = self.db.execute("select data from messages where topic_id=? and timestamp=?", (tid, t)).fetchone()
        return None if r is None else TS.deserialize_cdr(r[0], tipe)

    def teks(self, topik):
        tid, tipe = self.id[topik]
        r = self.db.execute("select data from messages where topic_id=? limit 1", (tid,)).fetchone()
        return TS.deserialize_cdr(r[0], tipe).data

    def depth_ada(self, frame):
        t = int(self.baris[frame]["timestamp_ns"])
        i = bisect.bisect_left(self.t_depth, t)
        return any(abs(self.t_depth[j] - t) <= 50e6 for j in (i - 1, i) if 0 <= j < len(self.t_depth))

    def depth(self, frame):
        """Depth mentah (mm) terdekat dengan frame RGB, batas 50 ms; None bila tidak ada."""
        if frame not in self.baris or not self.t_depth:
            return None
        t = int(self.baris[frame]["timestamp_ns"])
        i = bisect.bisect_left(self.t_depth, t)
        calon = [self.t_depth[j] for j in (i - 1, i) if 0 <= j < len(self.t_depth)]
        td = min(calon, key=lambda x: abs(x - t))
        if abs(td - t) > 50e6:
            return None
        m = self._pesan(DEPTH, td)
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 2).astype(np.uint16)
        return (a[:, :, 1] << 8) | a[:, :, 0]

    def rgb(self, frame):
        m = self._pesan(RGB, int(self.baris[frame]["timestamp_ns"]))
        if m is None:
            return None
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        return img[:, :, ::-1] if m.encoding == "bgr8" else img

    def ekstrinsik(self):
        """(R, t) depth -> RGB. Rotasi librealsense disimpan per kolom."""
        topik = "/device_0/sensor_1/Color_0/tf/ref_0"
        ada = self.db.execute("select 1 from messages where topic_id=? limit 1", (self.id[topik][0],)).fetchone()
        sumber = self if ada else Rekaman(PENGGANTI[self.rek])     # berkas potongan tanpa pesan info
        teks = sumber.teks(topik)
        bagian = dict(p.split("=") for p in teks.split(";"))

        def angka(s):
            x = s.split(",")           # koma dipakai sebagai desimal DAN pemisah
            return [float(f"{x[i]}.{x[i + 1]}") for i in range(0, len(x), 2)]

        R = np.array(angka(bagian["rotation"])).reshape(3, 3).T
        return R, np.array(angka(bagian["translation"]))


def selaraskan(depth_mm, R, t):
    """Depth -> citra RGB dengan proyeksi maju (seperti rs.align); hasil dalam meter.

    Nilai yang disimpan adalah kedalaman di rangka kamera RGB; tumpang tindih diambil yang terdekat.
    """
    z = depth_mm.astype(np.float64) / 1000.0
    vv, uu = np.nonzero(z > 0)
    z = z[vv, uu]
    titik = []
    for geser in (-0.5, 0.5):
        P = np.stack([(uu + geser - DEPTH_CX) / DEPTH_FX * z, (vv + geser - DEPTH_CY) / DEPTH_FY * z, z])
        P = R @ P + t[:, None]
        u = np.floor(RGB_FX * P[0] / P[2] + RGB_CX + 0.5).astype(int)
        v = np.floor(RGB_FY * P[1] / P[2] + RGB_CY + 0.5).astype(int)
        titik.append((u, v, P[2]))
    (u0, v0, z0), (u1, v1, z1) = titik
    zc = (z0 + z1) / 2
    hasil = np.full((720, 1280), np.inf)
    for dv in range(int(np.max(v1 - v0)) + 1):
        for du in range(int(np.max(u1 - u0)) + 1):
            u, v = u0 + du, v0 + dv
            ok = (u <= u1) & (v <= v1) & (u >= 0) & (u < 1280) & (v >= 0) & (v < 720)
            np.minimum.at(hasil, (v[ok], u[ok]), zc[ok])
    hasil[~np.isfinite(hasil)] = 0.0
    return hasil.astype(np.float32)


def selaraskan_resmi(depth_mm, aligner=DepthAligner()):
    return aligner.align(depth_mm).astype(np.float32) / 1000.0


def bidang(depth_m):
    """Bidang jalan dengan prosedur resmi; None bila tinggi di luar 1,5-5 m atau titik kurang."""
    try:
        p = VehicleMaskDetector.calibrate(depth_m).plane
    except (ValueError, RuntimeError):
        return None, None
    return (p if 1.5 <= p.camera_height_m <= 5.0 else None), p


def bidang_dari(n, d):
    return GroundPlane(normal=np.asarray(n, float), d=float(d), camera_height_m=float(d), pitch_deg=0.0,
                       inlier_ratio=0.0, rms_residual_m=0.0)


def muat_cache(rek):
    return pickle.loads((CACHE / f"deteksi_{rek}.pkl").read_bytes())


def arah_jalan(plane, deteksi, frames):
    """Salinan aturan src/road_direction.arah_dari_gerak_kendaraan atas kotak tersimpan."""
    n, d = plane.normal, plane.d
    sebelum, vektor = {}, []
    for i in frames:
        for tid, _, x1, _, x2, y2, _ in deteksi.get(i, []):
            G = ray_plane_intersection((0.5 * (x1 + x2), y2), RGB_FX, RGB_FY, RGB_CX, RGB_CY, n, d)
            if np.linalg.norm(G) > MAX_JARAK_UKUR_M:
                sebelum.pop(tid, None)
                continue
            if tid in sebelum:
                v = G - sebelum[tid]
                if np.linalg.norm(v) > ROAD_DIR_MIN_GESER_M:
                    vektor.append(v)
            sebelum[tid] = G
    if len(vektor) < ROAD_DIR_MIN_VEKTOR:
        return None
    V = np.array(vektor)
    Vp = V - np.outer(V @ n, n)
    Vp = Vp[np.linalg.norm(Vp, axis=1) > ROAD_DIR_MIN_GESER_M]
    if len(Vp) < ROAD_DIR_MIN_VEKTOR:
        return None
    _, _, vt = np.linalg.svd(Vp, full_matrices=False)
    arah = vt[0] / np.linalg.norm(vt[0])
    jauh = ray_plane_intersection((RGB_CX, 200), RGB_FX, RGB_FY, RGB_CX, RGB_CY, n, d)
    if arah @ (jauh - (-d * n)) < 0:
        arah = -arah
    return arah


def data_gt():
    """{id_sampel: ground truth (m)} untuk 78 sampel."""
    return {s: g for _, s, g, *_ in json.loads(GT.read_text(encoding="utf8"))["tabel52"]}


def putar_ulang(plane, r, rows, jendela):
    """{id_sampel: panjang antrean atau None} untuk sampel satu rekaman."""
    hasil = {}
    for sid, frames in jendela.items():
        f = int(sid.split("-")[1])
        est = QueueYoloEstimator(plane, road_dir=r)
        res = None
        for i in sorted(frames):
            boxes = [TrackedBox(*b) for b in frames[i]]
            res = est.update(boxes, int(rows[i]["timestamp_ns"]))
        hasil[sid] = res.queue_length_m if res and f in frames else None
    return hasil
