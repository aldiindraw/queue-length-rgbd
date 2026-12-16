"""Deteksi + tracking kendaraan dengan YOLO (pretrained, tanpa training).

Sesuai arahan pembimbing: YOLO hanya dipakai untuk MENGOTAK (bounding box)
kendaraan yang melintas dan MELACAK (tracking) tiap kendaraan antar-frame,
supaya sistem tahu (a) mana kendaraan terakhir, dan (b) apakah kendaraan
sedang bergerak atau berhenti. Jarak/panjang antrean tetap dihitung terpisah
lewat integrasi RGBD + kalibrasi lakban (lihat queue_yolo.py).

Model COCO bawaan sudah mengenali car/motorcycle/bus/truck -> TIDAK perlu
melatih ulang. Tracking memakai ByteTrack bawaan ultralytics (persist=True).
"""
from dataclasses import dataclass
from typing import List

import numpy as np
import cv2

from config import (
    YOLO_MODEL, YOLO_CONF, YOLO_VEHICLE_CLASSES,
    YOLO_FAR_CROP_REGION, YOLO_FAR_CROP_SCALE, YOLO_FAR_CROP_ID_OFFSET,
    YOLO_CONF_LOW, YOLO_LOWCONF_TRACKER, YOLO_LOWCONF_ID_OFFSET,
)


@dataclass
class TrackedBox:
    """Satu kendaraan terdeteksi & terlacak pada satu frame."""
    track_id: int
    cls: int                      # kelas COCO (2/3/5/7)
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0             # keyakinan deteksi. Default 1.0 supaya kotak
                                  # dari lintasan normal selalu lolos penyaring
                                  # berbasis keyakinan di queue_yolo.py.

    @property
    def ground_contact(self):
        """Titik roda menyentuh jalan = tengah-bawah kotak (px, py)."""
        return (0.5 * (self.x1 + self.x2), self.y2)

    @property
    def center(self):
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))


class YoloVehicleDetector:
    """Bungkus ultralytics YOLO untuk deteksi+tracking kendaraan."""

    def __init__(self, model: str = YOLO_MODEL, conf: float = YOLO_CONF, device=None,
                 far_crop: bool = False, lowconf_far: bool = False):
        # Impor di dalam __init__ supaya modul lain tetap bisa di-import
        # walau ultralytics belum terpasang (mis. saat menulis kode).
        from ultralytics import YOLO
        import torch
        self.model = YOLO(model)
        # Pakai GPU (CUDA) bila ada -> real-time; jika tidak, CPU.
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.conf = conf
        self.classes = YOLO_VEHICLE_CLASSES

        # --- UJI COBA: crop-and-upscale utk kendaraan jauh (nonaktif default) ---
        # Model KEDUA dengan state tracker SENDIRI -- kalau dipaksa pakai model
        # yang sama, ID ByteTrack di jalur crop akan bentrok/campur dengan ID
        # jalur normal (dua-duanya mulai dari 1). Ini juga alasan track_id hasil
        # crop harus digeser YOLO_FAR_CROP_ID_OFFSET sebelum digabung: supaya
        # queue_yolo.py (yang mengunci riwayat per track_id) tidak menganggap
        # kendaraan normal id=3 sama dengan kendaraan crop id=3.
        self.far_crop = far_crop
        if far_crop:
            self.model_crop = YOLO(model)
            self.model_crop.to(self.device)

        # --- UJI COBA: ambang keyakinan rendah utk zona jauh (nonaktif default) ---
        # Model & tracker TERPISAH dengan alasan yang sama seperti far_crop:
        # state ByteTrack tidak boleh bercampur dengan lintasan utama.
        self.lowconf_far = lowconf_far
        if lowconf_far:
            self.model_low = YOLO(model)
            self.model_low.to(self.device)

    def track(self, rgb: np.ndarray) -> List[TrackedBox]:
        """Deteksi + lacak kendaraan pada satu frame RGB. Kembalikan daftar kotak."""
        out = self._track_normal(rgb)
        if self.far_crop:
            out += self._track_crop(rgb, existing=out)
        if self.lowconf_far:
            out += self._track_lowconf(rgb, existing=out)
        return out

    def _track_normal(self, rgb: np.ndarray) -> List[TrackedBox]:
        # Pipeline memakai RGB; ultralytics/cv2 mengasumsikan BGR -> konversi.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        res = self.model.track(
            bgr, persist=True, conf=self.conf, classes=self.classes,
            tracker="bytetrack.yaml", verbose=False, device=self.device,
        )
        out: List[TrackedBox] = []
        if not res:
            return out
        boxes = res[0].boxes
        if boxes is None or boxes.id is None:
            return out
        ids = boxes.id.cpu().numpy().astype(int)
        clss = boxes.cls.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()
        for tid, c, (x1, y1, x2, y2) in zip(ids, clss, xyxy):
            out.append(TrackedBox(int(tid), int(c), float(x1), float(y1),
                                  float(x2), float(y2)))
        return out

    def _track_lowconf(self, rgb: np.ndarray, existing: List[TrackedBox]) -> List[TrackedBox]:
        """Deteksi tambahan berkeyakinan RENDAH pada resolusi asli.

        Dijalankan pada frame penuh tanpa perbesaran, sehingga titik kontak roda
        tidak terdistorsi (pelajaran dari kegagalan crop-and-upscale). Kotak yang
        titik kontaknya berdekatan (<20 px) dengan deteksi normal dibuang supaya
        kendaraan yang sama tidak dihitung dua kali.

        Penyaringan JARAK (kotak lemah hanya sah di zona jauh) TIDAK dilakukan di
        sini melainkan di queue_yolo.py, karena hanya di sanalah bidang jalan
        tersedia untuk mengubah piksel menjadi meter.
        """
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        res = self.model_low.track(
            bgr, persist=True, conf=YOLO_CONF_LOW, classes=self.classes,
            tracker=YOLO_LOWCONF_TRACKER, verbose=False, device=self.device,
        )
        out: List[TrackedBox] = []
        if not res:
            return out
        boxes = res[0].boxes
        if boxes is None or boxes.id is None:
            return out
        ids = boxes.id.cpu().numpy().astype(int)
        clss = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        existing_pts = [e.ground_contact for e in existing]
        for tid, c, cf, (x1, y1, x2, y2) in zip(ids, clss, confs, xyxy):
            gcx, gcy = 0.5 * (x1 + x2), y2
            if any(np.hypot(gcx - ex, gcy - ey) < 20 for ex, ey in existing_pts):
                continue  # sudah tertangkap deteksi normal, jangan dobel
            out.append(TrackedBox(int(tid) + YOLO_LOWCONF_ID_OFFSET, int(c),
                                  float(x1), float(y1), float(x2), float(y2),
                                  conf=float(cf)))
        return out

    def _track_crop(self, rgb: np.ndarray, existing: List[TrackedBox]) -> List[TrackedBox]:
        """Deteksi tambahan pada region jauh yang dipotong & diperbesar.

        Dibuang kalau titik kontaknya dekat (<20 px, di skala asli) dengan
        deteksi normal yang SUDAH ADA -- mencegah kendaraan yang sama dihitung
        dua kali (sekali dari lintasan normal, sekali dari crop).
        """
        x0, y0, x1, y1 = YOLO_FAR_CROP_REGION
        sk = YOLO_FAR_CROP_SCALE
        sub = rgb[y0:y1, x0:x1]
        bgr = cv2.cvtColor(sub, cv2.COLOR_RGB2BGR)
        besar = cv2.resize(bgr, None, fx=sk, fy=sk, interpolation=cv2.INTER_CUBIC)

        res = self.model_crop.track(
            besar, persist=True, conf=self.conf, classes=self.classes,
            tracker="bytetrack.yaml", verbose=False, device=self.device,
        )
        out: List[TrackedBox] = []
        if not res:
            return out
        boxes = res[0].boxes
        if boxes is None or boxes.id is None:
            return out
        ids = boxes.id.cpu().numpy().astype(int)
        clss = boxes.cls.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()
        existing_pts = [e.ground_contact for e in existing]
        for tid, c, (a, b, cc, d) in zip(ids, clss, xyxy):
            # kembalikan ke koordinat frame RGB asli
            gx1, gy1 = a / sk + x0, b / sk + y0
            gx2, gy2 = cc / sk + x0, d / sk + y0
            gcx, gcy = 0.5 * (gx1 + gx2), gy2
            if any(np.hypot(gcx - ex, gcy - ey) < 20 for ex, ey in existing_pts):
                continue  # sudah tertangkap deteksi normal, jangan dobel
            out.append(TrackedBox(int(tid) + YOLO_FAR_CROP_ID_OFFSET, int(c),
                                  float(gx1), float(gy1), float(gx2), float(gy2)))
        return out
