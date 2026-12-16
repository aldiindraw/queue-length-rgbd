"""Revisi 1.2b dan 2.6: jenis kendaraan pada 78 sampel dan pembanding jumlah x panjang per jenis.

Untuk tiap sampel, detektor + pelacak + penaksir antrean resmi dijalankan ulang pada 150 frame
sebelum frame sampel (sama dengan uji jendela sebelumnya). Bidang jalan dan arah jalan dibangun
ulang dari CSV resmi (pisah_galat_klik.bangun_geometri), jadi hanya citra RGB yang dibaca.
Hanya membaca; CSV resmi dan config tidak diubah.

    python scripts/komposisi_kelas.py 02 03 04 05 08 09
"""
import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from rosbags.typesys import Stores, get_typestore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import FAR_ZONE_MIN_M, MAX_JARAK_UKUR_M, STOP_SPEED_MPS, YOLO_CONF, YOLO_LANE_HALF_WIDTH_M  # noqa: E402
from pisah_galat_klik import bangun_geometri  # noqa: E402
from src.ground_plane import GroundPlane  # noqa: E402
from src.queue_yolo import QueueYoloEstimator  # noqa: E402
from src.yolo_detector import YoloVehicleDetector  # noqa: E402

GT = ROOT.parent / "13_Revisi_Semhas/00_Naskah_Gabungan_Bab/revisi_gt_30nov/angka_revisi.json"
OUT = ROOT / "data/output/analisis_paper"
JENDELA = 150
RGB = "/device_0/sensor_1/Color_0/image/data"
SUMBER = {
    "02": ROOT / "data/menit kedua.db3", "04": ROOT / "data/menit keempat.db3",
    "05": ROOT / "data/menit kelima.db3", "08": ROOT / "data/Rekaman_08.db3",
    "09": ROOT / "data/Rekaman_09.db3",
    "03": ROOT / "data/potongan/Rekaman_03_potongan.db3",
    "06": ROOT / "data/potongan/Rekaman_06_potongan.db3",
    "07": ROOT / "data/potongan/Rekaman_07_potongan.db3",
}
KELAS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
TS = get_typestore(Stores.ROS2_FOXY)


class Detektor(YoloVehicleDetector):
    def reset(self):
        p = self.model.predictor
        if p is not None and hasattr(p, "trackers"):
            for t in p.trackers:
                t.reset()


def baca_csv(rek):
    with open(ROOT / f"data/output/queue_length_{rek}_yolo.csv", newline="", encoding="utf8") as f:
        return {int(r["frame_id"]): r for r in csv.DictReader(f)}


def buka_db(path):
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    tid, tipe = db.execute("select id, type from topics where name=?", (RGB,)).fetchone()
    return db, tid, tipe


def ambil_rgb(db, tid, tipe, t):
    r = db.execute("select data from messages where topic_id=? and timestamp=?", (tid, t)).fetchone()
    if r is None:
        return None
    m = TS.deserialize_cdr(r[0], tipe)
    img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
    return img[:, :, ::-1] if m.encoding == "bgr8" else img


def status_kotak(est, boxes):
    """Kotak di lajur (aturan resmi) dengan kelas, s, dan status berhenti."""
    out = []
    for b in boxes:
        if not est._in_roi(b.ground_contact):
            continue
        s_stop, s_cam, lat = est._lane_metrics(b.ground_contact)
        if b.conf < YOLO_CONF and s_cam < FAR_ZONE_MIN_M:
            continue
        if not (s_stop >= -1.0 and lat <= YOLO_LANE_HALF_WIDTH_M and s_cam <= MAX_JARAK_UKUR_M):
            continue
        h = est._hist.get(b.track_id)
        v = est._kecepatan(h) if h else None
        out.append(dict(kelas=KELAS.get(b.cls, str(b.cls)), s=round(s_cam, 3),
                        berhenti=bool(v is not None and v < STOP_SPEED_MPS)))
    return out


def main():
    rek_dipilih = sys.argv[1:]
    sampel = [x[1] for x in json.loads(GT.read_text(encoding="utf8"))["tabel52"]]
    det = Detektor()
    hasil_path = OUT / "komposisi_kelas.json"
    hasil = json.loads(hasil_path.read_text(encoding="utf8")) if hasil_path.exists() else {}
    for rek in rek_dipilih:
        baris = baca_csv(rek)
        n, d, r, sisa = bangun_geometri(baris)
        plane = GroundPlane(normal=n, d=d, camera_height_m=d, pitch_deg=0.0,
                            inlier_ratio=0.0, rms_residual_m=0.0)
        db, tid, tipe = buka_db(SUMBER[rek])
        for sid in [s for s in sampel if s.startswith(rek + "-")]:
            f = int(sid.split("-")[1])
            det.reset()
            est = QueueYoloEstimator(plane, road_dir=r)
            hilang = 0
            res = boxes = None
            for i in range(max(0, f - JENDELA), f + 1):
                if i not in baris:
                    continue
                t = int(baris[i]["timestamp_ns"])
                rgb = ambil_rgb(db, tid, tipe, t)
                if rgb is None:
                    hilang += 1
                    continue
                boxes = det.track(rgb)
                res = est.update(boxes, t)
            lajur = status_kotak(est, boxes or [])
            resmi = baris[f]["queue_length_m"]
            hasil[sid] = dict(
                rek=rek, frame=f, hilang=hilang, hasil=res.queue_length_m if res else None,
                resmi=float(resmi) if resmi.strip() else None,
                n_stopped_resmi=int(baris[f]["n_stopped"]), n_stopped=res.n_stopped if res else None,
                lajur=lajur)
            print(f"{sid}: hasil {hasil[sid]['hasil']} resmi {hasil[sid]['resmi']} "
                  f"berhenti {hasil[sid]['n_stopped']}/{hasil[sid]['n_stopped_resmi']} hilang {hilang}",
                  flush=True)
            hasil_path.write_text(json.dumps(hasil, indent=1), encoding="utf8")
        db.close()


if __name__ == "__main__":
    main()
