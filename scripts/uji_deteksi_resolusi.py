"""UJI EKSPERIMEN (2026-11-19): resolusi YOLO dan ambang pelacak untuk sampel bergalat besar.

HANYA MEMBACA: tidak menyentuh config.py, kode sistem, maupun CSV resmi. Keluaran
masuk ke data/output/eksperimen_deteksi/.

Pertanyaan: dari 11 sampel bergalat > 3 m, enam gagal karena kendaraan ujung antrean tidak
terdeteksi / tidak masuk keluaran pelacak. Apakah deteksi pada resolusi lebih tinggi (kendaraan
jauh hanya beberapa piksel setelah gambar diperkecil ke 640) atau ambang pelacak yang
diselaraskan dengan ambang deteksi (0,20; bawaan ByteTrack menuntut 0,25 untuk track BARU)
memperbaikinya?

Varian (ditetapkan SEBELUM hasil dilihat, semuanya dilaporkan):
  base640     : sistem resmi (imgsz 640, bytetrack.yaml bawaan)       -> pembanding
  img960      : imgsz 960
  img1280     : imgsz 1280
  selaras640  : imgsz 640 + tracker dgn track_high/new_track_thresh = 0,20 (= YOLO_CONF)
  selaras1280 : imgsz 1280 + tracker selaras

Cara: tiap sampel dievaluasi pada JENDELA frame [f-150, f] (≈ 9 detik) dengan kalibrasi yang sama
seperti run resmi (frame awal rekaman). Pelacak dan riwayat kecepatan di-reset di awal jendela.
Kebenaran cara ini diperiksa dengan membandingkan base640 terhadap CSV resmi.

Jalankan (dari 11_RGB_Depth_Pipeline):
    ../.venv/Scripts/python.exe scripts/uji_deteksi_resolusi.py --set 11
    ../.venv/Scripts/python.exe scripts/uji_deteksi_resolusi.py --set 78 --varian base640 img1280
"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2                                                    # noqa: E402
import numpy as np                                            # noqa: E402
import openpyxl                                               # noqa: E402

from config import DATA_OUTPUT, YOLO_LANE_HALF_WIDTH_M, MAX_JARAK_UKUR_M, STOP_SPEED_MPS  # noqa: E402
from src.pipeline_yolo import RGBDepthYoloPipeline            # noqa: E402
from src.yolo_detector import YoloVehicleDetector, TrackedBox  # noqa: E402
from src.queue_yolo import QueueYoloEstimator                 # noqa: E402

OUT = DATA_OUTPUT / "eksperimen_deteksi"
XLSX = DATA_OUTPUT / "gt_gabungan_rapi_90sampel.xlsx"
WINDOW = 150
SEBELAS = ["02-749", "02-7872", "03-2655", "03-4295", "03-4788", "03-8979",
           "04-3032", "04-4674", "06-7417", "07-559", "09-5224"]
KELAS = {2: "mobil", 3: "motor", 5: "bus", 7: "truk"}
YAML_SELARAS = OUT / "bytetrack_selaras.yaml"
VARIAN = {
    "base640": (640, "bytetrack.yaml"),
    "img960": (960, "bytetrack.yaml"),
    "img1280": (1280, "bytetrack.yaml"),
    "selaras640": (640, str(YAML_SELARAS)),
    "selaras1280": (1280, str(YAML_SELARAS)),
}


class DetektorUji(YoloVehicleDetector):
    """Sama dengan detektor resmi, hanya imgsz dan tracker yang dapat diatur."""

    def __init__(self, imgsz, tracker):
        super().__init__()
        self.imgsz, self.tracker = imgsz, tracker

    def reset(self):
        p = self.model.predictor
        if p is not None and hasattr(p, "trackers"):
            for t in p.trackers:
                t.reset()

    def _track_normal(self, rgb):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        res = self.model.track(bgr, persist=True, conf=self.conf, classes=self.classes,
                               tracker=self.tracker, imgsz=self.imgsz, verbose=False, device=self.device)
        out = []
        if not res:
            return out
        boxes = res[0].boxes
        if boxes is None or boxes.id is None:
            return out
        ids = boxes.id.cpu().numpy().astype(int)
        clss = boxes.cls.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()
        for tid, c, (x1, y1, x2, y2) in zip(ids, clss, xyxy):
            out.append(TrackedBox(int(tid), int(c), float(x1), float(y1), float(x2), float(y2)))
        return out


def baca_sampel(hanya):
    ws = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)["Data"]
    out = []
    for r in list(ws.iter_rows(values_only=True))[1:]:
        try:
            gt = float(str(r[5]).replace(",", "."))
        except Exception:
            continue                                  # GT ">20 m" tidak dihitung
        sid = f"{str(r[1]).zfill(2)}-{int(r[2])}"
        if hanya and sid not in hanya:
            continue
        out.append((str(r[1]).zfill(2), int(r[2]), sid, gt))
    return out


def baca_resmi(kode):
    d = {}
    with open(DATA_OUTPUT / f"queue_length_{kode}_yolo.csv", newline="") as f:
        for r in csv.DictReader(f):
            d[int(r["frame_id"])] = float(r["queue_length_m"]) if r["queue_length_m"] else None
    return d


def catat_kotak(est, boxes, ujung):
    """Daftar singkat kotak yang lebih jauh dari ujung antrean terpilih (kandidat)."""
    out = []
    for b in boxes:
        gc = b.ground_contact
        in_roi = bool(est._in_roi(gc))
        s_stop, s_cam, lat = est._lane_metrics(gc)
        hist = est._hist.get(b.track_id)
        v = est._kecepatan(hist) if hist else None
        if not in_roi:
            st = "luar_ROI"
        elif lat > YOLO_LANE_HALF_WIDTH_M:
            st = "lateral>5"
        elif v is None:
            st = "None"
        elif v >= STOP_SPEED_MPS:
            st = "bergerak"
        else:
            st = "BERHENTI"
        if s_cam >= (ujung or 0) - 1.0 and s_cam <= 25.0:
            out.append(f"{KELAS.get(b.cls, b.cls)} {s_cam:.1f}m L{lat:.1f} {st}")
    return "; ".join(out) or "-"


def jalankan(kode, target, nama_varian, baris):
    pipe = RGBDepthYoloPipeline(db3_path=ROOT / "data" / f"Rekaman_{kode}.db3")
    resmi = baca_resmi(kode)
    frames = sorted(f for _, f, _, _ in target)
    sid_of = {f: s for _, f, s, _ in target}
    gt_of = {f: g for _, f, _, g in target}
    wins = []
    for f in frames:
        s = max(0, f - WINDOW)
        if wins and s <= wins[-1][1] + 1:
            wins[-1][1] = f
        else:
            wins.append([s, f])
    dets = {n: DetektorUji(*VARIAN[n]) for n in nama_varian}
    ests = {}
    plane = road_dir = None
    wi = 0
    t0 = time.time()
    print(f"\n=== Rekaman_{kode}: {len(frames)} sampel, jendela {wins}", flush=True)
    for i, (ts, rgb, depth) in enumerate(pipe.reader.iter_synced()):
        if i > frames[-1]:
            break
        if pipe.extent is None:                       # kalibrasi sekali, seperti sistem resmi
            pipe.detector = dets[nama_varian[0]]
            pipe.process_frame(i, ts, rgb, depth)
            if pipe.extent is not None:
                plane, road_dir = pipe.extent.plane, pipe.extent.road_dir
                print(f"  kalibrasi selesai di frame {i} ({time.time() - t0:.0f} s)", flush=True)
            continue
        while wi < len(wins) and i > wins[wi][1]:
            wi += 1
        if wi >= len(wins):
            break
        s, e = wins[wi]
        if i < s:
            continue
        if i == s or not ests:                        # awal jendela (atau jendela dimulai sebelum
            #                                           kalibrasi selesai): pelacak & riwayat baru
            for n in nama_varian:
                dets[n].reset()
                ests[n] = QueueYoloEstimator(plane, road_dir=road_dir)
        for n in nama_varian:
            pipe.detector = dets[n]
            pipe.extent = ests[n]
            pipe.results = []
            res = pipe.process_frame(i, ts, rgb, depth)
            if i in sid_of:
                baris.append(dict(varian=n, sampel=sid_of[i], gt=gt_of[i], resmi=resmi.get(i),
                                  hasil=res.queue_length_m, n_kotak=len(pipe._last_boxes),
                                  kandidat=catat_kotak(ests[n], pipe._last_boxes, res.queue_length_m)))
        if i in sid_of:
            print(f"  >> {sid_of[i]} selesai ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["11", "78"], default="11")
    ap.add_argument("--varian", nargs="*", default=list(VARIAN))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    YAML_SELARAS.write_text(
        "tracker_type: bytetrack\ntrack_high_thresh: 0.20\ntrack_low_thresh: 0.10\n"
        "new_track_thresh: 0.20\ntrack_buffer: 30\nmatch_thresh: 0.8\nfuse_score: True\n", encoding="utf-8")
    sampel = baca_sampel(SEBELAS if a.set == "11" else None)
    per = {}
    for k, f, s, g in sampel:
        per.setdefault(k, []).append((k, f, s, g))
    baris = []
    for kode in sorted(per, key=lambda k: max(f for _, f, _, _ in per[k])):
        jalankan(kode, per[kode], a.varian, baris)
        with open(OUT / f"hasil_{a.set}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(baris[0].keys()))
            w.writeheader()
            w.writerows(baris)

    # ---- ringkasan
    print("\n==== RINGKASAN (galat = hasil − GT, meter) ====")
    sids = [s for _, _, s, _ in sampel]
    print("sampel | GT | resmi | " + " | ".join(a.varian))
    for s in sids:
        brs = {r["varian"]: r for r in baris if r["sampel"] == s}
        if not brs:
            continue
        any_r = next(iter(brs.values()))
        cel = []
        for n in a.varian:
            h = brs[n]["hasil"] if n in brs else None
            cel.append("-" if h is None else f"{h:.2f} ({h - any_r['gt']:+.2f})")
        print(f"{s} | {any_r['gt']:g} | {any_r['resmi'] if any_r['resmi'] is None else round(any_r['resmi'], 2)} | " + " | ".join(cel))
    if "base640" in a.varian:
        cocok = sum(1 for r in baris if r["varian"] == "base640" and r["resmi"] is not None
                    and r["hasil"] is not None and abs(r["hasil"] - r["resmi"]) <= 0.1)
        tot = sum(1 for r in baris if r["varian"] == "base640")
        print(f"\nValidasi: base640 dalam jendela cocok dengan CSV resmi (≤ 0,1 m) pada {cocok} dari {tot} sampel")


if __name__ == "__main__":
    main()
