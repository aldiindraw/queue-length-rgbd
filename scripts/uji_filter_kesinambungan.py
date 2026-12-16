"""UJI EKSPERIMEN (2026-11-19): filter lateral + penjaga kesinambungan antrean.

TIDAK mengubah sistem resmi dan TIDAK menulis CSV resmi. Semua keluaran masuk
ke data/output/eksperimen_filter/.

Gagasan
-------
Semua 11 galat > 3 m bertanda negatif: kendaraan ujung antrean HILANG dari
kandidat. Dua di antaranya (03-2655, 02-749) tertolak batas lateral 5 m tipis
saja. Melebarkan batas tanpa penjaga (uji 8 m dulu) membuat kendaraan lajur
lain / parkir ikut terpilih. Maka diuji pasangan:
  - kendaraan berhenti dengan lateral di (5 m, LAT_EXT] = kandidat TAMBAHAN,
  - kandidat tambahan hanya diterima bila bersambung dengan antrean: jarak
    sepanjang jalan ke ujung antrean saat ini <= D meter (rantai, urut jarak).
Penguncian (>= 60% berhenti) tetap dihitung dari lajur INTI 5 m, jadi frame
yang terkunci sama dengan sistem resmi; yang berubah hanya pilihan ujung.

Varian juga memuat batas lateral polos 4/6/8 m (uji sensitivitas) dan
"ext tanpa penjaga" supaya efek penjaga terlihat terpisah.
Semua nilai ditetapkan SEBELUM hasil dilihat; semuanya dilaporkan.

Deteksi + pelacakan dijalankan SEKALI per frame; kotak yang sama diumpankan ke
semua varian (masing-masing punya riwayat kecepatan sendiri). Varian "base" =
QueueYoloEstimator asli -> pembanding terhadap CSV resmi.

Jalankan (dari 11_RGB_Depth_Pipeline):
    ../.venv/Scripts/python.exe scripts/uji_filter_kesinambungan.py            # semua rekaman
    ../.venv/Scripts/python.exe scripts/uji_filter_kesinambungan.py --rekaman 09
    ../.venv/Scripts/python.exe scripts/uji_filter_kesinambungan.py --eval     # hanya rangkum
"""
import argparse
import csv
import math
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                            # noqa: E402

from config import (                                          # noqa: E402
    DATA_OUTPUT, YOLO_CONF, FAR_ZONE_MIN_M, MAX_JARAK_UKUR_M, STOP_SPEED_MPS,
    STOP_MIN_TIME_S, TRACK_PURGE_S, QUEUE_STOPPED_FRACTION, LAKBAN_MAX_M,
    DIST_CALIB_SCALE, DIST_CALIB_OFFSET,
)
from src.queue_yolo import QueueYoloEstimator, QueueYoloResult  # noqa: E402

OUT = DATA_OUTPUT / "eksperimen_filter"
XLSX = DATA_OUTPUT / "gt_gabungan_rapi_90sampel.xlsx"
URUTAN = ["09", "04", "02", "07", "08", "03", "06", "05"]

# (nama, lat_inti, lat_ext, D)  -- D=None berarti tanpa penjaga
VARIAN = [
    ("lat4", 4.0, None, None),
    ("lat6", 6.0, None, None),
    ("lat8", 8.0, None, None),
    ("ext5.5_D6", 5.0, 5.5, 6.0),
    ("ext5.5_D8", 5.0, 5.5, 8.0),
    ("ext5.5_D10", 5.0, 5.5, 10.0),
    ("ext6_D6", 5.0, 6.0, 6.0),
    ("ext6_D8", 5.0, 6.0, 8.0),
    ("ext6_D10", 5.0, 6.0, 10.0),
    ("ext6_tanpajaga", 5.0, 6.0, None),
]
NAMA = ["base"] + [v[0] for v in VARIAN]


class EstimatorUji(QueueYoloEstimator):
    """Salinan logika `QueueYoloEstimator.update` + kandidat tambahan berpenjaga."""

    def __init__(self, plane, road_dir, lat_inti, lat_ext=None, jaga_d=None):
        super().__init__(plane, road_dir=road_dir)
        self.lat_inti, self.lat_ext, self.jaga_d = lat_inti, lat_ext, jaga_d

    def update(self, boxes, timestamp_ns):
        t_now = timestamp_ns / 1e9
        inti, ext, s_cam_box = [], [], {}
        for b in boxes:
            if not self._in_roi(b.ground_contact):
                continue
            s_stop, s_cam, lat = self._lane_metrics(b.ground_contact)
            if b.conf < YOLO_CONF and s_cam < FAR_ZONE_MIN_M:
                continue
            if not (s_stop >= -1.0 and s_cam <= MAX_JARAK_UKUR_M):
                continue
            if lat <= self.lat_inti:
                inti.append(b)
            elif self.lat_ext is not None and lat <= self.lat_ext:
                ext.append(b)
            else:
                continue
            s_cam_box[b.track_id] = s_cam

        stopped_ids = set()
        for b in inti + ext:
            G = self._ground_point(b.ground_contact)
            hist = self._hist.setdefault(b.track_id, deque())
            hist.append((t_now, G))
            while len(hist) > 2 and t_now - hist[1][0] >= STOP_MIN_TIME_S:
                hist.popleft()
            self._last_seen[b.track_id] = t_now
            speed = self._kecepatan(hist)
            if speed is not None and speed < STOP_SPEED_MPS:
                stopped_ids.add(b.track_id)
        for tid in list(self._last_seen):
            if t_now - self._last_seen[tid] > TRACK_PURGE_S:
                self._hist.pop(tid, None)
                self._last_seen.pop(tid, None)

        # Penguncian HANYA dari lajur inti (sama seperti sistem resmi bila inti = 5 m).
        n_lane = len(inti)
        n_stopped = sum(1 for b in inti if b.track_id in stopped_ids)
        is_stopped_state = n_lane > 0 and (n_stopped / n_lane) >= QUEUE_STOPPED_FRACTION
        if not is_stopped_state or n_stopped == 0:
            return QueueYoloResult(None, None, None, False, False, is_stopped_state,
                                   None, n_lane, n_stopped)

        stopped_inti = [b for b in inti if b.track_id in stopped_ids]
        far = max(stopped_inti, key=lambda b: s_cam_box[b.track_id])
        ujung = s_cam_box[far.track_id]
        # Kandidat tambahan: rantai urut jarak, putus pada celah > D.
        tambahan = sorted((b for b in ext if b.track_id in stopped_ids),
                          key=lambda b: s_cam_box[b.track_id])
        for b in tambahan:
            s = s_cam_box[b.track_id]
            if s <= ujung:
                continue
            if self.jaga_d is None or s - ujung <= self.jaga_d:
                far, ujung = b, s
            else:
                break

        gx, gy = far.ground_contact
        length = DIST_CALIB_SCALE * ujung + DIST_CALIB_OFFSET
        oklusi = self._terpotong_oklusi(far, boxes)
        return QueueYoloResult(
            queue_length_m=float(length), s_raw_m=float(ujung),
            lakban_m=float(self.cal.meter(gy)),
            tervalidasi=(ujung <= LAKBAN_MAX_M) and not oklusi,
            berisiko_oklusi=oklusi, is_stopped_state=True,
            end_pixel=(int(gx), int(gy)), n_lane=n_lane, n_stopped=n_stopped,
        )


def baca_sampel():
    import openpyxl
    ws = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)["Data"]
    out = []
    for r in list(ws.iter_rows(values_only=True))[1:]:
        try:
            gt = float(str(r[5]).replace(",", "."))
        except Exception:
            continue                      # GT ">20 m" tidak dihitung (aturan resmi)
        out.append((str(r[1]).zfill(2), int(r[2]), float(r[4]), gt))
    return out


def jalankan(kode, sampel):
    from src.pipeline_yolo import RGBDepthYoloPipeline
    db3 = ROOT / "data" / f"Rekaman_{kode}.db3"
    frame_maks = max(f for k, f, _, _ in sampel if k == kode)
    pipe = RGBDepthYoloPipeline(db3_path=db3)
    est = {}
    t0 = time.time()
    path = OUT / f"varian_{kode}.csv"
    with open(path, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["frame_id"] + NAMA + [f"{n}_end" for n in NAMA])
        for i, (ts, rgb, depth) in enumerate(pipe.reader.iter_synced()):
            if i > frame_maks:
                break
            res = pipe.process_frame(i, ts, rgb, depth)      # base = sistem asli
            if pipe.extent is not None and not est:
                p, rd = pipe.extent.plane, pipe.extent.road_dir
                for nama, li, le, d in VARIAN:
                    est[nama] = EstimatorUji(p, rd, li, le, d)
            if not est:
                continue
            boxes = pipe._last_boxes
            hasil = {"base": res}
            for nama in est:
                hasil[nama] = est[nama].update(boxes, ts)
            w.writerow([i] + [("%.3f" % hasil[n].queue_length_m) if hasil[n].queue_length_m is not None else ""
                              for n in NAMA]
                       + ["%d;%d" % hasil[n].end_pixel if hasil[n].end_pixel else "" for n in NAMA])
            if i % 500 == 0:
                print(f"  [{kode}] frame {i}/{frame_maks} | {(i + 1) / (time.time() - t0):.1f} fps", flush=True)
    print(f"[{kode}] selesai {(time.time() - t0) / 60:.1f} menit -> {path}", flush=True)


def metrik(es):
    n = len(es)
    if n == 0:
        return n, float("nan"), float("nan"), float("nan")
    return n, sum(abs(e) for e in es) / n, math.sqrt(sum(e * e for e in es) / n), sum(es) / n


def rangkum(sampel):
    data = {}
    for kode in sorted({k for k, _, _, _ in sampel}):
        p = OUT / f"varian_{kode}.csv"
        if not p.exists():
            print(f"(belum ada {p.name})")
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                data[(kode, int(r["frame_id"]))] = r
    sebelas = {"02-749", "02-7872", "03-2655", "03-4295", "03-4788", "03-8979",
               "04-3032", "04-4674", "06-7417", "07-559", "09-5224"}
    baris, rinci = [], []
    # cek kesetaraan base terhadap angka sistem resmi (xlsx)
    beda_base = []
    for k, f, sys_m, gt in sampel:
        r = data.get((k, f))
        if r and r["base"]:
            beda_base.append(abs(float(r["base"]) - sys_m))
    if beda_base:
        print(f"Cek base vs angka resmi xlsx: n={len(beda_base)}, maks |selisih| {max(beda_base):.3f} m, "
              f"rata-rata {sum(beda_base) / len(beda_base):.3f} m, <=0,05 m: {sum(b <= 0.05 for b in beda_base)}")
    for nama in NAMA:
        es, es11, es67, naik, turun, hilang = [], [], [], 0, 0, 0
        for k, f, sys_m, gt in sampel:
            r = data.get((k, f))
            if r is None:
                continue
            sid = f"{k}-{f}"
            if not r[nama]:
                hilang += 1
                continue
            e = float(r[nama]) - gt
            es.append(e)
            (es11 if sid in sebelas else es67).append(e)
            if nama != "base" and r["base"]:
                eb = float(r["base"]) - gt
                if abs(e) < abs(eb) - 0.05:
                    naik += 1
                elif abs(e) > abs(eb) + 0.05:
                    turun += 1
            if nama != "base" and r["base"] and abs(float(r[nama]) - float(r["base"])) > 0.05:
                rinci.append((nama, sid, gt, float(r["base"]), float(r[nama])))
        n, mae, rmse, bias = metrik(es)
        n11, mae11, _, _ = metrik(es11)
        n67, mae67, _, _ = metrik(es67)
        baris.append([nama, n, hilang, f"{mae:.3f}", f"{rmse:.3f}", f"{bias:+.3f}",
                      f"{mae11:.3f}", f"{mae67:.3f}", naik, turun])
    kepala = ["varian", "n", "tanpa_keluaran", "MAE", "RMSE", "bias", "MAE_11", "MAE_67", "membaik", "memburuk"]
    with open(OUT / "ringkasan_varian.csv", "w", newline="") as f:
        csv.writer(f).writerows([kepala] + baris)
    with open(OUT / "rincian_perubahan.csv", "w", newline="") as f:
        csv.writer(f).writerows([["varian", "sampel", "gt", "base", "varian_m"]] + rinci)
    print(" | ".join(kepala))
    for b in baris:
        print(" | ".join(str(x) for x in b))
    print(f"\nRincian sampel yang berubah (> 0,05 m): {OUT / 'rincian_perubahan.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rekaman", nargs="*", default=None)
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sampel = baca_sampel()
    if not a.eval:
        for kode in (a.rekaman or URUTAN):
            jalankan(kode, sampel)
    rangkum(sampel)


if __name__ == "__main__":
    main()
