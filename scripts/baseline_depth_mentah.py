"""Pembanding: jarak dari depth mentah di titik kontak yang sama dengan sistem.

Sistem : s = (t * q - G_foot) . r      (t = kedalaman bidang jalan di piksel itu)
Mentah : s = (z * q - G_foot) . r      (z = depth terukur di piksel itu)
Karena r tegak lurus n, G_foot . r = 0, sehingga s_mentah = s_sistem * z / t.

z = median depth bukan-nol dalam jendela k x k (depth sudah diselaraskan ke RGB).
Kendaraan yang dipilih sama dengan sistem. Hanya membaca; CSV resmi tidak diubah.

    python scripts/baseline_depth_mentah.py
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

from analisis_statistik_paper import GT, KELOMPOK, SEED, baca_csv, bootstrap, metrik  # noqa: E402
from pisah_galat_klik import bangun_geometri  # noqa: E402
from config import CALIBRASI_MULAI_FRAME, RGB_CX, RGB_CY, RGB_FX, RGB_FY  # noqa: E402
from src.alignment import DepthAligner  # noqa: E402
from src.vehicle_mask import VehicleMaskDetector  # noqa: E402

DATA = ROOT / "data"
HASIL = DATA / "output" / "analisis_paper"
NAMA_LAIN = {"02": "menit kedua", "04": "menit keempat", "05": "menit kelima"}
RGB = "/device_0/sensor_1/Color_0/image/data"
DEPTH = "/device_0/sensor_0/Depth_0/image/data"
JENDELA = (1, 5, 11)
DARI_CSV = {"06", "07"}

typestore = get_typestore(Stores.ROS2_FOXY)
aligner = DepthAligner()


def buka(rek):
    """db3 utuh di data/, atau potongan untuk rekaman yang hardisknya rusak."""
    for db in (DATA / f"Rekaman_{rek}.db3", DATA / f"{NAMA_LAIN.get(rek)}.db3",
               DATA / "potongan" / f"Rekaman_{rek}_potongan.db3"):
        if db.exists():
            imm = "" if "potongan" in db.name else "&immutable=1"
            return sqlite3.connect(db.resolve().as_uri() + "?mode=ro" + imm, uri=True, timeout=60)
    raise FileNotFoundError(rek)


def depth_raw(rek, t_rgb):
    npz = sorted((DATA / "potongan" / f"Rekaman_{rek}").glob("*.npz"))
    for p in npz:
        z = np.load(p)
        if int(z["t_rgb"]) == t_rgb:
            return z["depth"]
    con = buka(rek)
    tid = dict(con.execute("select name, id from topics"))[DEPTH]
    baris = con.execute("select id, timestamp from messages where timestamp between ? and ? and topic_id=?",
                        (t_rgb - 50_000_000, t_rgb + 50_000_000, tid)).fetchall()
    if not baris:
        raise LookupError(f"depth tidak ada: {rek} t={t_rgb}")
    mid = min(baris, key=lambda x: abs(x[1] - t_rgb))[0]
    (data,) = con.execute("select data from messages where id=?", (mid,)).fetchone()
    con.close()
    msg = typestore.deserialize_cdr(data, "sensor_msgs/msg/Image")
    return np.frombuffer(msg.data, dtype="<u2").reshape(msg.height, msg.width)


def depth_m(rek, t_rgb):
    return aligner.align(depth_raw(rek, t_rgb)).astype(np.float32) / 1000.0


def bidang(rek, baris):
    """Kalibrasi bidang jalan persis seperti pipeline (frame pertama yang wajar)."""
    fid = CALIBRASI_MULAI_FRAME.get(f"Rekaman_{rek}", 0)
    while True:
        p = VehicleMaskDetector.calibrate(depth_m(rek, int(baris[fid]["timestamp_ns"]))).plane
        if 1.5 <= p.camera_height_m <= 5.0:
            return p, fid
        fid += 1


def normal_d(p):
    return np.asarray(p.normal, dtype=float), float(p.d)


def sinar(u, v):
    return np.array([(u - RGB_CX) / RGB_FX, (v - RGB_CY) / RGB_FY, 1.0])


def cocok_resmi(n, d, baris):
    """Uji bidang: CSV resmi harus memenuhi s = t * (q . r) untuk satu r."""
    A, b = [], []
    for r in baris.values():
        if r["queue_length_m"].strip() and r["end_x"].strip():
            q = sinar(float(r["end_x"]), float(r["end_y"]))
            A.append(q * (-d / (n @ q)))
            b.append(float(r["queue_length_m"]))
    A, b = np.array(A), np.array(b)
    r_hat = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(np.median(np.abs(A @ r_hat - b)))


def main():
    tabel = json.loads(GT.read_text(encoding="utf8"))["tabel52"]
    cache, rows = {}, []
    for _, sampel, g, s, *_ in tabel:
        rek, fid = sampel.split("-")
        if rek not in cache:
            baris, siklus = baca_csv(rek)
            if rek in DARI_CSV:  # rekaman di hardisk rusak: bidang dibangun ulang dari CSV resmi
                n, d, _, res = bangun_geometri(baris)
                print(f"Rekaman_{rek}: bidang dari CSV resmi, tinggi {d:.2f} m, "
                      f"selisih median {np.median(res):.3f} m", flush=True)
            else:
                p, fkal = bidang(rek, baris)
                n, d = normal_d(p)
                print(f"Rekaman_{rek}: kalibrasi frame {fkal}, tinggi {p.camera_height_m:.2f} m, "
                      f"selisih median thd CSV resmi {cocok_resmi(n, d, baris):.3f} m", flush=True)
            cache[rek] = baris, siklus, n, d
        baris, siklus, n, d = cache[rek]
        r = baris[int(fid)]
        u, v = int(float(r["end_x"])), int(float(r["end_y"]))
        t = -d / (n @ sinar(u, v))
        D = depth_m(rek, int(r["timestamp_ns"]))
        row = {"sampel": sampel, "siklus": siklus[int(fid)], "gt_m": g, "sistem_m": s,
               "kedalaman_bidang_m": round(float(t), 3)}
        for k in JENDELA:
            h = k // 2
            win = D[max(v - h, 0):v + h + 1, max(u - h, 0):u + h + 1]
            win = win[win > 0]
            z = float(np.median(win)) if win.size else None
            row[f"z{k}_m"] = None if z is None else round(z, 3)
            row[f"mentah{k}_m"] = None if z is None else round(s * z / float(t), 3)
        rows.append(row)

    HASIL.mkdir(exist_ok=True)
    with open(HASIL / "baseline_depth_mentah.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    rng = np.random.default_rng(SEED)
    ringkas = {"n": len(rows)}
    for k in JENDELA:
        ada = [r for r in rows if r[f"mentah{k}_m"] is not None]
        e = np.array([r[f"mentah{k}_m"] - r["gt_m"] for r in ada])
        es = np.array([r["sistem_m"] - r["gt_m"] for r in ada])
        klaster = [r["siklus"] for r in ada]
        gt = np.array([r["gt_m"] for r in ada])
        ringkas[f"jendela_{k}"] = {
            "n_ada_depth": len(ada),
            "mentah_MAE_RMSE_bias": metrik(e).round(3).tolist(),
            "mentah_ci95": bootstrap(klaster, lambda i: metrik(e[i]), rng).T.round(3).tolist(),
            "sistem_pada_sampel_sama": metrik(es).round(3).tolist(),
            "selisih_MAE": round(float(np.abs(e).mean() - np.abs(es).mean()), 3),
            "ci95_selisih_MAE": bootstrap(
                klaster, lambda i: np.abs(e[i]).mean() - np.abs(es[i]).mean(), rng).round(3).tolist(),
            "per_jarak": {
                f"{lo}-{hi}": {"n": int(m.sum()),
                               "mentah": metrik(e[m]).round(3).tolist(),
                               "sistem": metrik(es[m]).round(3).tolist()}
                for lo, hi in KELOMPOK
                for m in [(gt >= lo - 0.5) & (gt < hi + 0.5)] if m.any()},
        }
    (HASIL / "baseline_depth_mentah.json").write_text(json.dumps(ringkas, indent=1), encoding="utf8")
    print(json.dumps(ringkas, indent=1))


if __name__ == "__main__":
    main()
