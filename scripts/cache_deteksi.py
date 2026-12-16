"""Simpan hasil deteksi+pelacakan sekali, untuk uji kalibrasi (revisi 2.2, 2.1, 1.2d).

Deteksi hanya bergantung pada citra RGB, bukan pada bidang jalan, sehingga cukup dihitung sekali:
  - jendela : 150 frame sebelum tiap sampel + frame sampel, pelacak direset per jendela
              (prosedur sama dengan komposisi_kelas.py);
  - arah    : pelacakan berurutan untuk estimasi arah jalan (seluruh rekaman untuk berkas utuh,
              600 frame awal untuk berkas potongan 03, 06, 07).
Hanya membaca rekaman; CSV resmi dan config tidak diubah. Bisa dijalankan ulang.

    python scripts/cache_deteksi.py 02 03 04 05 06 07 08 09
"""
import bisect
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from komposisi_kelas import GT, SUMBER, TS, Detektor, ambil_rgb, baca_csv, buka_db  # noqa: E402

CACHE = ROOT / "data/output/analisis_paper/cache"
JENDELA = 150
POTONGAN = {"03", "06", "07"}


def paket(boxes):
    return [(b.track_id, b.cls, b.x1, b.y1, b.x2, b.y2, b.conf) for b in boxes]


def lacak(det, db, tid, tipe, baris, frames):
    """{frame: daftar kotak} untuk frame yang citranya tersedia, pelacak direset di awal."""
    det.reset()
    out = {}
    for i in frames:
        if i not in baris:
            continue
        rgb = ambil_rgb(db, tid, tipe, int(baris[i]["timestamp_ns"]))
        if rgb is None:
            continue
        out[i] = paket(det.track(rgb))
    return out


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    sampel = [x[1] for x in json.loads(GT.read_text(encoding="utf8"))["tabel52"]]
    det = Detektor()
    for rek in sys.argv[1:]:
        tujuan = CACHE / f"deteksi_{rek}.pkl"
        if tujuan.exists():
            print(rek, "sudah ada", flush=True)
            continue
        baris = baca_csv(rek)
        db, tid, tipe = buka_db(SUMBER[rek])
        jendela = {}
        for sid in [s for s in sampel if s.startswith(rek + "-")]:
            f = int(sid.split("-")[1])
            jendela[sid] = lacak(det, db, tid, tipe, baris, range(max(0, f - JENDELA), f + 1))
            print(f"{sid}: {len(jendela[sid])} frame", flush=True)
        akhir = 600 if rek in POTONGAN else len(baris)
        arah = lacak(det, db, tid, tipe, baris, range(akhir))
        print(f"{rek}: arah {len(arah)} frame", flush=True)
        db.close()
        tmp = tujuan.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(dict(jendela=jendela, arah=arah)))
        tmp.replace(tujuan)


if __name__ == "__main__":
    main()
