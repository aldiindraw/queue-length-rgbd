"""Revisi 2.2: kalibrasi dimulai dari 50 frame berbeda per rekaman.

Untuk tiap frame awal k: bidang jalan dari depth frame k (prosedur resmi); bila ditolak cek tinggi
1,5-5 m, dicoba frame berikutnya (perilaku pipeline). Arah jalan dari 600 frame mulai k
(rekaman utuh) atau dari 600 frame awal (berkas potongan 03, 06, 07). Lalu seluruh sampel
rekaman itu diputar ulang dengan kalibrasi tersebut.

Batas "menyimpang" ditetapkan SEBELUM melihat hasil, dibanding kalibrasi resmi rekaman:
kemiringan > 1 derajat, atau tinggi > 0,10 m, atau arah jalan > 3 derajat.

Hanya membaca; CSV resmi dan config tidak diubah. Perlu cache_deteksi.py lebih dulu.

    python scripts/uji_kalibrasi_awal.py
"""
import json

import numpy as np

from geometri_uji import (HASIL, REKAMAN, Rekaman, arah_jalan, bidang, data_gt, muat_cache, putar_ulang,
                          selaraskan_resmi)
from komposisi_kelas import SUMBER
from pisah_galat_klik import bangun_geometri

N_AWAL = 50
POTONGAN = {"03", "06", "07"}


def pitch(n):
    return float(90.0 - np.degrees(np.arccos(np.clip(abs(n[2]), -1, 1))))


def sudut(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def main():
    gt = data_gt()
    keluar = {}
    for rek in REKAMAN:
        rk = Rekaman(rek)
        cache = muat_cache(rek)
        n0, d0, r0, _ = bangun_geometri(rk.baris)
        N = max(rk.baris) + 1
        if rek in POTONGAN:
            ada = [i for i in sorted(rk.baris) if rk.depth_ada(i)]
            awal = [ada[j] for j in np.linspace(0, len(ada) - 1, N_AWAL).astype(int)]
        else:
            awal = [int(x) for x in np.linspace(0, N - 601, N_AWAL)]
        baris_hasil = []
        for k in awal:
            f, ditolak, p = k, 0, None
            while f < N and ditolak < 300:
                dm = rk.depth(f)
                if dm is None:
                    break
                p, _ = bidang(selaraskan_resmi(dm))
                if p is not None:
                    break
                f, ditolak = f + 1, ditolak + 1
            h = dict(awal=k, frame=f, ditolak=ditolak, gagal=p is None)
            if p is not None:
                r = arah_jalan(p, cache["arah"], range(0, 600) if rek in POTONGAN else range(f, f + 600))
                est = putar_ulang(p, r, rk.baris, cache["jendela"]) if r is not None else {}
                h.update(tinggi=float(p.d), miring=pitch(p.normal), inlier=float(p.inlier_ratio),
                         d_tinggi=float(p.d - d0), d_miring=pitch(p.normal) - pitch(n0),
                         d_arah=None if r is None else sudut(r, r0), arah_gagal=r is None, hasil=est)
            baris_hasil.append(h)
        keluar[rek] = baris_hasil
        (HASIL / "kalibrasi_awal.json").write_text(json.dumps(keluar, indent=1), encoding="utf8")
        ringkas(rek, baris_hasil, gt)


def ringkas(rek, baris_hasil, gt):
    ok = [h for h in baris_hasil if not h["gagal"] and not h["arah_gagal"]]
    simpang = [h for h in ok if abs(h["d_miring"]) > 1 or abs(h["d_tinggi"]) > 0.10 or h["d_arah"] > 3]
    mae = []
    for h in ok:
        e = [abs(v - gt[s]) for s, v in h["hasil"].items() if v is not None]
        mae.append((np.mean(e) if e else np.nan, len(e), len(h["hasil"])))
    m = np.array([x[0] for x in mae])
    print(f"{rek}: gagal {len(baris_hasil) - len(ok)}/{len(baris_hasil)}, ditolak cek tinggi "
          f"{sum(h['ditolak'] > 0 for h in baris_hasil)}, menyimpang {len(simpang)}; tinggi "
          f"{np.min([h['tinggi'] for h in ok]):.2f}-{np.max([h['tinggi'] for h in ok]):.2f}, miring "
          f"{np.min([h['miring'] for h in ok]):.1f}-{np.max([h['miring'] for h in ok]):.1f}, arah beda med/maks "
          f"{np.median([h['d_arah'] for h in ok]):.1f}/{np.max([h['d_arah'] for h in ok]):.1f}; MAE med "
          f"{np.nanmedian(m):.2f} (min {np.nanmin(m):.2f}, maks {np.nanmax(m):.2f}); keluaran "
          f"{sum(x[1] for x in mae)}/{sum(x[2] for x in mae)}", flush=True)


if __name__ == "__main__":
    main()
