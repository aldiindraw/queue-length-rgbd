"""Lanjutan eksploratif revisi 2.2: apakah kalibrasi dari banyak frame lebih stabil?

BUKAN bagian sistem; CSV resmi dan config tidak diubah. Dua cara ditetapkan SEBELUM melihat hasil,
masing-masing memakai 30 frame (tiap 20 frame) dalam 600 frame yang sama dengan yang sudah dipakai
untuk arah jalan, jadi tidak menambah waktu tunggu:
  median_bidang : bidang dipasang per frame (yang lolos cek tinggi), diambil median normal dan d;
  median_depth  : median depth per piksel atas 30 frame (nol diabaikan), lalu satu kali pemasangan.
Frame awal dibulatkan ke kelipatan 20 agar satu-frame dan banyak-frame dibandingkan setara.
Hanya untuk lima rekaman utuh (02, 04, 05, 08, 09); berkas potongan hanya punya 600 frame awal,
sehingga untuk 03, 06, 07 dihitung satu awal (frame 0).

    python scripts/uji_kalibrasi_banyak_frame.py
"""
import json
import warnings

import numpy as np

from geometri_uji import (HASIL, REKAMAN, Rekaman, arah_jalan, bidang, bidang_dari, data_gt, muat_cache,
                          putar_ulang, selaraskan_resmi)
from pisah_galat_klik import bangun_geometri
from uji_kalibrasi_awal import POTONGAN, N_AWAL, pitch, sudut

LANGKAH, BANYAK = 20, 30
CARA = ("satu_frame", "median_bidang", "median_depth")


def main():
    gt = data_gt()
    keluar = {c: {} for c in CARA}
    for rek in REKAMAN:
        rk = Rekaman(rek)
        cache = muat_cache(rek)
        n0, d0, r0, _ = bangun_geometri(rk.baris)
        N = max(rk.baris) + 1
        awal = [0] if rek in POTONGAN else sorted({LANGKAH * int(round(x / LANGKAH))
                                                   for x in np.linspace(0, N - 601, N_AWAL)})
        mentah, satu = {}, {}

        def ambil(f):
            if f not in mentah:
                mentah[f] = rk.depth(f)
            return mentah[f]

        def pasang(f):
            if f not in satu:
                dm = ambil(f)
                satu[f] = None if dm is None else bidang(selaraskan_resmi(dm))[0]
            return satu[f]

        for k in awal:
            frames = range(k, k + LANGKAH * BANYAK, LANGKAH)
            semua = {}
            f = k
            while pasang(f) is None and f < k + 300 and ambil(f) is not None:
                f += 1
            semua["satu_frame"] = pasang(f)
            ok = [p for p in (pasang(i) for i in frames) if p is not None]
            if ok:
                n = np.median([p.normal for p in ok], axis=0)
                semua["median_bidang"] = bidang_dari(n / np.linalg.norm(n), np.median([p.d for p in ok]))
            tumpuk = np.array([ambil(i) for i in frames if ambil(i) is not None], dtype=np.float32)
            tumpuk[tumpuk == 0] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nan_to_num(np.nanmedian(tumpuk, axis=0)).astype(np.uint16)
            semua["median_depth"] = bidang(selaraskan_resmi(med))[0]
            for c in CARA:
                p = semua.get(c)
                h = dict(awal=k, gagal=p is None)
                if p is not None:
                    r = arah_jalan(p, cache["arah"], range(0, 600) if rek in POTONGAN else range(k, k + 600))
                    h["arah_gagal"] = r is None
                    if r is not None:
                        h.update(d_tinggi=float(p.d - d0), d_miring=pitch(p.normal) - pitch(n0),
                                 d_arah=sudut(r, r0), hasil=putar_ulang(p, r, rk.baris, cache["jendela"]))
                keluar[c].setdefault(rek, []).append(h)
        for c in CARA:
            ringkas(c, rek, keluar[c][rek], gt)
        (HASIL / "kalibrasi_banyak_frame.json").write_text(json.dumps(keluar), encoding="utf8")

    for c in CARA:
        semua = [h for v in keluar[c].values() for h in v]
        ok = [h for h in semua if not h["gagal"] and not h.get("arah_gagal")]
        simpang = [h for h in ok if abs(h["d_miring"]) > 1 or abs(h["d_tinggi"]) > 0.10 or h["d_arah"] > 3]
        awal0 = [abs(x - gt[s]) for v in keluar[c].values() for s, x in v[0].get("hasil", {}).items()
                 if x is not None]
        print(f"TOTAL {c}: kalibrasi {len(ok)}/{len(semua)}, menyimpang {len(simpang)}, miring median "
              f"{np.median([abs(h['d_miring']) for h in ok]):.2f} p90 "
              f"{np.percentile([abs(h['d_miring']) for h in ok], 90):.2f}; mulai frame 0 (78 sampel): "
              f"MAE {np.mean(awal0):.3f} n={len(awal0)}")


def ringkas(c, rek, baris, gt):
    ok = [h for h in baris if not h["gagal"] and not h.get("arah_gagal")]
    if not ok:
        print(f"{rek} {c}: tidak ada kalibrasi yang berhasil")
        return
    simpang = sum(abs(h["d_miring"]) > 1 or abs(h["d_tinggi"]) > 0.10 or h["d_arah"] > 3 for h in ok)
    mae = [np.mean([abs(x - gt[s]) for s, x in h["hasil"].items() if x is not None] or [np.nan]) for h in ok]
    print(f"{rek} {c}: {len(ok)}/{len(baris)}, menyimpang {simpang}, |miring| med "
          f"{np.median([abs(h['d_miring']) for h in ok]):.2f}, MAE med {np.nanmedian(mae):.2f} "
          f"(min {np.nanmin(mae):.2f}, maks {np.nanmax(mae):.2f}), mulai-0 MAE {mae[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
