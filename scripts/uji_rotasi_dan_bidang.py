"""Revisi 2.1 (rotasi antarsensor) dan 1.2d (galat tinggi/kemiringan kamera).

2.1, tiga varian penyelarasan pada frame kalibrasi resmi tiap rekaman:
  resmi     : cara sekarang (intrinsik saja);
  maju      : proyeksi maju seperti rs.align, translasi saja (pemisah pengaruh cara proyeksi);
  rotasi    : proyeksi maju dengan rotasi dan translasi dari kalibrasi pabrik;
  kaku      : bidang resmi diputar dan digeser dengan (R, t) tanpa RANSAC ulang (pengaruh rotasi saja).
1.2d: bidang resmi digeser tingginya (+-0,05 dan +-0,10 m) atau kemiringannya (+-0,5 dan +-1 derajat).
Untuk tiap varian arah jalan dihitung ulang dan 78 sampel diputar ulang. Hanya membaca.

    python scripts/uji_rotasi_dan_bidang.py
"""
import json

import numpy as np

from geometri_uji import (HASIL, REKAMAN, Rekaman, arah_jalan, bidang, bidang_dari, data_gt, muat_cache,
                          putar_ulang, selaraskan, selaraskan_resmi)  # pertama: menambah folder proyek ke path
from analisis_statistik_paper import bootstrap
from config import CALIBRASI_MULAI_FRAME
from uji_kalibrasi_awal import pitch, sudut

GESER = {"tinggi-0.10": (-0.10, 0), "tinggi-0.05": (-0.05, 0), "tinggi+0.05": (0.05, 0),
         "tinggi+0.10": (0.10, 0), "miring-1": (0, -1.0), "miring-0.5": (0, -0.5),
         "miring+0.5": (0, 0.5), "miring+1": (0, 1.0)}


def putar_x(n, derajat):
    a = np.radians(derajat)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    calon = [R @ n, R.T @ n]
    # tanda positif = kemiringan kamera bertambah
    return max(calon, key=pitch) if derajat > 0 else min(calon, key=pitch)


def frame_kalibrasi(rk):
    f = CALIBRASI_MULAI_FRAME.get(f"Rekaman_{rk.rek}", 0)
    while True:
        dm = rk.depth(f)
        p, _ = bidang(selaraskan_resmi(dm))
        if p is not None:
            return f, dm, p
        f += 1


def main():
    gt = data_gt()
    hasil, geo = {}, {}
    for rek in REKAMAN:
        rk = Rekaman(rek)
        cache = muat_cache(rek)
        R, t = rk.ekstrinsik()
        f, dm, p = frame_kalibrasi(rk)
        varian = {"resmi": p, "maju": bidang(selaraskan(dm, np.eye(3), t))[1],
                  "rotasi": bidang(selaraskan(dm, R, t))[1]}
        # rotasi murni: bidang resmi (praktis di rangka depth) dipindah ke rangka RGB, tanpa RANSAC ulang
        varian["kaku"] = bidang_dari(R @ p.normal, p.d - (R @ p.normal) @ t)
        for nama, (dh, dp) in GESER.items():
            n = putar_x(p.normal, dp) if dp else p.normal
            varian[nama] = bidang_dari(n, p.d + dh)
        r_resmi = arah_jalan(p, cache["arah"], range(600))
        for nama, q in varian.items():
            r = arah_jalan(q, cache["arah"], range(600))
            hasil.setdefault(nama, {}).update(putar_ulang(q, r, rk.baris, cache["jendela"]))
            geo.setdefault(nama, {})[rek] = dict(frame=f, tinggi=float(q.d), miring=pitch(q.normal),
                                                 n=q.normal.tolist(), r=r.tolist(),
                                                 d_arah=sudut(r, r_resmi))
        print(rek, {a: (round(geo[a][rek]["tinggi"], 3), round(geo[a][rek]["miring"], 2),
                        round(geo[a][rek]["d_arah"], 2)) for a in ("resmi", "maju", "rotasi", "kaku")}, flush=True)

    ringkas = {}
    for nama, est in hasil.items():
        ada = [s for s in gt if est.get(s) is not None]
        e = np.array([est[s] - gt[s] for s in ada])
        d = dict(n=len(ada), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                 bias=float(e.mean()), di_atas_3m=int((np.abs(e) > 3).sum()))
        sama = [s for s in ada if hasil["resmi"].get(s) is not None]
        beda = np.array([abs(est[s] - gt[s]) - abs(hasil["resmi"][s] - gt[s]) for s in sama])
        d.update(n_berpasangan=len(sama), selisih_mae=float(beda.mean()),
                 membaik=int((beda < -0.5).sum()), memburuk=int((beda > 0.5).sum()))
        ringkas[nama] = d
        print(nama, {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}, flush=True)
    # selang kepercayaan selisih MAE berpasangan (resampling per sampel dalam rekaman)
    for nama in ("rotasi", "kaku"):
        sama = [s for s in gt if hasil["resmi"].get(s) is not None and hasil[nama].get(s) is not None]
        beda = np.array([abs(hasil[nama][s] - gt[s]) - abs(hasil["resmi"][s] - gt[s]) for s in sama])
        ci = bootstrap([s[:2] for s in sama], lambda i: np.array([beda[i].mean()]), np.random.default_rng(2026))
        ringkas[f"ci_selisih_{nama}_per_rekaman"] = ci.ravel().tolist()
        print(f"CI selisih MAE {nama} - resmi (per rekaman):", ci.ravel().round(3))
    for nama in ("maju", "rotasi", "kaku"):
        per = {}
        for rek in REKAMAN:
            u = [s for s in gt if s.startswith(rek) and hasil[nama].get(s) is not None
                 and hasil["resmi"].get(s) is not None]
            per[rek] = (len(u), round(float(np.mean([abs(hasil["resmi"][s] - gt[s]) for s in u])), 2),
                        round(float(np.mean([abs(hasil[nama][s] - gt[s]) for s in u])), 2))
        print(nama, "per rekaman (n, MAE resmi, MAE varian):", per)
    (HASIL / "rotasi_dan_bidang.json").write_text(
        json.dumps(dict(ringkas=ringkas, hasil=hasil, geometri=geo), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
