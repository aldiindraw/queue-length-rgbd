"""Ringkas sensitivitas_jendela.csv: tabel satu-ambang-berubah (2.5) dan leave-one-recording-out (1.8).

Aturan pemilihan pada LORO (ditetapkan sebelum melihat hasil): pilih kombinasi dengan MAE terkecil
pada sampel 7 rekaman lain; sampel tanpa keluaran dihitung sebagai estimasi 0 m (antrean tidak
dilaporkan). Hasil diuji pada rekaman yang ditinggalkan dengan aturan yang sama.

    python scripts/analisis_sensitivitas.py
"""
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analisis_statistik_paper import GT  # noqa: E402

HASIL = ROOT / "data/output/analisis_paper"
DASAR = "c0.2_v2.22_f0.6_l5"


def metrik(est, gt):
    ada = [(e, g) for e, g in zip(est, gt) if e is not None]
    if not ada:
        return dict(n=0)
    e = np.array([a - b for a, b in ada])
    return dict(n=len(ada), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                bias=float(e.mean()))


def main():
    gt = {s: g for _, s, g, *_ in json.loads(GT.read_text(encoding="utf8"))["tabel52"]}
    data = collections.defaultdict(dict)
    with open(HASIL / "sensitivitas_jendela.csv", newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            data[r["konfig"]][r["sampel"]] = float(r["hasil"]) if r["hasil"] else None
    sampel = sorted(data[DASAR])
    g = [gt[s] for s in sampel]
    keluar = {"n_sampel": len(sampel), "rekaman": sorted({s[:2] for s in sampel})}

    def baris(k):
        m = metrik([data[k].get(s) for s in sampel], g)
        d = [data[DASAR][s] for s in sampel]
        v = [data[k].get(s) for s in sampel]
        m["memburuk"] = sum(1 for a, b, t in zip(v, d, g) if a is not None and b is not None
                            and abs(a - t) - abs(b - t) > 0.5)
        m["membaik"] = sum(1 for a, b, t in zip(v, d, g) if a is not None and b is not None
                           and abs(b - t) - abs(a - t) > 0.5)
        return m

    satu = {}
    for nama, kunci in [("conf", "c"), ("speed", "v"), ("frac", "f"), ("lat", "l")]:
        nilai = sorted({k.split("_")[["c", "v", "f", "l"].index(kunci)][1:] for k in data if k.startswith("c")},
                       key=float)
        for x in nilai:
            bagian = dict(zip("cvfl", [p[1:] for p in DASAR.split("_")]))
            bagian[kunci] = x
            k = f"c{bagian['c']}_v{bagian['v']}_f{bagian['f']}_l{bagian['l']}"
            if k in data:
                satu[f"{nama}={x}"] = baris(k)
    for z in ("z15", "z8"):
        if z in data:
            satu[z] = baris(z)
    keluar["satu_ambang"] = satu

    # leave-one-recording-out
    konfig = [k for k in data if k.startswith("c")]
    est0 = {k: np.array([data[k].get(s) if data[k].get(s) is not None else 0.0 for s in sampel]) for k in konfig}
    g = np.array(g)
    rek = np.array([s[:2] for s in sampel])
    prediksi = np.zeros(len(sampel))
    lipatan = {}
    for r in sorted(set(rek)):
        latih, uji = rek != r, rek == r
        mae = {k: np.abs(est0[k][latih] - g[latih]).mean() for k in konfig}
        pilih = min(mae, key=lambda k: (mae[k], k != DASAR))
        prediksi[uji] = est0[pilih][uji]
        lipatan[r] = dict(pilih=pilih, mae_latih=float(mae[pilih]), n_uji=int(uji.sum()),
                          mae_uji=float(np.abs(est0[pilih][uji] - g[uji]).mean()),
                          mae_uji_dasar=float(np.abs(est0[DASAR][uji] - g[uji]).mean()))
    e = prediksi - g
    e0 = est0[DASAR] - g
    keluar["loro"] = dict(lipatan=lipatan, mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                          bias=float(e.mean()), tanpa_keluaran=int((prediksi == 0).sum()),
                          mae_dasar=float(np.abs(e0).mean()), rmse_dasar=float(np.sqrt((e0 ** 2).mean())),
                          rata_lipatan=float(np.mean([v["mae_uji"] for v in lipatan.values()])),
                          terbaik_semua=min(konfig, key=lambda k: np.abs(est0[k] - g).mean()),
                          mae_terbaik_semua=float(min(np.abs(est0[k] - g).mean() for k in konfig)))
    (HASIL / "sensitivitas_ringkas.json").write_text(json.dumps(keluar, indent=1), encoding="utf8")
    print(json.dumps(keluar, indent=1))


if __name__ == "__main__":
    main()
