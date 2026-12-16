"""Ringkas komposisi_kelas.json: jenis kendaraan di lajur dan pembanding jumlah x panjang per jenis.

Panjang per jenis (asumsi, ditetapkan sebelum dihitung): motor 2,0 m; mobil 4,5 m; truk 8 m;
bus 12 m. Kendaraan yang dijumlahkan = kendaraan BERHENTI di lajur (sama dengan pembanding x 5 m).

    python scripts/ringkas_komposisi.py
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analisis_statistik_paper import GT, KELOMPOK, SEED, baca_csv, bootstrap, metrik  # noqa: E402

OUT = ROOT / "data/output/analisis_paper"
PANJANG = {"motorcycle": 2.0, "car": 4.5, "truck": 8.0, "bus": 12.0}


def main():
    tabel = json.loads(GT.read_text(encoding="utf8"))["tabel52"]
    komp = json.loads((OUT / "komposisi_kelas.json").read_text(encoding="utf8"))
    peta = {}
    sid, gt, sistem, per_jenis, lima, siklus = [], [], [], [], [], []
    semua, berhenti, beda = collections.Counter(), collections.Counter(), []
    for _, s, g, est, *_ in tabel:
        if s not in komp:
            continue
        kode, f = s.split("-")
        if kode not in peta:
            peta[kode] = baca_csv(kode)
        k = komp[s]
        stop = [v for v in k["lajur"] if v["berhenti"]]
        semua.update(v["kelas"] for v in k["lajur"])
        berhenti.update(v["kelas"] for v in stop)
        if len(stop) != k["n_stopped_resmi"]:
            beda.append((s, len(stop), k["n_stopped_resmi"], k["hilang"]))
        sid.append(s)
        gt.append(g)
        sistem.append(est)
        per_jenis.append(sum(PANJANG[v["kelas"]] for v in stop))
        lima.append(5.0 * k["n_stopped_resmi"])
        siklus.append(peta[kode][1][int(f)])

    gt, sistem, per_jenis, lima = map(np.array, (gt, sistem, per_jenis, lima))
    hasil = {"n": len(sid), "semua_lajur": dict(semua), "berhenti": dict(berhenti),
             "jumlah_berhenti_beda": beda}
    rng = np.random.default_rng(SEED)
    for nama, v in [("sistem", sistem), ("x5", lima), ("per_jenis", per_jenis)]:
        e = v - gt
        ci = bootstrap(siklus, lambda i: metrik(e[i]), rng)
        hasil[nama] = {"metrik": list(metrik(e)), "ci": ci.tolist(),
                       "kelompok": {f"{a}-{b}": [int(((gt >= a) & (gt <= b)).sum()),
                                                 float(np.abs(e[(gt >= a) & (gt <= b)]).mean())]
                                    for a, b in KELOMPOK if ((gt >= a) & (gt <= b)).any()}}
    d = np.abs(per_jenis - gt) - np.abs(sistem - gt)
    hasil["selisih_mae_per_jenis_sistem"] = [float(d.mean())] + bootstrap(
        siklus, lambda i: d[i].mean(), rng).tolist()
    (OUT / "ringkas_komposisi.json").write_text(json.dumps(hasil, indent=1, default=float), encoding="utf8")
    print(json.dumps(hasil, indent=1, default=float))


if __name__ == "__main__":
    main()
