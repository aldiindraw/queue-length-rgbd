"""Statistik tambahan untuk paper: cluster bootstrap, Bland-Altman, error vs jarak,
dan baseline jumlah kendaraan berhenti x 5 m.

Hanya membaca: GT 30 Nov (angka_revisi.json) dan CSV resmi queue_length_0X_yolo.csv.
Siklus antrean memakai aturan yang sama dengan tambah_sampel_gt.py
(frame terkunci, jeda > 60 frame = siklus baru, dihitung per rekaman).
Keluaran: data/output/analisis_paper/statistik.json
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "output"
GT = (ROOT.parent / "13_Revisi_Semhas" / "00_Naskah_Gabungan_Bab"
      / "revisi_gt_30nov" / "angka_revisi.json")
HASIL = OUTPUT / "analisis_paper"
JEDA_SIKLUS = 60
ULANG = 5000
SEED = 2026
KELOMPOK = [(4, 6), (7, 10), (11, 14), (15, 20)]


def baca_csv(kode):
    """Peta frame -> baris CSV resmi, dan peta frame terkunci -> nomor siklus."""
    baris, terkunci = {}, []
    with open(OUTPUT / f"queue_length_{kode}_yolo.csv", newline="") as f:
        for r in csv.DictReader(f):
            fid = int(r["frame_id"])
            baris[fid] = r
            if r["queue_length_m"].strip() and r["end_x"].strip():
                terkunci.append(fid)
    siklus, nomor, sebelum = {}, 0, None
    for fid in sorted(terkunci):
        if sebelum is not None and fid - sebelum > JEDA_SIKLUS:
            nomor += 1
        siklus[fid] = f"{kode}-{nomor}"
        sebelum = fid
    return baris, siklus


def metrik(e):
    return np.array([np.abs(e).mean(), np.sqrt((e ** 2).mean()), e.mean()])


def bootstrap(klaster, fungsi, rng):
    """Persentil 2,5 dan 97,5 dari fungsi(indeks) saat klaster diambil ulang."""
    unik = sorted(set(klaster))
    anggota = [np.flatnonzero(np.array(klaster) == k) for k in unik]
    nilai = []
    for _ in range(ULANG):
        pilih = rng.integers(0, len(unik), len(unik))
        idx = np.concatenate([anggota[p] for p in pilih])
        v = fungsi(idx)
        if v is not None:
            nilai.append(v)
    return np.percentile(np.array(nilai), [2.5, 97.5], axis=0)


def kemiringan(x, y):
    return np.polyfit(x, y, 1)[0]


def main():
    tabel = json.loads(GT.read_text(encoding="utf8"))["tabel52"]
    cache = {}
    ident, gt, sistem, siklus, rekaman, hitung = [], [], [], [], [], []
    for _, sampel, g, s, *_ in tabel:
        kode, fid = sampel.split("-")
        if kode not in cache:
            cache[kode] = baca_csv(kode)
        baris, peta = cache[kode]
        r = baris[int(fid)]
        ident.append(sampel)
        gt.append(g)
        sistem.append(s)
        siklus.append(peta[int(fid)])
        rekaman.append(kode)
        hitung.append(int(r["n_stopped"]))

    gt, sistem, hitung = map(np.array, (gt, sistem, hitung))
    e = sistem - gt
    e_base = hitung * 5.0 - gt
    rng = np.random.default_rng(SEED)
    semua_siklus = sum(len(set(p.values())) for _, p in
                       (baca_csv(f"{k:02d}") for k in range(2, 10)))

    def ci_metrik(klaster, pilih=None):
        if pilih is None:
            pilih = np.arange(len(e))
        k = [klaster[i] for i in pilih]
        return bootstrap(k, lambda idx: metrik(e[pilih][idx]), rng)

    hasil = {
        "n": len(e),
        "siklus_total_rekaman": semua_siklus,
        "siklus_berisi_sampel_valid": len(set(siklus)),
        "urutan_metrik": ["MAE", "RMSE", "bias"],
        "nilai": metrik(e).tolist(),
        "ci95_per_siklus": ci_metrik(siklus).T.tolist(),
        "ci95_per_rekaman": ci_metrik(rekaman).T.tolist(),
        "kelompok_jarak": {},
    }
    for lo, hi in KELOMPOK:
        pilih = np.flatnonzero((gt >= lo - 0.5) & (gt < hi + 0.5))
        hasil["kelompok_jarak"][f"{lo}-{hi}"] = {
            "n": len(pilih),
            "siklus": len({siklus[i] for i in pilih}),
            "nilai": metrik(e[pilih]).tolist(),
            "ci95_per_siklus": ci_metrik(siklus, pilih).T.tolist(),
        }

    # |galat| = a + b * jarak GT
    for nama, pilih in (("semua", np.arange(len(e))),
                        ("tanpa_galat_di_atas_3m", np.flatnonzero(np.abs(e) <= 3))):
        x, y = gt[pilih], np.abs(e[pilih])
        ci = bootstrap([siklus[i] for i in pilih],
                       lambda idx: kemiringan(x[idx], y[idx]) if np.ptp(x[idx]) else None,
                       rng)
        hasil[f"galat_vs_jarak_{nama}"] = {
            "n": len(pilih), "b_m_per_m": float(kemiringan(x, y)), "ci95": ci.tolist()}

    # Bland-Altman
    sd = e.std(ddof=1)
    rata = (sistem + gt) / 2
    loa = lambda idx: np.array([e[idx].mean() - 1.96 * e[idx].std(ddof=1),
                                e[idx].mean() + 1.96 * e[idx].std(ddof=1)])
    hasil["bland_altman"] = {
        "bias": float(e.mean()), "sd": float(sd),
        "batas_kesepakatan": loa(np.arange(len(e))).tolist(),
        "ci95_batas": bootstrap(siklus, loa, rng).T.tolist(),
        "kemiringan_selisih_vs_rata": float(kemiringan(rata, e)),
        "ci95_kemiringan": bootstrap(siklus, lambda idx: kemiringan(rata[idx], e[idx]),
                                     rng).tolist(),
    }

    # Baseline: jumlah kendaraan berhenti x 5 m, selisih MAE berpasangan
    hasil["baseline_hitung_x5"] = {
        "nilai": metrik(e_base).tolist(),
        "ci95_per_siklus": bootstrap(siklus, lambda idx: metrik(e_base[idx]), rng).T.tolist(),
        "selisih_mae_baseline_minus_sistem": float(np.abs(e_base).mean() - np.abs(e).mean()),
        "ci95_selisih": bootstrap(
            siklus, lambda idx: np.abs(e_base[idx]).mean() - np.abs(e[idx]).mean(), rng).tolist(),
    }

    HASIL.mkdir(exist_ok=True)
    (HASIL / "statistik.json").write_text(json.dumps(hasil, indent=1), encoding="utf8")
    print(json.dumps(hasil, indent=1))


if __name__ == "__main__":
    main()
