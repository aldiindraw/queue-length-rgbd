"""Kesepakatan dua pembaca GT (revisi 2.4). Hanya membaca lembar isian; tidak mengubah GT resmi."""
import csv, json
from pathlib import Path
import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT / "data" / "preview"
OUT = ROOT / "data" / "output" / "analisis_paper"


def nilai(x):
    s = str(x).strip()
    return None if s.startswith(">") else float(s.replace(",", "."))


def baca(path, sheet, baris_awal):
    ws = openpyxl.load_workbook(path, data_only=True)[sheet]
    return {int(r[0]): nilai(r[2]) for r in ws.iter_rows(min_row=baris_awal, values_only=True)
            if isinstance(r[0], int)}


def icc(m):
    """ICC(2,1) kesepakatan absolut dan ICC(3,1) konsistensi (McGraw & Wong 1996)."""
    n, k = m.shape
    gm = m.mean()
    msr = k * ((m.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((m.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((m - gm) ** 2).sum() - msr * (n - 1) - msc * (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    return ((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n),
            (msr - mse) / (msr + (k - 1) * mse))


def metrik(sistem, gt):
    e = sistem - gt
    return dict(n=len(e), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                bias=float(e.mean()))


p1 = baca(PREV / "gt_buta_v2" / "gt_buta_lembar_isian_KOREKSI_30nov_1620.xlsx", "Lembar Isian", 5)
p2 = baca(PREV / "pembaca_kedua" / "lembar_isian_pembaca_kedua_ASLI_16des.xlsx", "Isian", 2)
peta = {int(r["nomor"]): f'{int(r["rekaman"]):02d}-{int(r["frame"])}'
        for r in csv.DictReader(open(PREV / "gt_buta_v2" / "gt_buta_pemetaan.csv", encoding="utf-8-sig"))}
assert sorted(p1) == sorted(p2) == list(range(1, 91))

dua = [i for i in p1 if p1[i] is not None and p2[i] is not None]
m = np.array([[p1[i], p2[i]] for i in dua])
d = m[:, 1] - m[:, 0]
i21, i31 = icc(m)

rng = np.random.default_rng(2026)
boot = [icc(m[rng.integers(0, len(m), len(m))])[0] for _ in range(5000)]

hasil = dict(
    n_semua=90,
    keduanya_le20=len(dua),
    keduanya_gt20=sum(p1[i] is None and p2[i] is None for i in p1),
    hanya_p1_gt20=[(peta[i], p2[i]) for i in p1 if p1[i] is None and p2[i] is not None],
    hanya_p2_gt20=[(peta[i], p1[i]) for i in p1 if p1[i] is not None and p2[i] is None],
    icc21=float(i21), icc31=float(i31),
    icc21_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    selisih_rata=float(d.mean()), selisih_sd=float(d.std(ddof=1)),
    selisih_abs_rata=float(np.abs(d).mean()), selisih_abs_median=float(np.median(np.abs(d))),
    sama_persis=int((d == 0).sum()), dalam_1m=int((np.abs(d) <= 1).sum()),
    dalam_2m=int((np.abs(d) <= 2).sum()), lebih_3m=int((np.abs(d) > 3).sum()),
    per_jarak={},
)
for lo, hi in [(0, 6), (7, 10), (11, 14), (15, 20)]:
    s = (m[:, 0] >= lo) & (m[:, 0] <= hi)
    hasil["per_jarak"][f"{lo}-{hi}"] = dict(n=int(s.sum()), selisih_rata=float(d[s].mean()),
                                          abs_rata=float(np.abs(d[s]).mean()),
                                          dalam_1m=int((np.abs(d[s]) <= 1).sum()))
hasil["beda_lebih_3m"] = [(peta[i], p1[i], p2[i]) for i in dua if abs(p2[i] - p1[i]) > 3]

# Sistem (System_m rekap, sama dengan Tabel 5.2) terhadap tiap pembaca
ang = json.load(open(ROOT.parent / "13_Revisi_Semhas" / "00_Naskah_Gabungan_Bab" / "revisi_gt_30nov"
                     / "angka_revisi.json", encoding="utf-8"))
sis = {r[1]: r[3] for r in ang["tabel52"]}
rek = openpyxl.load_workbook(ROOT / "data" / "output" / "gt_gabungan_rapi_90sampel.xlsx", data_only=True)
for ws in rek:
    rows = list(ws.iter_rows(values_only=True))
    for h, r in enumerate(rows):
        if "System_m" in r:
            kol = {str(c): j for j, c in enumerate(r) if c is not None}
            hasil["kolom_rekap"] = list(kol)
            for b in rows[h + 1:]:
                try:
                    kunci = f'{int("".join(ch for ch in str(b[kol["Rekaman"]]) if ch.isdigit())):02d}-{int(b[kol["Frame_id"]])}'
                    sis.setdefault(kunci, float(b[kol["System_m"]]))
                except (KeyError, TypeError, ValueError):
                    pass
            break
ada = [i for i in p2 if peta[i] in sis]
hasil["sistem_tersedia"] = len(ada)
for nama, sel in [("p1_semua", [i for i in ada if p1[i] is not None]),
                  ("p2_semua", [i for i in ada if p2[i] is not None]),
                  ("p1_sampel_sama", [i for i in ada if i in dua]),
                  ("p2_sampel_sama", [i for i in ada if i in dua])]:
    g = p1 if nama.startswith("p1") else p2
    hasil["sistem_" + nama] = metrik(np.array([sis[peta[i]] for i in sel]), np.array([g[i] for i in sel]))

OUT.mkdir(parents=True, exist_ok=True)
json.dump(hasil, open(OUT / "pembaca_kedua.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(hasil, indent=1, ensure_ascii=False))
