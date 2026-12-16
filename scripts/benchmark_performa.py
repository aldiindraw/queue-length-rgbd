"""Ukur beban komputasi & pemakaian sumber daya pipeline YOLO.

Mengisi dua sub-bab naskah yang sampai sekarang belum punya data terukur:
"Analisis Beban Komputasi" (ms/frame, FPS) dan "Analisis Sumber Daya Perangkat
Keras" (CPU/RAM/GPU) -- lihat Bab III `Laporan_Tesis_Template_UGM.tex`.

SENGAJA TIDAK lewat `main_yolo.py`: skrip ini menjalankan pipeline yang sama
persis (`RGBDepthYoloPipeline.process_frame`) tapi MEMBUANG hasil antreannya,
supaya `queue_length_0X_yolo.csv` resmi tidak mungkin tertimpa. Yang diukur
kecepatan & beban, bukan panjang antrean -- hasil antreannya sudah ada.

Video & PNG juga tidak ditulis, karena keduanya I/O disk yang TIDAK termasuk
definisi "waktu pemrosesan pipeline" di Bab III (deteksi, pelacakan,
ray-plane intersection, logika antrean). Log lama yang pernah ada (11-21 fps)
ikut menghitung penulisan video, jadi tidak sebanding dengan angka di sini.

Dua kelompok angka dilaporkan, sengaja dipisah karena artinya beda:
  - FPS end-to-end : seluruh frame TERMASUK pemuatan model & kalibrasi awal
                     -> throughput nyata "dari awal sampai selesai"
  - ms/frame p50/p95 : dihitung SETELAH `--warmup` frame pertama dibuang
                     -> latensi kondisi mapan, tidak terganggu kalibrasi yang
                        cuma terjadi sekali di awal

Contoh:
    # uji cepat dulu (1 rekaman, 300 frame)
    ../.venv/Scripts/python.exe scripts/benchmark_performa.py --rekaman 06 --max-frames 300

    # resmi: seluruh 8 rekaman, seluruh frame
    ../.venv/Scripts/python.exe scripts/benchmark_performa.py
"""
import argparse
import csv
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline_yolo import RGBDepthYoloPipeline
from config import DATA_OUTPUT, DATA_RAW

REKAMAN = ["02", "03", "04", "05", "06", "07", "08", "09"]   # 01 dikeluarkan permanen
OUT_CSV = DATA_OUTPUT / "benchmark_performa.csv"


class PemantauSumberDaya(threading.Thread):
    """Sampel CPU/RAM/GPU di thread terpisah selagi pipeline berjalan.

    Dipisah ke thread supaya pengambilan sampel tidak menyisip ke dalam
    pengukuran waktu per-frame (kalau dipanggil di dalam loop, biaya baca
    psutil/pynvml ikut terhitung sebagai "waktu pemrosesan").
    """

    def __init__(self, interval_s=2.0):
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self.berhenti = threading.Event()
        self.cpu_persen = []       # CPU proses, boleh >100% (multi-core)
        self.ram_gb = []           # RSS proses
        self.gpu_persen = []       # utilisasi GPU (pynvml)
        self.vram_gb = []          # VRAM terpakai SELURUH GPU (spt nvidia-smi)

    def run(self):
        import psutil
        proc = psutil.Process()
        proc.cpu_percent()          # panggilan pertama selalu 0.0, dibuang

        h = None
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            pynvml = None           # GPU tidak terbaca -> kolom GPU dikosongkan

        while not self.berhenti.wait(self.interval_s):
            try:
                self.cpu_persen.append(proc.cpu_percent())
                self.ram_gb.append(proc.memory_info().rss / 1024 ** 3)
                if h is not None:
                    self.gpu_persen.append(
                        pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
                    self.vram_gb.append(
                        pynvml.nvmlDeviceGetMemoryInfo(h).used / 1024 ** 3)
            except Exception:
                pass                # sampel gagal sesekali bukan alasan berhenti

        if h is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def ringkas(self):
        def r(xs, n=2):
            return (round(statistics.mean(xs), n), round(max(xs), n)) if xs else ("", "")
        cpu_avg, cpu_max = r(self.cpu_persen, 1)
        ram_avg, ram_max = r(self.ram_gb, 3)
        gpu_avg, gpu_max = r(self.gpu_persen, 1)
        vram_avg, vram_max = r(self.vram_gb, 3)
        return {
            "n_sampel": len(self.cpu_persen),
            "cpu_avg_persen": cpu_avg, "cpu_max_persen": cpu_max,
            "ram_avg_gb": ram_avg, "ram_max_gb": ram_max,
            "gpu_avg_persen": gpu_avg, "gpu_max_persen": gpu_max,
            "vram_avg_gb": vram_avg, "vram_max_gb": vram_max,
        }


def persentil(xs, p):
    """Persentil ke-p (0-100) dari daftar terurut-bebas, interpolasi linear."""
    if not xs:
        return 0.0
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p / 100.0
    bawah = int(k)
    atas = min(bawah + 1, len(s) - 1)
    return s[bawah] + (s[atas] - s[bawah]) * (k - bawah)


def ukur_satu(kode, max_frames, warmup, interval_s):
    """Jalankan pipeline pada satu rekaman, kembalikan dict metrik."""
    db3 = DATA_RAW.parent / f"Rekaman_{kode}.db3"
    if not db3.exists():
        print(f"  [LEWAT] {db3.name} tidak ada")
        return None

    print(f"\n{'=' * 62}\nRekaman_{kode}  ({db3.stat().st_size / 1024**3:.1f} GB)\n{'=' * 62}")

    import torch
    pakai_cuda = torch.cuda.is_available()
    if pakai_cuda:
        torch.cuda.reset_peak_memory_stats()

    t_muat0 = time.perf_counter()
    pipe = RGBDepthYoloPipeline(db3_path=db3)
    t_muat = time.perf_counter() - t_muat0

    pemantau = PemantauSumberDaya(interval_s)
    pemantau.start()

    t_baca_ms, t_proses_ms = [], []
    n_terkunci = 0
    it = pipe.reader.iter_synced()
    i = 0
    t_mulai = time.perf_counter()
    try:
        while max_frames is None or i < max_frames:
            t0 = time.perf_counter()
            try:
                ts, rgb, depth = next(it)
            except StopIteration:
                break
            t_baca_ms.append((time.perf_counter() - t0) * 1000)

            t1 = time.perf_counter()
            res = pipe.process_frame(i, ts, rgb, depth)
            if pakai_cuda:
                torch.cuda.synchronize()    # pastikan kerja GPU benar-benar selesai
            t_proses_ms.append((time.perf_counter() - t1) * 1000)

            if res.queue_length_m is not None:
                n_terkunci += 1
            i += 1

            if i % 500 == 0:
                el = time.perf_counter() - t_mulai
                print(f"  frame {i:6d} | {i/el:5.1f} fps | "
                      f"proses {statistics.mean(t_proses_ms[-500:]):5.1f} ms")
    except KeyboardInterrupt:
        print("\n  Dihentikan pengguna - memakai data sejauh ini.")
    finally:
        durasi_s = time.perf_counter() - t_mulai
        pemantau.berhenti.set()
        pemantau.join(timeout=5)

    if not t_proses_ms:
        print("  [LEWAT] tidak ada frame terbaca")
        return None

    # Buang frame awal: pemuatan model YOLO + pencarian frame kalibrasi bidang
    # jalan hanya terjadi sekali, kalau ikut dihitung p50/p95 jadi menyesatkan.
    mapan = t_proses_ms[warmup:] if len(t_proses_ms) > warmup else t_proses_ms

    hasil = {
        "rekaman": kode,
        "n_frame": len(t_proses_ms),
        "durasi_menit": round(durasi_s / 60, 2),
        "fps_end_to_end": round(len(t_proses_ms) / durasi_s, 2),
        "muat_model_s": round(t_muat, 2),
        "proses_avg_ms": round(statistics.mean(mapan), 2),
        "proses_p50_ms": round(persentil(mapan, 50), 2),
        "proses_p95_ms": round(persentil(mapan, 95), 2),
        "proses_p99_ms": round(persentil(mapan, 99), 2),
        "fps_proses_p50": round(1000 / persentil(mapan, 50), 2),
        "baca_avg_ms": round(statistics.mean(t_baca_ms[warmup:] or t_baca_ms), 2),
        "n_terkunci": n_terkunci,
        "vram_torch_peak_gb": (round(torch.cuda.max_memory_allocated() / 1024**3, 3)
                               if pakai_cuda else ""),
    }
    hasil.update(pemantau.ringkas())

    print(f"\n  {len(t_proses_ms)} frame / {durasi_s/60:.1f} menit "
          f"-> {hasil['fps_end_to_end']} fps end-to-end")
    print(f"  proses  : rata2 {hasil['proses_avg_ms']} ms | p50 {hasil['proses_p50_ms']} "
          f"ms | p95 {hasil['proses_p95_ms']} ms")
    print(f"  baca db3: rata2 {hasil['baca_avg_ms']} ms")
    print(f"  CPU {hasil['cpu_avg_persen']}% (maks {hasil['cpu_max_persen']}%) | "
          f"RAM {hasil['ram_avg_gb']} GB (maks {hasil['ram_max_gb']} GB)")
    print(f"  GPU {hasil['gpu_avg_persen']}% (maks {hasil['gpu_max_persen']}%) | "
          f"VRAM {hasil['vram_avg_gb']} GB (maks {hasil['vram_max_gb']} GB "
          f"dari 4 GB) | torch peak {hasil['vram_torch_peak_gb']} GB")
    return hasil


def tulis_csv(baris):
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0].keys()))
        w.writeheader()
        w.writerows(baris)
    print(f"\nDisimpan: {OUT_CSV}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rekaman", nargs="*", default=REKAMAN,
                   help=f"kode rekaman (default: semua {len(REKAMAN)})")
    p.add_argument("--max-frames", type=int, default=None,
                   help="batasi frame per rekaman (default: seluruhnya)")
    p.add_argument("--warmup", type=int, default=100,
                   help="frame awal yang dibuang dari p50/p95 (default: 100)")
    p.add_argument("--interval-sampel", type=float, default=2.0,
                   help="jeda detik antar-sampel CPU/GPU (default: 2,0)")
    args = p.parse_args()

    baris = []
    for kode in args.rekaman:
        h = ukur_satu(kode, args.max_frames, args.warmup, args.interval_sampel)
        if h:
            baris.append(h)
            tulis_csv(baris)    # tulis ulang tiap rekaman: kalau putus di
                                # tengah, hasil sebelumnya tidak ikut hilang

    if not baris:
        print("Tidak ada rekaman yang terukur.")
        return

    print(f"\n{'=' * 62}\nRINGKASAN {len(baris)} REKAMAN\n{'=' * 62}")
    print(f"{'rek':>4} {'frame':>7} {'fps_e2e':>8} {'p50_ms':>8} {'p95_ms':>8} "
          f"{'CPU%':>6} {'RAM_GB':>7} {'GPU%':>6} {'VRAM_GB':>8}")
    for b in baris:
        print(f"{b['rekaman']:>4} {b['n_frame']:>7} {b['fps_end_to_end']:>8} "
              f"{b['proses_p50_ms']:>8} {b['proses_p95_ms']:>8} "
              f"{b['cpu_avg_persen']:>6} {b['ram_avg_gb']:>7} "
              f"{b['gpu_avg_persen']:>6} {b['vram_avg_gb']:>8}")

    def rata(k):
        xs = [b[k] for b in baris if b[k] != ""]
        return round(statistics.mean(xs), 2) if xs else "-"

    print("-" * 62)
    print(f"Rata-rata: {rata('fps_end_to_end')} fps | p50 {rata('proses_p50_ms')} ms "
          f"| p95 {rata('proses_p95_ms')} ms")
    print(f"           CPU {rata('cpu_avg_persen')}% | RAM {rata('ram_avg_gb')} GB "
          f"| GPU {rata('gpu_avg_persen')}% | VRAM {rata('vram_avg_gb')} GB")


if __name__ == "__main__":
    main()
