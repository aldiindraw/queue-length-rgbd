"""Entry point pipeline YOLO + RGBD untuk estimasi panjang antrean.

Menjalankan seluruh rekaman (atau sebagian, lewat --max-frames), menyimpan:
  - CSV hasil per frame           -> data/output/queue_length_yolo.csv
  - Video visualisasi (opsional)  -> data/preview/yolo_output/hasil.mp4
  - PNG sampel tiap N frame       -> data/preview/yolo_output/frame_XXXXX.png

Contoh:
    # uji cepat 500 frame + video
    ../.venv/Scripts/python.exe main_yolo.py --max-frames 500

    # seluruh rekaman, tanpa video (lebih cepat)
    ../.venv/Scripts/python.exe main_yolo.py --no-video
"""
import argparse
import time
from pathlib import Path

import cv2

from src.pipeline_yolo import RGBDepthYoloPipeline
from config import DATA_PREVIEW, DATA_RAW, OUTPUT_CSV

OUT_DIR = DATA_PREVIEW / "yolo_output"


def parse_args():
    p = argparse.ArgumentParser(description="Pipeline YOLO + RGBD - panjang antrean")
    p.add_argument("--rekaman", type=str, default=None,
                   help="nama file .db3 di folder data/ (default: Rekaman_06.db3). "
                        "HANYA aman untuk rekaman satu sesi dgn kalibrasi yang ada "
                        "(06-09); rekaman sesi lain perlu kalibrasi ulang dulu.")
    p.add_argument("--max-frames", type=int, default=None,
                   help="batasi jumlah frame (default: seluruh rekaman)")
    p.add_argument("--no-video", action="store_true", help="jangan tulis video mp4")
    p.add_argument("--png-every", type=int, default=500,
                   help="simpan PNG tiap N frame TERKUNCI dan tiap N frame "
                        "MENGALIR (masing-masing dihitung terpisah; 0 = tidak simpan)")
    p.add_argument("--checkpoint-every", type=int, default=500,
                   help="tulis ulang CSV tiap N frame (0 = hanya di akhir)")
    p.add_argument("--far-crop", action="store_true",
                   help="UJI COBA: deteksi tambahan pada region jauh yang di-crop "
                        "& diperbesar (lihat YOLO_FAR_CROP_* di config.py). "
                        "Nonaktif default; keluaran otomatis diberi akhiran _v2 "
                        "supaya tidak menimpa hasil resmi.")
    p.add_argument("--low-conf-far", action="store_true",
                   help="UJI COBA: deteksi tambahan berkeyakinan rendah yang HANYA "
                        "diterima di zona jauh (>= FAR_ZONE_MIN_M). Nonaktif "
                        "default; keluaran diberi akhiran _v3.")
    return p.parse_args()


def main():
    args = parse_args()

    if args.rekaman:
        db3_path = DATA_RAW.parent / args.rekaman
        kode = db3_path.stem.replace("Rekaman_", "")   # mis. "Rekaman_07" -> "07"
    else:
        db3_path = DATA_RAW
        kode = None
    if kode and args.far_crop:
        akhiran = f"{kode}_v2"
    elif kode and args.low_conf_far:
        akhiran = f"{kode}_v3"
    else:
        akhiran = kode or ""
    out_csv = OUTPUT_CSV if not akhiran else OUTPUT_CSV.parent / f"queue_length_{akhiran}.csv"
    out_dir = OUT_DIR if kode is None else DATA_PREVIEW / f"yolo_output_{akhiran or kode}"
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = RGBDepthYoloPipeline(db3_path=db3_path, far_crop=args.far_crop,
                                lowconf_far=args.low_conf_far)
    writer = None
    n_locked = 0          # jumlah frame TERKUNCI (ada estimasi)
    n_flow = 0            # jumlah frame MENGALIR (tanpa estimasi)
    n_png_lock = 0
    n_png_flow = 0
    t0 = time.time()

    print("=" * 62)
    print("Pipeline YOLO + RGBD - estimasi panjang antrean")
    print(f"  rekaman     : {db3_path.name}")
    print(f"  batas frame : {args.max_frames or 'seluruh rekaman'}")
    print(f"  video       : {'tidak' if args.no_video else 'ya'}")
    print("=" * 62)

    try:
        for i, (ts, rgb, depth) in enumerate(pipe.reader.iter_synced()):
            if args.max_frames is not None and i >= args.max_frames:
                break

            res = pipe.process_frame(i, ts, rgb, depth)
            terkunci = res.queue_length_m is not None
            if terkunci:
                n_locked += 1
            else:
                n_flow += 1

            # PNG diambil dari KEDUA kategori, masing-masing dihitung terpisah,
            # supaya sampel selalu mewakili frame terkunci (cek pengukuran benar)
            # DAN frame mengalir (cek sistem benar tidak mengukur saat mengalir).
            # Modulo dibandingkan dengan 0 memakai (n-1): dengan pembanding 1,
            # "--png-every 1" tidak pernah cocok (x % 1 selalu 0) sehingga tidak
            # ada PNG yang tersimpan sama sekali.
            simpan_png = False
            if args.png_every:
                if terkunci and (n_locked - 1) % args.png_every == 0:
                    simpan_png, prefix = True, "lock"
                elif (not terkunci) and (n_flow - 1) % args.png_every == 0:
                    simpan_png, prefix = True, "flow"

            if (not args.no_video) or simpan_png:
                vis = pipe.visualize(rgb, res)
                if not args.no_video:
                    if writer is None:
                        h, w = vis.shape[:2]
                        writer = cv2.VideoWriter(
                            str(out_dir / "hasil.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
                    writer.write(vis)
                if simpan_png:
                    cv2.imwrite(str(out_dir / f"{prefix}_{i:05d}.png"), vis)
                    if prefix == "lock":
                        n_png_lock += 1
                    else:
                        n_png_flow += 1

            if i % 100 == 0:
                el = time.time() - t0
                fps = (i + 1) / el if el > 0 else 0
                panjang = (f"{res.queue_length_m:.1f} m"
                           if res.queue_length_m is not None else "-")
                print(f"  frame {i:6d} | {fps:5.1f} fps | terkunci: {n_locked:5d} "
                      f"| panjang: {panjang}")

            if args.checkpoint_every and (i + 1) % args.checkpoint_every == 0:
                pipe.save_results_csv(out_csv)

    except KeyboardInterrupt:
        print("\nDihentikan pengguna - menyimpan hasil sementara...")
    finally:
        if writer is not None:
            writer.release()

    csv_path = pipe.save_results_csv(out_csv)
    total = len(pipe.results)
    elapsed = time.time() - t0

    print("=" * 62)
    print(f"Selesai. {total} frame dalam {elapsed/60:.1f} menit "
          f"({total/elapsed:.1f} fps rata-rata)")
    print(f"  terkunci (diukur) : {n_locked} ({n_locked/max(total,1)*100:.1f}%)")
    print(f"  mengalir          : {n_flow} ({n_flow/max(total,1)*100:.1f}%)")
    print(f"  CSV   : {csv_path}")
    if args.png_every:
        print(f"  PNG   : {OUT_DIR}  (lock_*: {n_png_lock}, flow_*: {n_png_flow})")
    if not args.no_video:
        print(f"  Video : {OUT_DIR / 'hasil.mp4'}")
    print("=" * 62)


if __name__ == "__main__":
    main()
