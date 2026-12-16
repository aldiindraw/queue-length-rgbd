"""Pipeline YOLO + RGBD untuk estimasi panjang antrean (arahan pembimbing).

Alur:
  Fase 1  ground_plane   : RANSAC bidang jalan dari depth (RGBD) -> filter lajur
  Fase 2  yolo_detector  : YOLO (pretrained) mengotak & melacak semua kendaraan
  Fase 3  queue_yolo      : deteksi berhenti + jarak GEOMETRIS -> panjang antrean
                            DIKUNCI saat mayoritas kendaraan lajur berhenti.

Jarak dihitung dengan menembakkan titik roda (piksel RGB dari kotak YOLO) ke
bidang jalan 3D hasil RANSAC dari depth (ray-plane intersection) -- di sinilah
RGB dan Depth benar-benar dipadukan. Nilai depth MENTAH di piksel jauh tidak
dibaca (D435i jenuh ~13 m). Marka lakban hanya dipakai untuk VALIDASI, bukan
sebagai sumber jarak, supaya sistem tetap portabel di lokasi tanpa marka fisik.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import cv2

from src.reader import Db3Reader
from src.alignment import DepthAligner
from src.vehicle_mask import VehicleMaskDetector
from src.yolo_detector import YoloVehicleDetector
from src.queue_yolo import QueueYoloEstimator, QueueYoloResult
from src.road_direction import arah_dari_gerak_kendaraan, arah_dari_sumbu_optik
from config import (
    OUTPUT_CSV, LAKBAN_MAX_M, ROAD_POLYGON, GROUND_PLANE_SOURCE,
    ROAD_DIR_SOURCE, ROAD_DIR_CALIB_FRAMES, DATA_RAW, CALIBRASI_MULAI_FRAME,
)


@dataclass
class YoloFrameResult:
    frame_id: int
    timestamp_ns: int
    queue_length_m: Optional[float]     # jarak geometris terkoreksi; None bila mengalir
    s_raw_m: Optional[float]            # jarak geometris mentah, sebelum koreksi
    lakban_m: Optional[float]           # pembanding: lookup lakban (BUKAN hasil utama)
    tervalidasi: bool                   # True bila <=20 m DAN kotak tidak terpotong
    berisiko_oklusi: bool               # kotak kendaraan terjauh diduga terpotong
    is_stopped_state: bool
    end_pixel: Optional[tuple]
    n_lane: int
    n_stopped: int


class RGBDepthYoloPipeline:
    def __init__(self, db3_path: Path = DATA_RAW, far_crop: bool = False,
                 lowconf_far: bool = False):
        # Kalibrasi (ROI, garis henti, lakban, dst) diukur dari sesi Rekaman_06.
        # Rekaman lain HANYA aman dipakai dengan kalibrasi ini bila kamera tidak
        # berpindah antar rekaman -- berlaku untuk 06-09 (satu sesi berurutan
        # 8 Juli), TIDAK untuk 01/02/05 (sesi lain, 29 Juni -- perlu verifikasi/
        # kalibrasi ulang dulu bila mau dipakai).
        self.db3_path = db3_path
        self.reader = Db3Reader(path=db3_path)
        self.aligner = DepthAligner()
        self.detector = YoloVehicleDetector(far_crop=far_crop, lowconf_far=lowconf_far)
        self.extent: Optional[QueueYoloEstimator] = None
        self.results: List[YoloFrameResult] = []
        self._last_boxes = []
        self._last_result: Optional[QueueYoloResult] = None
        self._iso_lakban = None          # garis jarak-sama, dihitung sekali

    def _calibrate(self, depth_aligned_m: np.ndarray, frame_id: int = 0) -> bool:
        """Kalibrasi sekali di awal: bidang jalan + arah jalan.

        Return True bila kalibrasi masuk akal (tinggi kamera 1,5-5 m) dan
        dipakai; False bila TIDAK (frame ini dilewati, dicoba lagi di frame
        berikutnya).

        KENAPA ADA CEK KEWAJARAN: kalibrasi cuma pakai SATU frame (yang
        pertama kali diproses). Bila frame itu kebetulan bermasalah (mis. ada
        objek dekat menutupi region fit sesaat di awal rekaman), RANSAC bisa
        menangkap bidang yang salah sama sekali. Terbukti nyata pada
        Rekaman_09: frame 0-30 menghasilkan tinggi ~0,9-1,0 m (salah, bidang
        entah apa), padahal frame 60+ menghasilkan ~2,7 m (benar, sesuai
        rekaman lain di sesi yang sama). Tanpa cek ini, seluruh rekaman
        memakai skala yang salah 2,8x dan TIDAK ADA satu kendaraan pun yang
        lolos saringan lajur (n_lane=0 sepanjang rekaman).

        CALIBRASI_MULAI_FRAME (config.py): untuk rekaman tertentu, cek
        kewajaran longgar (1,5-5 m) tidak cukup -- bidang salah & benar
        bisa SAMA-SAMA lolos cek itu (lihat Rekaman_04, 2026-08-12), dan
        yang pertama ditemukan kebetulan salah. Override ini melompati
        pencarian sampai frame yang sudah diverifikasi manual benar.
        """
        mulai = CALIBRASI_MULAI_FRAME.get(self.db3_path.stem, 0)
        if frame_id < mulai:
            return False
        md = VehicleMaskDetector.calibrate(depth_aligned_m)
        p = md.plane
        if not (1.5 <= p.camera_height_m <= 5.0):
            print(f"  [Bidang jalan] tinggi={p.camera_height_m:.2f} m -- TIDAK MASUK AKAL, "
                  f"coba frame berikutnya...")
            return False
        print(f"  [Bidang jalan] sumber={GROUND_PLANE_SOURCE}, tinggi={p.camera_height_m:.2f} m, "
              f"pitch={p.pitch_deg:.1f} deg, inlier={p.inlier_ratio*100:.0f}%")
        print(f"  [YOLO] model di device: {self.detector.device}")

        road_dir = None
        if ROAD_DIR_SOURCE == "gerak":
            print(f"  [Arah jalan] kalibrasi dari gerak kendaraan "
                  f"({ROAD_DIR_CALIB_FRAMES} frame)...")
            # Detektor & pembaca TERPISAH supaya keadaan tracker lintasan utama
            # tidak tercemar oleh pra-lintasan kalibrasi ini. HARUS pakai
            # db3_path rekaman yang SEDANG diproses -- Db3Reader() tanpa
            # argumen selalu default ke Rekaman_06 (DATA_RAW), yang salah bila
            # sedang memproses rekaman lain.
            road_dir = arah_dari_gerak_kendaraan(
                p, Db3Reader(path=self.db3_path), YoloVehicleDetector())
            if road_dir is None:
                print("  [Arah jalan] gerak kendaraan tidak cukup -> pakai sumbu optik.")
            else:
                lama = arah_dari_sumbu_optik(p)
                beda = np.degrees(np.arccos(np.clip(lama @ road_dir, -1, 1)))
                print(f"  [Arah jalan] selisih terhadap sumbu optik: {beda:.1f} deg")

        self.extent = QueueYoloEstimator(p, road_dir=road_dir)
        return True

    def process_frame(self, frame_id, timestamp_ns, rgb, depth) -> YoloFrameResult:
        depth_m = self.aligner.align(depth).astype(np.float32) / 1000.0
        if self.extent is None:
            if not self._calibrate(depth_m, frame_id):
                # Kalibrasi gagal (tinggi kamera tidak masuk akal) -- lewati
                # frame ini apa adanya, coba kalibrasi lagi di frame berikutnya.
                out = YoloFrameResult(
                    frame_id=frame_id, timestamp_ns=timestamp_ns,
                    queue_length_m=None, s_raw_m=None, lakban_m=None,
                    tervalidasi=False, berisiko_oklusi=False,
                    is_stopped_state=False, end_pixel=None, n_lane=0, n_stopped=0,
                )
                self.results.append(out)
                return out

        boxes = self.detector.track(rgb)
        self._last_boxes = boxes
        res = self.extent.update(boxes, timestamp_ns)
        self._last_result = res

        out = YoloFrameResult(
            frame_id=frame_id, timestamp_ns=timestamp_ns,
            queue_length_m=res.queue_length_m, s_raw_m=res.s_raw_m,
            lakban_m=res.lakban_m, tervalidasi=res.tervalidasi,
            berisiko_oklusi=res.berisiko_oklusi,
            is_stopped_state=res.is_stopped_state, end_pixel=res.end_pixel,
            n_lane=res.n_lane, n_stopped=res.n_stopped,
        )
        self.results.append(out)
        return out

    def visualize(self, rgb, result: YoloFrameResult) -> np.ndarray:
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        # kotak semua kendaraan (hijau) + titik roda
        for b in self._last_boxes:
            cv2.rectangle(vis, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 200, 0), 1)
        # polygon ROI jalan/lajur
        roi_poly = np.array(ROAD_POLYGON, np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [roi_poly], True, (0, 0, 255), 2)
        # Batas jangkauan lakban sebagai garis JARAK-SAMA sungguhan (mengikuti
        # perspektif jalan), bukan garis mendatar di satu baris piksel.
        if self._iso_lakban is None and self.extent is not None:
            h, w = vis.shape[:2]
            self._iso_lakban = np.array(
                self.extent.garis_iso_jarak(LAKBAN_MAX_M, w, h), np.int32)
        if self._iso_lakban is not None and len(self._iso_lakban) > 1:
            cv2.polylines(vis, [self._iso_lakban.reshape((-1, 1, 2))], False,
                          (0, 165, 255), 2)
            x, y = self._iso_lakban[0]
            cv2.putText(vis, f"{LAKBAN_MAX_M:.0f} m", (int(x) + 4, int(y) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

        # Titik END + panjang (hanya saat status berhenti).
        #
        # Bila jaraknya MELEBIHI batas validasi (20 m), titik digambar DIPOTONG
        # di garis batas itu, bukan di posisi sebenarnya yang berada di luar
        # jangkauan penggaris lakban. Angka yang dilaporkan TETAP nilai asli
        # hasil hitungan sistem (mis. 38,8 m) -- yang dibatasi hanya
        # penggambarannya, karena di luar 20 m tidak ada acuan fisik sehingga
        # posisi titik tidak dapat diperiksa kebenarannya secara visual.
        # Perhitungan & isi CSV tidak tersentuh sama sekali.
        if result.end_pixel is not None:
            ex, ey = result.end_pixel
            di_luar = (result.s_raw_m is not None and result.s_raw_m > LAKBAN_MAX_M)
            if di_luar and self._iso_lakban is not None and len(self._iso_lakban) > 1:
                # Ambil titik pada kontur 20 m yang sekolom piksel dgn posisi asli.
                idx = int(np.argmin(np.abs(self._iso_lakban[:, 0] - ex)))
                ex, ey = int(self._iso_lakban[idx][0]), int(self._iso_lakban[idx][1])
            cv2.circle(vis, (ex, ey), 9, (255, 0, 0), -1)
            cv2.circle(vis, (ex, ey), 11, (255, 255, 255), 2)
            teks = "END (dipotong 20 m)" if di_luar else "END"
            cv2.putText(vis, teks, (ex + 14, ey), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 0, 0), 2)

        state = "BERHENTI (ukur)" if result.is_stopped_state else "mengalir"
        if result.queue_length_m is not None:
            lbl = f"{result.queue_length_m:.1f} m"
            if result.berisiko_oklusi:
                lbl += " (kotak terpotong, tak dipakai validasi)"
            elif not result.tervalidasi:
                lbl += f" (>{LAKBAN_MAX_M:.0f} m, belum tervalidasi)"
        else:
            lbl = "-"
        # Hijau bila terjangkau lakban, kuning bila di luar jangkauan validasi.
        warna = (0, 255, 0) if result.tervalidasi else (0, 220, 255)
        cv2.rectangle(vis, (5, 5), (430, 78), (0, 0, 0), -1)
        cv2.putText(vis, f"Frame {result.frame_id} | {state}", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(vis, f"Panjang antrean: {lbl}", (12, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, warna, 2)
        cv2.putText(vis, f"lajur: {result.n_lane}  berhenti: {result.n_stopped}", (12, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        return vis

    def save_results_csv(self, path: Path = OUTPUT_CSV):
        # Sisipkan akhiran "_yolo" hanya bila path yang diberikan adalah default
        # (belum diberi nama file lengkap sendiri) -- supaya path kustom seperti
        # queue_length_yolo_07.csv tidak berubah jadi queue_length_yolo_07_yolo.csv.
        if "_yolo" not in path.stem:
            path = Path(str(path).replace(".csv", "_yolo.csv"))
        path.parent.mkdir(parents=True, exist_ok=True)

        def fmt(v):
            return f"{v:.3f}" if v is not None else ""

        with open(path, "w") as f:
            f.write("frame_id,timestamp_ns,queue_length_m,s_raw_m,lakban_m,"
                    "tervalidasi,berisiko_oklusi,is_stopped,n_lane,n_stopped,"
                    "end_x,end_y\n")
            for r in self.results:
                ex = r.end_pixel[0] if r.end_pixel else ""
                ey = r.end_pixel[1] if r.end_pixel else ""
                f.write(f"{r.frame_id},{r.timestamp_ns},{fmt(r.queue_length_m)},"
                        f"{fmt(r.s_raw_m)},{fmt(r.lakban_m)},{int(r.tervalidasi)},"
                        f"{int(r.berisiko_oklusi)},{int(r.is_stopped_state)},"
                        f"{r.n_lane},{r.n_stopped},{ex},{ey}\n")
        print(f"Hasil disimpan ke: {path}")
        return path

    def save_checkpoint(self, path: Path = OUTPUT_CSV, every_n: int = 500):
        """Simpan CSV tiap N frame supaya run panjang aman bila dihentikan."""
        if len(self.results) > 0 and len(self.results) % every_n == 0:
            self.save_results_csv(path)
