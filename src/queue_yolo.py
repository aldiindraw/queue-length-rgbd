"""Panjang antrean dari kotak YOLO terlacak + deteksi berhenti + jarak GEOMETRIS.

Alur (sesuai arahan pembimbing -- integrasi RGB + Depth):
  1. YOLO mengotak & melacak SEMUA kendaraan yang melintas (yolo_detector.py).
  2. Tiap kendaraan: titik roda = tengah-bawah kotak -> proyeksi ke bidang jalan
     (RANSAC dari depth/RGBD) -> saring hanya yang di dalam LAJUR.
  3. Lacak pergerakan tiap ID antar-frame di BIDANG JALAN -> hitung kecepatan
     dalam METER/DETIK -> tandai "berhenti" bila diam beberapa saat.
  4. Saat MAYORITAS kendaraan lajur berhenti (lampu merah) -> KUNCI & ukur:
     panjang antrean = jarak ke kendaraan berhenti TERJAUH.
  5. JARAK = ray_plane_intersection (RGB memberi posisi piksel, Depth memberi
     bidang jalan) -> jarak sepanjang jalan, lalu dikoreksi linear.
     TIDAK membaca nilai depth mentah di piksel jauh (depth D435i jenuh ~13 m
     dan tidak dapat dibalik). Lihat README bagian "Temuan Penting".

Konvensi jarak: METER DARI KAMERA sepanjang arah jalan -- sama dengan cara
ground truth lakban dibaca peneliti ("lakban pertama = 2 m dari kamera"),
sehingga estimasi dan GT langsung sebanding.
"""
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

import cv2

from src.ground_plane import GroundPlane, ray_plane_intersection
from src.yolo_detector import TrackedBox
from config import (
    RGB_FX, RGB_FY, RGB_CX, RGB_CY, STOP_LINE_PIXEL,
    YOLO_LANE_HALF_WIDTH_M, LAKBAN_CALIB_YM, LAKBAN_MAX_M,
    STOP_SPEED_MPS, STOP_MIN_TIME_S, TRACK_PURGE_S, QUEUE_STOPPED_FRACTION,
    DIST_CALIB_SCALE, DIST_CALIB_OFFSET, ROAD_POLYGON, OKLUSI_MIN_TUMPANG_X,
    MAX_JARAK_UKUR_M, YOLO_CONF, FAR_ZONE_MIN_M,
)


class LakbanCalibrator:
    """Penggaris lakban: baris piksel (y) -> meter (interpolasi).

    CATATAN: kelas ini BUKAN sumber jarak utama. Nilainya dihitung hanya sebagai
    KOLOM PEMBANDING di CSV supaya kedua pendekatan bisa disandingkan di naskah.

    KENAPA TIDAK BOLEH JADI SUMBER UTAMA: tabel ini hanya tahu baris piksel (y),
    buta terhadap posisi menyamping (x). Tabel itu sah HANYA untuk titik yang
    persis di garis lakban (tepi trotoar kiri). Kendaraan berada di JALAN --
    lebih ke tengah -- dan karena kamera menyerong, baris piksel yang sama di x
    yang berbeda mewakili jarak sungguhan yang jauh berbeda: terukur 13,0-31,4 m
    dalam SATU baris piksel pada rekaman ini. Bukti kasus: frame 3752, titik END
    tampak sejajar marka 17-18 m secara visual, padahal jarak Euclidean 3D
    independen = 28,29 m (sesuai hitungan geometris 28,2 m).

    Tidak ada ekstrapolasi di atas 20 m: memperpanjang tren tabel yang sudah
    keliru arah hanya memperbesar kesalahannya. Di atas marka terjauh nilainya
    dipotong ke m_far (perilaku bawaan np.interp).
    """

    def __init__(self, pairs=LAKBAN_CALIB_YM):
        p = sorted(pairs, key=lambda z: z[0])       # urut pixel_y menaik (jauh->dekat)
        self.ys = np.array([z[0] for z in p], float)
        self.ms = np.array([z[1] for z in p], float)
        self.y_far = float(self.ys[0])              # pixel_y lakban terjauh (20 m)
        self.m_far = float(self.ms[0])

    def meter(self, pixel_y: float) -> float:
        """Konversi baris piksel -> meter. Di atas lakban-20 dipotong ke m_far."""
        return float(np.interp(pixel_y, self.ys, self.ms))

    def is_out_of_range(self, pixel_y: float) -> bool:
        """True bila titik lebih jauh dari marka lakban terakhir (20 m)."""
        return pixel_y < self.y_far


@dataclass
class QueueYoloResult:
    queue_length_m: Optional[float]     # HASIL UTAMA: jarak geometris terkoreksi (m)
    s_raw_m: Optional[float]            # jarak geometris mentah, sebelum koreksi (m)
    lakban_m: Optional[float]           # pembanding: hasil lookup lakban (m)
    tervalidasi: bool                   # True bila <=20 m DAN kotak tidak berisiko
                                        # terpotong. Di luar itu angka TETAP
                                        # dihitung, tapi tak boleh diklaim akurat.
    berisiko_oklusi: bool               # True bila kotak kendaraan terjauh diduga
                                        # terpotong kendaraan lain -> jarak membengkak
    is_stopped_state: bool              # True bila mayoritas kendaraan lajur berhenti
    end_pixel: Optional[Tuple[int, int]]
    n_lane: int                         # jumlah kendaraan di lajur
    n_stopped: int                      # jumlah yang berstatus berhenti


class QueueYoloEstimator:
    """Estimasi panjang antrean dari kotak YOLO terlacak."""

    def __init__(self, plane: GroundPlane, road_dir: Optional[np.ndarray] = None):
        self.plane = plane
        n, d = plane.normal, plane.d
        self.stop_ground = ray_plane_intersection(
            STOP_LINE_PIXEL, RGB_FX, RGB_FY, RGB_CX, RGB_CY, n, d)
        # Kaki kamera di bidang jalan (proyeksi tegak lurus origin ke bidang).
        # Ini titik nol untuk konvensi "meter DARI KAMERA", sama dengan acuan
        # ground truth lakban yang dibaca peneliti.
        self.camera_foot = -d * n

        # Arah jalan: diberikan pemanggil (hasil kalibrasi dari gerak kendaraan,
        # lihat src/road_direction.py). Bila tidak diberikan, mundur ke proyeksi
        # sumbu optik kamera -- cara lama yang hanya benar bila kamera menghadap
        # lurus menyusuri jalan, dan terbukti meleset ~24 deg pada rekaman ini.
        if road_dir is not None:
            self.road_dir = np.asarray(road_dir, float) / np.linalg.norm(road_dir)
        else:
            z_axis = np.array([0.0, 0.0, 1.0])
            u = z_axis - (z_axis @ n) * n
            self.road_dir = u / np.linalg.norm(u)

        # Polygon ROI jalan/lajur dalam koordinat piksel RGB. Hanya kendaraan
        # yang titik rodanya jatuh di dalam polygon yang dianggap kandidat antrean.
        self._roi_poly = np.array(ROAD_POLYGON, np.int32).reshape((-1, 1, 2))

        self.cal = LakbanCalibrator()

        # Riwayat (waktu_detik, titik_di_jalan) per track-id sepanjang jendela
        # STOP_MIN_TIME_S. Kecepatan diukur atas jendela ini, bukan antar dua
        # frame berurutan -- lihat penjelasan STOP_MIN_TIME_S di config.py.
        self._hist: Dict[int, Deque[Tuple[float, np.ndarray]]] = {}
        # Kapan terakhir tiap track terlihat, untuk pembersihan bertoleransi.
        self._last_seen: Dict[int, float] = {}

    def _ground_point(self, px) -> np.ndarray:
        """Proyeksikan titik piksel (roda) ke bidang jalan."""
        return ray_plane_intersection(
            px, RGB_FX, RGB_FY, RGB_CX, RGB_CY, self.plane.normal, self.plane.d)

    def _in_roi(self, px) -> bool:
        """Cek apakah titik piksel (x, y) berada dalam polygon ROI jalan."""
        return cv2.pointPolygonTest(self._roi_poly, (float(px[0]), float(px[1])), False) >= 0

    @staticmethod
    def _kecepatan(hist) -> Optional[float]:
        """Kecepatan (m/detik) sebuah track atas seluruh jendela riwayatnya.

        Dibandingkan RERATA posisi paruh-awal dengan RERATA posisi paruh-akhir,
        bukan sekadar titik pertama vs terakhir: merata-ratakan menekan derau
        proyeksi yang di kejauhan bisa mencapai puluhan sentimeter per frame.

        Mengembalikan None bila riwayat belum mencakup satu jendela penuh --
        pemanggil harus memperlakukannya sebagai "belum dapat disimpulkan",
        bukan sebagai "bergerak".
        """
        if len(hist) < 4:
            return None
        rentang = hist[-1][0] - hist[0][0]
        if rentang < STOP_MIN_TIME_S:
            return None

        titik = list(hist)
        tengah = len(titik) // 2
        awal, akhir = titik[:tengah], titik[tengah:]
        t0 = float(np.mean([t for t, _ in awal]))
        t1 = float(np.mean([t for t, _ in akhir]))
        if t1 - t0 <= 0:
            return None
        G0 = np.mean([G for _, G in awal], axis=0)
        G1 = np.mean([G for _, G in akhir], axis=0)
        return float(np.linalg.norm(G1 - G0) / (t1 - t0))

    def garis_iso_jarak(self, meter: float, lebar: int = 1280, tinggi: int = 720,
                        langkah: int = 8) -> List[Tuple[int, int]]:
        """Titik-titik piksel yang jaraknya TEPAT `meter` dari kamera.

        Dipakai menggambar batas jangkauan lakban. Batas ini TIDAK mendatar:
        pada baris piksel yang sama jaraknya bisa berbeda belasan meter, jadi
        garis mendatar di baris LAKBAN_Y_MAX menyesatkan. Garis ini mengikuti
        perspektif jalan yang sebenarnya.
        """
        def s_di(x, y):
            r = np.array([(x - RGB_CX) / RGB_FX, (y - RGB_CY) / RGB_FY, 1.0])
            den = self.plane.normal @ r
            if abs(den) < 1e-9:
                return None
            t = -self.plane.d / den
            if t <= 0:                      # titik di belakang kamera / atas horizon
                return None
            return float((t * r - self.camera_foot) @ self.road_dir)

        titik = []
        for x in range(0, lebar, langkah):
            lo, hi = 0, tinggi - 1          # jarak MENGECIL saat y membesar
            s_lo, s_hi = s_di(x, lo), s_di(x, hi)
            if s_lo is None or s_hi is None or not (s_hi <= meter <= s_lo):
                continue
            for _ in range(20):             # bagi dua sampai cukup teliti
                mid = (lo + hi) // 2
                s_mid = s_di(x, mid)
                if s_mid is None:
                    break
                if s_mid > meter:
                    lo = mid
                else:
                    hi = mid
                if hi - lo <= 1:
                    break
            titik.append((x, hi))
        return titik

    def _terpotong_oklusi(self, far: TrackedBox, semua: List[TrackedBox]) -> bool:
        """Apakah kotak `far` diduga TERPOTONG oleh kendaraan lain di depannya?

        Murni geometri kotak 2D -- TIDAK memakai depth, karena depth jenuh di
        kejauhan dan akan menandai hampir semua kendaraan jauh secara keliru
        (lihat penjelasan OKLUSI_MIN_TUMPANG_X di config.py).

        Syarat penutup: kendaraan lain yang (a) lebih DEKAT kamera, (b) tumpang
        tindih mendatar cukup besar dengan kotak kandidat, dan (c) beririsan
        tegak dengannya -- artinya benar-benar berada di depan kandidat, bukan
        sekadar bersebelahan.
        """
        lebar = far.x2 - far.x1
        if lebar <= 0:
            return False
        s_far = self._lane_metrics(far.ground_contact)[1]
        for b in semua:
            if b.track_id == far.track_id:
                continue
            if self._lane_metrics(b.ground_contact)[1] >= s_far:
                continue                        # sama jauh / lebih jauh -> bukan penutup
            tumpang_x = min(far.x2, b.x2) - max(far.x1, b.x1)
            if tumpang_x <= 0 or tumpang_x / lebar < OKLUSI_MIN_TUMPANG_X:
                continue
            if b.y1 < far.y2 and b.y2 > far.y1:
                return True
        return False

    def _lane_metrics(self, contact_px) -> Tuple[float, float, float]:
        """Ukur titik roda pada bidang jalan (integrasi RGB + Depth).

        Returns:
            s_stopline : jarak sepanjang jalan dari GARIS HENTI (definisi proposal)
            s_camera   : jarak sepanjang jalan dari KAMERA (konvensi lakban/GT)
            lateral    : jarak menyamping dari sumbu jalan (selalu positif)
        """
        G = self._ground_point(contact_px)
        rel = G - self.stop_ground
        s_stopline = float(rel @ self.road_dir)
        lateral = float(np.linalg.norm(rel - s_stopline * self.road_dir))
        s_camera = float((G - self.camera_foot) @ self.road_dir)
        return s_stopline, s_camera, lateral

    def update(self, boxes: List[TrackedBox], timestamp_ns: int) -> QueueYoloResult:
        """Proses satu frame dan kembalikan status antrean."""
        t_now = timestamp_ns / 1e9

        # 1) Saring hanya kendaraan di dalam ROI polygon + LAJUR (via bidang jalan).
        #    s_camera tiap kotak disimpan supaya tidak dihitung dua kali.
        lane_boxes = []
        s_cam_box: Dict[int, float] = {}
        for b in boxes:
            if not self._in_roi(b.ground_contact):
                continue
            s_stop, s_cam, lat = self._lane_metrics(b.ground_contact)
            # Pengaman zona nyaris-sejajar horizon: di atas MAX_JARAK_UKUR_M
            # angka yang keluar bukan pengukuran lagi melainkan artefak numerik
            # (terukur 1802 m untuk satu deteksi di baris piksel 39). Kotaknya
            # dibuang dari kandidat lajur supaya tidak memenangi pemilihan
            # kendaraan terjauh; pengukuran tetap jalan memakai kendaraan sah.
            # Lihat catatan MAX_JARAK_UKUR_M di config.py untuk bukti & alasan
            # pemilihan nilainya.
            # Kotak berkeyakinan RENDAH (dari lintasan zona jauh, bila diaktifkan)
            # hanya sah di jarak >= FAR_ZONE_MIN_M. Di zona dekat ambang penuh
            # YOLO_CONF tetap berlaku, sehingga area yang selama ini sudah akurat
            # tidak tersentuh. Kotak lintasan normal ber-conf 1.0 (lihat
            # TrackedBox) sehingga syarat ini otomatis terlewati untuk mereka.
            if b.conf < YOLO_CONF and s_cam < FAR_ZONE_MIN_M:
                continue
            if s_stop >= -1.0 and lat <= YOLO_LANE_HALF_WIDTH_M and s_cam <= MAX_JARAK_UKUR_M:
                lane_boxes.append(b)
                s_cam_box[b.track_id] = s_cam

        # 2) Perbarui status gerak/berhenti tiap kendaraan lajur.
        #    Kecepatan diukur dalam METER/DETIK atas jendela STOP_MIN_TIME_S --
        #    seragam untuk kendaraan dekat maupun jauh. Tidak ada lagi ambang
        #    piksel/frame yang nilainya berubah arti menurut jarak.
        stopped_ids = set()
        for b in lane_boxes:
            G = self._ground_point(b.ground_contact)
            hist = self._hist.setdefault(b.track_id, deque())
            hist.append((t_now, G))
            # Sisakan TEPAT satu sampel yang usianya sudah melewati jendela,
            # supaya rentang riwayat benar-benar mencakup STOP_MIN_TIME_S penuh.
            # (Memangkas semua yang lebih tua dari jendela membuat rentang selalu
            # SEDIKIT DI BAWAH jendela, sehingga syarat durasi tak pernah
            # terpenuhi dan tidak ada kendaraan yang pernah dinyatakan berhenti.)
            while len(hist) > 2 and t_now - hist[1][0] >= STOP_MIN_TIME_S:
                hist.popleft()
            self._last_seen[b.track_id] = t_now

            speed = self._kecepatan(hist)
            if speed is not None and speed < STOP_SPEED_MPS:
                stopped_ids.add(b.track_id)

        # Bersihkan track yang sudah lama tidak terlihat. Diberi toleransi
        # TRACK_PURGE_S supaya kotak yang absen sesaat (deteksi meleset satu-dua
        # frame) tidak kehilangan seluruh riwayatnya lalu harus mengulang
        # hitungan diam dari nol -- penyebab status berhenti berkedip-kedip.
        for tid in list(self._last_seen):
            if t_now - self._last_seen[tid] > TRACK_PURGE_S:
                self._hist.pop(tid, None)
                self._last_seen.pop(tid, None)

        n_lane = len(lane_boxes)
        n_stopped = len(stopped_ids)
        is_stopped_state = n_lane > 0 and (n_stopped / n_lane) >= QUEUE_STOPPED_FRACTION

        # 3) Ukur HANYA saat status "antrean berhenti" (kunci).
        if not is_stopped_state or n_stopped == 0:
            return QueueYoloResult(
                queue_length_m=None, s_raw_m=None, lakban_m=None, tervalidasi=False,
                berisiko_oklusi=False,
                is_stopped_state=is_stopped_state, end_pixel=None,
                n_lane=n_lane, n_stopped=n_stopped,
            )

        # Kendaraan berhenti TERJAUH = JARAK sepanjang jalan yang terbesar.
        #
        # JANGAN memakai baris piksel terkecil: baris piksel yang sama TIDAK
        # berarti jarak yang sama. Terukur pada ROAD_POLYGON rekaman ini, dalam
        # satu baris piksel jaraknya berkisar 13,0-31,4 m (rentang 18,4 m), dan
        # 8,9% pasangan piksel melanggar anggapan "makin atas = makin jauh".
        # Memilih dengan piksel membuat ekor antrean jatuh pada kendaraan yang
        # keliru. s_camera sudah dihitung saat penyaringan lajur di atas.
        stopped_boxes = [b for b in lane_boxes if b.track_id in stopped_ids]
        far = max(stopped_boxes, key=lambda b: s_cam_box[b.track_id])
        gx, gy = far.ground_contact

        # JARAK GEOMETRIS (integrasi RGB+Depth): posisi piksel dari RGB/YOLO
        # ditembakkan ke bidang jalan hasil RANSAC dari depth. Tidak membaca
        # nilai depth mentah di piksel jauh -> tidak terpengaruh saturasi.
        s_camera = s_cam_box[far.track_id]
        length = DIST_CALIB_SCALE * s_camera + DIST_CALIB_OFFSET

        # Apakah kotak kendaraan terjauh diduga terpotong kendaraan di depannya?
        # Kalau ya, titik roda (tepi bawah kotak) sebenarnya jatuh di BADAN
        # kendaraan penutup, sehingga jarak membengkak. Angkanya tetap dilaporkan
        # apa adanya -- koreksi otomatis sudah diuji dan gagal -- tetapi frame ini
        # tidak boleh dipakai untuk klaim akurasi.
        berisiko_oklusi = self._terpotong_oklusi(far, boxes)

        # Di luar jangkauan lakban angka TETAP dihitung, tapi ditandai belum
        # tervalidasi -- tidak boleh masuk perhitungan MAE/RMSE/MAPE resmi.
        # Dibandingkan terhadap JARAK, bukan baris piksel, karena alasan yang
        # sama dengan pemilihan kendaraan terjauh di atas.
        tervalidasi = (s_camera <= LAKBAN_MAX_M) and not berisiko_oklusi

        return QueueYoloResult(
            queue_length_m=float(length),
            s_raw_m=float(s_camera),
            lakban_m=float(self.cal.meter(gy)),      # pembanding, bukan hasil utama
            tervalidasi=tervalidasi,
            berisiko_oklusi=berisiko_oklusi,
            is_stopped_state=True,
            end_pixel=(int(gx), int(gy)),
            n_lane=n_lane,
            n_stopped=n_stopped,
        )
