"""Konfigurasi pipeline RGB-Depth untuk estimasi panjang antrean."""
from pathlib import Path

# Path
ROOT = Path(__file__).parent
DATA_RAW = ROOT / "data" / "Rekaman_06.db3"
DATA_PREVIEW = ROOT / "data" / "preview"
DATA_OUTPUT = ROOT / "data" / "output"

# Parameter kamera Intel RealSense D435i
RGB_WIDTH = 1280
RGB_HEIGHT = 720
DEPTH_WIDTH = 848
DEPTH_HEIGHT = 480

# Intrinsik RGB (dari Rekaman_06.db3)
RGB_FX = 917.613
RGB_FY = 917.696
RGB_CX = 639.116
RGB_CY = 357.225

# Intrinsik Depth (dari Rekaman_06.db3)
DEPTH_FX = 424.174
DEPTH_FY = 424.174
DEPTH_CX = 423.799
DEPTH_CY = 235.681

# ROI (Region of Interest) dalam piksel RGB
# Fokus hanya pada lajur jalan, hindari trotoar kiri dan kanan
# Format: (x_min, y_min, x_max, y_max)
# y_min dinaikkan (150->100) agar BADAN kendaraan (bukan cuma bagian bawah)
# masuk deteksi, sehingga titik END jatuh di kendaraan & kendaraan jauh tertangkap.
ROI_RGB = (250, 100, 900, 650)

# Depth filtering
DEPTH_MIN_M = 0.5        # jarak minimum valid (meter)
DEPTH_MAX_M = 30.0       # jarak maksimum valid (meter)

# Kalibrasi bidang jalan (RANSAC ground plane) — Fase 1
# Region fit ada di src/vehicle_mask.py (GROUND_FIT_REGION_RGB), dalam koordinat
# frame RGB karena depth sudah di-align ke RGB sebelum difit.
GROUND_PLANE_THRESHOLD_M = 0.08   # jarak inlier ke bidang (meter)
GROUND_FIT_Z_MIN_M = 0.5          # rentang depth valid untuk fit (meter)
GROUND_FIT_Z_MAX_M = 15.0

# Titik mulai pencarian frame kalibrasi, per rekaman (nama file tanpa .db3).
# Kalibrasi bidang jalan cuma pakai SATU frame -- kalau di detik-detik awal
# rekaman jalan kebetulan padat (aspal tertutup atap kendaraan), RANSAC bisa
# menangkap bidang yang salah sama sekali walau lolos cek kewajaran tinggi
# (1,5-5 m, lihat _calibrate() di pipeline_yolo.py). Terbukti nyata pada
# Rekaman_04 (2026-08-12): frame 0-1500-an bimodal -- 25% frame benar (tinggi
# ~2,6-2,9 m, inlier ~50%) tersebar di antara yang salah (~1,5-1,75 m, inlier
# ~19%), dan frame pertama yang lolos cek kewajaran kebetulan salah. Override
# ini melompati pencarian sampai frame yang SUDAH diverifikasi benar --
# BUKAN perbaikan otomatis/umum (sudah dicoba "pilih inlier tertinggi dari N
# kandidat" dan GAGAL, lihat CLAUDE.md), murni per-rekaman berdasarkan
# pemeriksaan manual. Rekaman yang tidak terdaftar di sini mulai dari 0
# seperti biasa.
CALIBRASI_MULAI_FRAME = {
    "Rekaman_04": 1790,   # tinggi=2,69m pitch=20,5d inlier=51,1% (diverifikasi manual)
}

# === Sumber orientasi bidang jalan ==========================================
# "aspal"   : fit RANSAC langsung ke permukaan jalan (perilaku lama).
# "trotoar" : fit RANSAC ke permukaan TROTOAR, lalu bidang digeser turun
#             sejauh KERB_HEIGHT_M sehingga berada di ketinggian JALAN.
#
# MENGAPA ADA PILIHAN INI: fit ke aspal menghasilkan pitch 23,3 deg, sedangkan
# fit ke trotoar (permukaan yang secara fisik nyaris SEJAJAR dengan jalan)
# menghasilkan 37,2 deg -- beda 33 deg, mustahil untuk dua permukaan sejajar.
# Dugaan penyebab: aspal gelap & minim tekstur sehingga depth stereo-aktif
# D435i kurang andal di permukaan itu, sementara paving trotoar bertekstur dan
# terbaca bersih. Bukti pendukung independen: uji konsistensi lebar kendaraan
# (scripts/selfcal_plane_pitch.py) juga menunjuk pitch lebih curam (~31 deg),
# yaitu ke arah yang sama. Keduanya sepakat 23,3 deg terlalu landai.
#
# CATATAN VALIDASI (penting untuk naskah): membandingkan jarak bidang JALAN ke
# marka lakban SELALU over-read secara geometris, karena lakban berada di
# TROTOAR yang lebih tinggi -- sinar pandang menembus lebih jauh sebelum
# mengenai bidang jalan yang lebih rendah (faktor H/(H-h)). Jadi selisih
# terhadap lakban BUKAN ukuran kesalahan yang sah untuk bidang jalan. Uji yang
# sah: konsistensi lebar kendaraan terhadap jarak, dan GT kendaraan sungguhan.
#
# HASIL UJI (scripts/compare_ground_plane_source.py, 200 frame, 1402 kotak):
#   sumber   | pitch  | skor ketidakkonsistenan lebar (kecil = baik)
#   aspal    | 23,3   | 0,046
#   trotoar  | 37,3   | 0,100   <- LEBIH BURUK
# Hipotesis "pinjam orientasi dari trotoar" DITOLAK oleh ujinya sendiri:
# meski cocok dengan lakban (wajar, sebab lakban memang menempel di trotoar
# sehingga uji itu nyaris sirkular), bidang trotoar justru membuat lebar
# kendaraan makin tidak konsisten. Default dikembalikan ke "aspal"; opsi
# "trotoar" DIPERTAHANKAN agar hasil uji ini dapat direproduksi di naskah.
#
# CATATAN: kedua sumber SAMA-SAMA belum benar -- lebar kendaraan membengkak
# terhadap jarak pada keduanya (mobil 1,5x di <6 m menjadi 3,4x di 18-25 m).
# Artinya kemiringan bidang yang benar belum ditemukan dari data depth, apa pun
# permukaan yang difit. Langkah berikutnya: tentukan orientasi dari GEOMETRI RGB
# (titik hilang / vanishing point dari lintasan kendaraan & garis tepi jalan),
# bukan dari depth. Lihat [[geometry-bugs-found]].
GROUND_PLANE_SOURCE = "aspal"

# Region fit TROTOAR di frame RGB (x0, y0, x1, y1) -- sisi kiri gambar,
# rentang y lebar agar trotoar dekat sampai jauh ikut terfit.
TROTOAR_FIT_REGION_RGB = (60, 130, 340, 700)

# Tinggi kerb: beda tinggi permukaan TROTOAR terhadap permukaan JALAN (meter).
# Dipakai untuk menggeser bidang hasil fit trotoar turun ke ketinggian jalan.
# PORTABEL: cukup diukur sekali dengan penggaris saat pemasangan kamera di
# lokasi baru -- tidak perlu memasang lakban sepanjang jalan.
KERB_HEIGHT_M = 0.15

# Opsional: tinggi kamera di atas permukaan JALAN (meter), bila diukur fisik
# saat pemasangan. Bila diisi (bukan None), nilai ini MENGGANTIKAN tinggi hasil
# fit, sehingga bidang jalan memakai ORIENTASI dari trotoar tetapi SKALA dari
# pengukuran fisik. Keduanya dipisah supaya bisa diuji sendiri-sendiri.
# Referensi: fit aspal -> 2,73 m; fit trotoar -> 2,29 m; peneliti mengukur
# tinggi kamera ~2,7 m (belum pasti diukur dari trotoar atau dari jalan).
CAMERA_HEIGHT_ABOVE_ROAD_M = None
VEHICLE_HEIGHT_MIN_M = 0.5        # ambang "naik di atas jalan" = kandidat kendaraan
                                  # (0.5 buang FP aspal jauh; badan kendaraan tetap >0.5m)
VEHICLE_EDGE_GRAD_M = 2.0         # ambang gradien depth utk buang tepi siluet (anti-bleeding)
VEHICLE_BLEED_DIFF_M = 1.5        # piksel dibuang jika depth > tetangga terdekat + nilai ini (m)

# Ekstraksi ekor antrean (Fase 3)
LANE_HALF_WIDTH_M = 4.0           # setengah lebar lajur (batas lateral dari sumbu jalan)
                                  # untuk pipeline LAMA (vehicle_mask.py).
YOLO_LANE_HALF_WIDTH_M = 5.0      # setengah lebar lajur untuk pipeline YOLO.
                                  # Dulu 8.0 sebagai kompensasi arah jalan yang meleset
                                  # (lateral kendaraan lajur bisa terhitung >4 m). Sejak
                                  # arah jalan diambil dari gerak kendaraan, lateral marka
                                  # sejajar jalan hanya berkisar 0,07-1,81 m sehingga
                                  # pelonggaran itu tidak diperlukan lagi.

# === Arah jalan (sumbu "sepanjang jalan") ==================================
# "gerak" : dihitung dari arah dominan perpindahan kendaraan di bidang jalan,
#           sekali di awal lewat pra-lintasan singkat. PORTABEL -- tidak butuh
#           marka fisik apa pun di lokasi baru.
# "optik" : proyeksi sumbu optik kamera (perilaku lama; hanya benar bila kamera
#           menghadap lurus menyusuri jalan -- TIDAK berlaku di sini).
#
# Bukti (scripts/uji_arah_jalan.py, 600 frame): marka lakban berada pada satu
# garis lurus sejajar jalan, jadi jarak menyampingnya harus hampir seragam.
#   optik  -> std 4,13 m, rentang 1,60-15,82 m  (mustahil untuk satu garis lurus)
#   gerak  -> std 0,49 m, rentang 0,07- 1,81 m
#   acuan  -> std 0,02 m  (arah paling seragam, +27,5 deg; "gerak" meleset 3,2 deg)
ROAD_DIR_SOURCE = "gerak"
ROAD_DIR_CALIB_FRAMES = 600       # panjang pra-lintasan kalibrasi arah jalan
ROAD_DIR_MIN_GESER_M = 0.15       # perpindahan di bawah ini diabaikan (derau/diam)
ROAD_DIR_MIN_VEKTOR = 100         # minimal vektor gerak; kurang dari ini -> pakai "optik"

# === Marka lakban: GROUND TRUTH untuk VALIDASI, bukan sumber jarak ==========
# Pasangan (pixel_y, meter_sebenarnya) dari lakban fisik yang dipasang peneliti
# tiap 1 m di tepi trotoar kiri (2..20 m).
# Sumber: pengukuran manual peneliti (titik 4 = (253, 481) sudah dikonfirmasi).
#
# PERINGATAN -- JANGAN dipakai sebagai sumber jarak operasional:
# tabel ini hanya memetakan BARIS PIKSEL (y) -> meter, jadi buta terhadap posisi
# menyamping (x). Pemetaan itu hanya sah untuk titik yang persis berada di garis
# lakban (tepi trotoar kiri). Kendaraan berada di JALAN, lebih ke tengah, dan
# karena kamera menyerong terhadap jalan, baris piksel yang SAMA pada x berbeda
# mewakili jarak sungguhan yang jauh berbeda -- terukur 13,0-31,4 m dalam satu
# baris piksel pada rekaman ini (8,9% pasangan piksel bahkan melanggar anggapan
# "makin atas = makin jauh"). Bukti kasus: frame 3752, titik END tampak sejajar
# marka 17-18 m secara visual, padahal jarak Euclidean 3D independen = 28,29 m,
# sesuai hitungan geometris sistem (28,2 m).
#
# Alasan kedua (arahan pembimbing): sistem harus PORTABEL. Bila jarak bergantung
# pada tabel lakban, sistem tidak bisa dipasang di simpang baru tanpa memasang
# marka fisik dulu. Jarak karena itu dihitung GEOMETRIS (ray-plane ke bidang
# jalan hasil RANSAC dari depth); lakban hanya jadi pembanding & ground truth.
LAKBAN_CALIB_YM = [
    (666, 2), (564, 3), (481, 4), (430, 5), (395, 6), (355, 7), (322, 8),
    (294, 9), (269, 10), (250, 11), (235, 12), (220, 13), (207, 14),
    (196, 15), (182, 16), (172, 17), (160, 18), (148, 19), (142, 20),
]
LAKBAN_Y_MAX = 142   # baris piksel marka lakban-20. HANYA untuk skrip lama yang
                     # menggambar garis bantu; JANGAN dipakai menguji jangkauan
                     # (baris piksel bukan jarak -- lihat peringatan di atas).
                     # Pengujian jangkauan memakai LAKBAN_MAX_M terhadap jarak.

# Koordinat piksel LENGKAP (x, y) tiap marka lakban + meter aslinya (dari
# kamera). Dipakai untuk UJI/VALIDASI geometri (mis. uji keseragaman jarak
# menyamping utk arah jalan, scripts/uji_arah_jalan.py) dan untuk menggambar
# penggaris pada gambar GT -- bukan untuk perhitungan operasional.
LAKBAN_CALIB_XYM = [
    (336, 666, 2), (289, 564, 3), (253, 481, 4), (231, 430, 5), (211, 395, 6),
    (193, 355, 7), (178, 322, 8), (167, 294, 9), (157, 269, 10),
    (147, 250, 11), (140, 235, 12), (135, 220, 13), (130, 207, 14),
    (126, 196, 15), (120, 182, 16), (115, 172, 17), (110, 160, 18),
    (105, 148, 19), (100, 142, 20),
]

# Kalibrasi lakban KHUSUS sesi 29 Juni (Rekaman_01/02, kemungkinan 03-05 juga
# kalau posisi kamera sama -- belum dikonfirmasi). Posisi kamera beda dari
# sesi 8 Juli (06-09) jadi koordinat pikselnya beda -- JANGAN dicampur dengan
# LAKBAN_CALIB_XYM di atas. Titik 2 m tidak tersedia/tidak terbaca peneliti
# (mulai dari 3 m). Diverifikasi 2026-08-12: titik-titik ini sejajar rapi di
# sepanjang garis sambungan papan kayu trotoar, konsisten di Rekaman_01 dan
# Rekaman_02 (frame berbeda, posisi piksel sama persis).
LAKBAN_CALIB_XYM_29JUNI = [
    (275, 645, 3), (235, 551, 4), (215, 481, 5), (195, 428, 6), (177, 385, 7),
    (167, 350, 8), (156, 322, 9), (146, 300, 10), (136, 278, 11),
    (126, 261, 12), (121, 246, 13), (118, 232, 14), (114, 217, 15),
    (108, 203, 16), (104, 192, 17), (100, 183, 18), (96, 175, 19),
    (93, 166, 20),
]

# === Kalibrasi linear jarak (koreksi "pola berulang") ======================
# Panjang antrean dihitung GEOMETRIS (ray-plane ke bidang jalan hasil RANSAC),
# lalu dikoreksi linear:  meter = SCALE * s_geometris + OFFSET
#
# Nilai default (1.0, 0.0) = TANPA koreksi (keluaran geometris mentah).
#
# CATATAN PENTING: koefisien ini BELUM boleh diambil dari uji lakban, karena
# lakban menempel di TROTOAR sedangkan kendaraan berada di JALAN -- dua
# permukaan berbeda (beda tinggi ~35 cm, beda sudut normal ~32 deg), sehingga
# kalibrasi dari titik trotoar tidak sah diterapkan ke titik kendaraan.
# Koefisien yang benar harus di-fit dari pasangan (estimasi sistem, GT lakban)
# pada kendaraan sungguhan, setelah ground truth terkumpul.
#
# Referensi hasil uji linearitas (scripts/compare_distance_conventions.py),
# R^2 tinggi membuktikan pola memang linear & dapat dikoreksi:
#   - Bidang trotoar : R2=0.9934, MAE setelah koreksi 0.36 m
#   - Bidang jalan   : R2=0.9768, MAE setelah koreksi 0.71 m
DIST_CALIB_SCALE = 1.0
DIST_CALIB_OFFSET = 0.0

# === Deteksi kendaraan berhenti (YOLO + tracking) ===========================
YOLO_MODEL = "yolov8s.pt"        # model pretrained (small) -- TANPA training ulang.
                                 # Uji perbandingan (scripts/compare_yolo_models.py,
                                 # 5 frame): yolov8m JUSTRU LEBIH BURUK utk kasus ini
                                 # -- kendaraan terjauh yang tertangkap malah lebih
                                 # dekat (y rata-rata 78.9 vs 59.8; makin kecil makin
                                 # baik) dan 2x lebih lambat. Jadi TIDAK perlu model
                                 # lebih besar; jangan diganti tanpa uji ulang.
YOLO_CONF = 0.20                 # ambang keyakinan deteksi.
                                 # Diturunkan dari 0.30 -> 0.20 karena banyak MOTOR
                                 # JAUH tidak tertangkap, sehingga ekor antrean
                                 # salah diambil dari kendaraan yang lebih dekat
                                 # (panjang antrean jadi lebih pendek dari aslinya).
                                 # Terukur: deteksi 52 -> 65 (+25%), kendaraan
                                 # terjauh yang tertangkap membaik (y 59.8 -> 38.5).
                                 # Sudah diverifikasi visual (scripts/preview_conf_
                                 # threshold.py): tambahan deteksi semuanya KENDARAAN
                                 # NYATA, bukan deteksi palsu.
YOLO_VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: 2=car,3=motorcycle,5=bus,7=truck
STOP_SPEED_MPS = 2.22            # kecepatan di bawah ini dianggap BERHENTI (2,22 m/s = 8 km/jam)
                                 #
                                 # Dinaikkan dari 0,8 m/s (2,9 km/jam) karena TERBUKTI tidak
                                 # cukup longgar untuk kendaraan JAUH: kendaraan yang diam
                                 # sempurna (posisi cuma bergeser noise ~piksel) tetap bisa
                                 # menghasilkan kecepatan terhitung sampai 1,79 m/s (6,4
                                 # km/jam) -- akibat sensitivitas sudut pandang kamera di
                                 # jarak jauh (lihat catatan sensitivitas sudut di README/
                                 # diskusi ray_plane_intersection). Efeknya nyata: status
                                 # "berhenti" kendaraan terjauh berkedip beberapa frame,
                                 # sehingga kendaraan terjauh yang TERPILIH ikut berkedip
                                 # jatuh ke kendaraan yang lebih dekat -- panjang antrean
                                 # yang dilaporkan bisa anjlok belasan meter secara palsu
                                 # padahal antrean sebenarnya tidak berubah (terbukti pada
                                 # Rekaman_07 frame ~3226-3245 dan ~3300-3316: bacaan jatuh
                                 # dari ~22-24 m ke ~11-16 m lalu kembali normal).
                                 #
                                 # 2,22 m/s dipilih dengan margin di atas lonjakan terukur
                                 # (maks 1,79 m/s pada kasus di atas). Trade-off: kendaraan
                                 # yang benar-benar merayap pelan (<8 km/jam, mis. baru mulai
                                 # jalan) bisa sesaat masih tercatat "berhenti" -- risiko ini
                                 # dianggap lebih kecil drpd kedipan palsu yang sudah terbukti
                                 # terjadi berulang.
STOP_MIN_TIME_S = 1.0            # JENDELA WAKTU pengukuran kecepatan sekaligus durasi
                                 # minimal agar status "berhenti" aktif.
                                 #
                                 # KENAPA 1 DETIK, BUKAN PER-FRAME: di kejauhan 1 piksel
                                 # setara jarak yang besar (di 25 m, 1 px ~ 0,24 m), sehingga
                                 # kecepatan yang dihitung dari DUA FRAME BERURUTAN penuh
                                 # derau -- goyangan 1 piksel saja sudah tampak seperti
                                 # ~7 m/s. Dengan jendela 1 detik, gerakan 0,8 m/s menjadi
                                 # 0,8 m (~3,4 px di 25 m), jauh di atas derau, sehingga
                                 # ambang METER/DETIK bisa dipakai seragam di semua jarak.
                                 #
                                 # Versi lama memakai ambang PIKSEL/FRAME (3 px) untuk
                                 # kendaraan >15 m. Itu BUG berat: 3 px/frame setara 29,5
                                 # km/jam di 15 m, 50 km/jam di 20 m, dan 108 km/jam di 30 m
                                 # -- praktis SEMUA kendaraan jauh dicap "berhenti" walau
                                 # sedang melaju. Akibatnya ekor antrean bisa jatuh pada
                                 # kendaraan yang bergerak dan panjang antrean menggelembung.
TRACK_PURGE_S = 1.5              # riwayat sebuah track dibuang bila tidak terlihat selama
                                 # ini. Dulu riwayat langsung dihapus begitu kotak absen
                                 # SATU frame (mis. sesaat keluar ROI/deteksi meleset),
                                 # sehingga hitungan "sudah diam berapa lama" terus
                                 # ter-reset dan status berhenti berkedip-kedip.
QUEUE_STOPPED_FRACTION = 0.6     # bila >= fraksi ini dari kendaraan lajur berhenti ->
                                 # status "antrean berhenti" -> KUNCI & ukur panjang
LAKBAN_MAX_M = 20.0              # marka lakban terjauh (meter). Di atas ini hasil ukur
                                 # ditandai BELUM TERVALIDASI. Dibandingkan terhadap jarak
                                 # GEOMETRIS (s_camera), bukan baris piksel -- lihat catatan
                                 # LAKBAN_Y_MAX di atas.

# === Pengaman jarak: tolak pengukuran di zona nyaris-sejajar bidang jalan =====
# Jarak dihitung dengan menembakkan sinar piksel ke bidang jalan
# (ray_plane_intersection). Makin dekat piksel ke GARIS HORIZON, makin sejajar
# sinar itu terhadap bidang jalan, sehingga t = -d/(n.r) meledak: pergeseran
# satu piksel saja mengubah jarak sangat jauh. Di luar zona wajar, angka yang
# dihasilkan bukan lagi pengukuran melainkan artefak numerik.
#
# BUKTI (frame 4479 Rekaman_07, satu deteksi YOLO di baris piksel 39):
#   jarak terhitung = 1802,84 m -- jelas mustahil. Di frame itu ia kebetulan
#   tertolak ROI + filter lajur, tapi tepi atas ROAD_POLYGON mencapai baris 60,
#   sehingga deteksi serupa BISA lolos dan langsung memenangi max() pemilihan
#   kendaraan terjauh -> panjang antrean melonjak liar.
#
# SENSITIVITAS TERUKUR (26.692 frame terkunci, Rekaman_06-09):
#   baris END ~110 -> 1 piksel setara ~1 m     (22,8-49,3 m)
#   baris END ~310 -> 1 piksel setara ~0,26 m  (4,7-11,3 m)
#
# NILAI 60 m DIPILIH sebagai JARING PENGAMAN, bukan pemotong hasil nyata:
# jarak terjauh yang PERNAH terjadi pada seluruh data adalah 49,3 m, jadi
# ambang ini TIDAK mengubah satu pun hasil yang sudah ada -- ia hanya mencegah
# artefak horizon bila kamera dipasang lebih landai di lokasi baru (sistem
# harus tetap portabel). Kotak yang melampaui ambang dibuang dari kandidat
# lajur, sehingga pengukuran tetap berjalan memakai kendaraan yang sah.
MAX_JARAK_UKUR_M = 60.0

# === UJI COBA (nonaktif default): crop-and-upscale untuk kendaraan jauh =====
# Motivasi: sampel GT 07-4479 (15 m) dan 07-4548 (>20 m) -- kendaraan yang GT
# baca TIDAK terdeteksi YOLO sama sekali (sudah diverifikasi: dihitung jarak
# SEMUA kotak yang terdeteksi di 07-4479, tidak ada satu pun antara 10,5 m dan
# 34,4 m). Objek kecil/jauh sering di bawah resolusi efektif yang YOLO andalkan.
#
# HANYA aktif bila diminta lewat --far-crop di main_yolo.py -- TIDAK
# memengaruhi pipeline default (dijaga False permanen di bawah).
#
# HASIL UJI (2026-08-06, Rekaman_07 penuh, 9 sampel GT via v2 pipeline
# lengkap dgn tracking/status-berhenti sungguhan -- BUKAN cuma per-frame):
#   MAE  lama=1,63 m -> baru=2,25 m   (LEBIH BURUK)
#   RMSE lama=2,03 m -> baru=2,82 m   (LEBIH BURUK)
# Kasus target (07-4479, kendaraan tak terdeteksi di 15 m) TIDAK membaik sama
# sekali -- kendaraan yang ditemukan crop belum genap STOP_MIN_TIME_S saat
# frame itu, jadi belum berstatus "berhenti", tidak jadi kandidat. Sebaliknya,
# 2 frame yang SUDAH akurat jadi rusak (07-571: +1,54->+5,12 m; 07-5818:
# +1,38->+2,18 m) -- diverifikasi visual, penyebabnya BUKAN deteksi palsu,
# tapi titik kontak roda (ground_contact) dari kotak hasil crop tidak akurat:
# di 07-5818 kotak crop mendeteksi ULANG mobil yang sama dari lintasan normal
# dengan proporsi kotak berbeda (tepi bawah jatuh di kaca depan, bukan roda),
# dan bergeser >20 px sehingga lolos dari pemeriksaan anti-duplikat; di 07-571
# titik jatuh di tengah kerumunan motor yang saling menutupi. Karena sistem
# memilih kendaraan TERJAUH, kesalahan seperti ini otomatis menang.
# KESIMPULAN: DITOLAK dalam bentuk ini. Jangan diaktifkan ke pipeline resmi
# tanpa perbaikan pada akurasi titik kontak roda hasil crop (mis. deteksi
# oklusi yang juga berlaku utk kotak crop, bukan cuma lintasan normal).
YOLO_FAR_CROP_ENABLE = False
YOLO_FAR_CROP_REGION = (90, 55, 900, 320)   # x0,y0,x1,y1 -- region jauh di ROI
YOLO_FAR_CROP_SCALE = 3
YOLO_FAR_CROP_ID_OFFSET = 100000            # pisahkan track_id dari lintasan utama

# === UJI COBA (nonaktif default): ambang keyakinan rendah KHUSUS zona jauh ===
# Masalah yang disasar: di kerumunan padat, kendaraan yang sebagian besar
# badannya tertutup kendaraan lain tetap "terlihat" YOLO tapi dengan keyakinan
# rendah. Terukur di frame 4479 Rekaman_07: pada conf=0,20 hanya 9 kotak,
# pada conf=0,05 menjadi 27 kotak -- 9 kandidat tambahan (skor 0,05-0,59)
# muncul persis di area pengendara motor berdempetan yang secara visual JELAS
# ada tapi tidak dikotak. Klasifikasi jenisnya sebenarnya sudah yakin (cls=2/3
# tegas), yang rendah adalah keyakinan "ada objek utuh berbatas jelas di sini"
# -- ciri khas oklusi berat, bukan model yang buruk.
#
# BEDA DARI crop-and-upscale yang sudah DITOLAK: di sini deteksi dijalankan
# pada RESOLUSI ASLI (tanpa perbesaran), sehingga tidak ada distorsi titik
# kontak roda -- yang justru jadi penyebab kegagalan crop-and-upscale.
#
# PENGAMAN: kotak berkeyakinan rendah HANYA diterima bila jaraknya >=
# FAR_ZONE_MIN_M. Zona dekat tetap memakai YOLO_CONF penuh (0,20), sehingga
# area yang selama ini sudah akurat TIDAK tersentuh sama sekali.
# HASIL UJI (2026-08-06, Rekaman_07 penuh, 9 sampel GT, v3 pipeline lengkap):
#   MAE  lama=1,63 m -> v3=1,63 m   (SAMA PERSIS, 0 perubahan di ke-9 sampel)
#   RMSE lama=2,03 m -> v3=2,03 m   (SAMA PERSIS)
# Berbeda dari far-crop (yang MERUSAK), ini NETRAL -- tidak merusak, tapi juga
# tidak membantu. Sebab: dari 300 frame sampel di area kerumunan, cuma 43
# kotak (14% frame) berhasil dapat ID track terkonfirmasi -- dan kebetulan
# NOL di antaranya jatuh tepat di 9 frame yang divalidasi (termasuk 07-4479,
# kasus target utama, tetap error -4,41 m persis sama). Akar masalahnya
# BUKAN ambang keyakinan (sudah terbukti banyak kandidat lemah muncul
# konsisten tiap frame), melainkan POSISI kotak yang tidak stabil antar-frame
# akibat oklusi berat -- ByteTrack butuh kecocokan posisi yang konsisten utk
# mengonfirmasi track baru, dan itu justru yang rusak oleh oklusi.
# KESIMPULAN: DITOLAK -- tidak terbukti membantu kasus yang diuji.
YOLO_LOWCONF_FAR_ENABLE = False
YOLO_CONF_LOW = 0.10              # ambang keyakinan untuk lintasan zona jauh
FAR_ZONE_MIN_M = 10.0             # kotak conf-rendah hanya sah di jarak >= ini
YOLO_LOWCONF_TRACKER = "bytetrack_lowconf.yaml"   # tracker dgn new_track_thresh rendah
YOLO_LOWCONF_ID_OFFSET = 200000   # pisahkan track_id dari lintasan utama & crop

# === Deteksi kotak TERPOTONG OKLUSI (murni 2D/RGB) ==========================
# Masalah: bila roda kendaraan tertutup kendaraan lain yang lebih dekat kamera,
# tepi bawah kotak YOLO bukan lagi titik roda melainkan badan kendaraan. Sinar
# ray-plane lalu menembus lebih jauh dan jarak MEMBENGKAK. Terukur pada sampel
# GT: 5 dari 9 frame kena masalah ini, dengan galat sampai +4,2 m.
#
# KENAPA TIDAK MEMAKAI DEPTH untuk mendeteksinya: cara paling alami adalah
# mengukur "tinggi titik roda di atas bidang jalan" dari depth (harusnya ~0 bila
# kotak utuh). Itu TIDAK SAH di sini karena depth D435i jenuh ~13,5 m sehingga
# tinggi terhitung membengkak sendiri mengikuti jarak. Bukti: marka lakban yang
# jelas MENEMPEL TANAH terbaca "tinggi" +0,03 m di 3 m tapi +1,47 m di 20 m.
# Jadi detektor berbasis depth akan menandai hampir semua kendaraan jauh.
#
# Cara yang dipakai: murni geometri kotak 2D -- kendaraan dianggap berisiko
# terpotong bila ada kendaraan LAIN yang lebih dekat kamera, tumpang tindih
# mendatar >= ambang di bawah, DAN beririsan tegak dengan kotaknya.
#
# HASIL UJI (9 sampel GT berlabel visual): 8 benar, 1 meleset (frame 6704 --
# penutupnya pejalan kaki/badan pengendara yang TIDAK masuk kelas kendaraan
# COCO sehingga tak ada kotaknya). Karena tidak sempurna, tanda ini dipakai
# untuk MENGELUARKAN frame dari klaim akurasi resmi, bukan untuk mengoreksi
# angka -- koreksi otomatis sudah diuji dan gagal (lihat scripts/uji_koreksi_
# oklusi.py: cara atap+tinggi baku MAE 5,2 m; cara depth langsung bias -4,2 m).
OKLUSI_MIN_TUMPANG_X = 0.3       # bagian lebar kotak kandidat yang harus tertutup

# Posisi garis henti di frame RGB (acuan jarak "dari garis henti")
# Format: (x, y)
STOP_LINE_PIXEL = (391, 714)

# Polygon ROI jalan/lajur dalam koordinat piksel RGB (1280x720).
# Hanya kendaraan di dalam polygon ini yang dihitung sebagai kandidat antrean.
# Titik diberikan dalam urutan: bawah-kiri, bawah-kanan, atas-kanan, atas-kiri.
# Mulai dari y=666 (lakban 2 m dari kamera) agar area sangat dekat kamera
# tidak ikut terukur.
ROAD_POLYGON = [
    (319, 666),   # bawah-kiri
    (1267, 291),  # bawah-kanan
    (578, 60),    # atas-kanan
    (94, 139),    # atas-kiri
]

# Output
OUTPUT_CSV = DATA_OUTPUT / "queue_length.csv"
