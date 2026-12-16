"""Baca frame RGB dan Depth dari file ROS2 bag (.db3) secara streaming."""
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from config import DATA_RAW, RGB_WIDTH, RGB_HEIGHT, DEPTH_WIDTH, DEPTH_HEIGHT


class Db3Reader:
    """Iterator untuk membaca pasangan frame RGB + Depth yang tersinkronisasi."""

    def __init__(self, path: Path = DATA_RAW, max_time_diff_ms: float = 50.0):
        self.path = Path(path)
        self.max_time_diff_ns = int(max_time_diff_ms * 1e6)
        self.typestore = get_typestore(Stores.ROS2_FOXY)

        if not self.path.exists():
            raise FileNotFoundError(f"Data tidak ditemukan: {self.path}")

        self.rgb_topic = "/device_0/sensor_1/Color_0/image/data"
        self.depth_topic = "/device_0/sensor_0/Depth_0/image/data"

    def _decode_image(self, msg) -> np.ndarray:
        """Decode sensor_msgs/Image ke numpy array."""
        height = msg.height
        width = msg.width
        encoding = msg.encoding
        step = msg.step

        data = np.frombuffer(msg.data, dtype=np.uint8)

        if encoding == "rgb8":
            img = data.reshape(height, width, 3)
        elif encoding == "bgr8":
            img = data.reshape(height, width, 3)[:, :, ::-1]
        elif encoding == "mono16":
            img = data.reshape(height, width, 2).astype(np.uint16)
            if getattr(msg, "is_bigendian", 0):
                img = (img[:, :, 0] << 8) | img[:, :, 1]
            else:
                img = (img[:, :, 1] << 8) | img[:, :, 0]
        else:
            raise ValueError(f"Encoding tidak didukung: {encoding}")

        return img

    def read_topic_messages(self, topic: str) -> Iterator[Tuple[int, np.ndarray]]:
        """Baca semua pesan dari satu topic. Yield (timestamp_ns, image_array)."""
        with Reader(self.path) as reader:
            connections = [c for c in reader.connections if c.topic == topic]
            if not connections:
                raise ValueError(f"Topic tidak ditemukan: {topic}")

            for conn, timestamp, rawdata in reader.messages(connections=connections):
                msg = self.typestore.deserialize_cdr(rawdata, conn.msgtype)
                img = self._decode_image(msg)
                yield timestamp, img

    def iter_synced(self) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
        """
        Yield pasangan (timestamp_rgb_ns, rgb_img, depth_img) yang tersinkronisasi.

        Sinkronisasi: untuk setiap frame RGB, cari frame Depth dengan timestamp
        terdekat dalam batas `max_time_diff_ns`.
        """
        rgb_iter = self.read_topic_messages(self.rgb_topic)
        depth_iter = self.read_topic_messages(self.depth_topic)

        rgb_next = next(rgb_iter, None)
        depth_next = next(depth_iter, None)

        if rgb_next is None or depth_next is None:
            return

        depth_buffer = [depth_next]

        while rgb_next is not None:
            t_rgb, rgb_img = rgb_next

            # Update depth_buffer: cari depth dengan timestamp <= t_rgb
            best_depth = None
            best_diff = None

            for t_d, d_img in depth_buffer:
                diff = abs(t_rgb - t_d)
                if best_diff is None or diff < best_diff:
                    best_diff = diff
                    best_depth = (t_d, d_img)

            # Baca depth lebih banyak jika timestamp masih lebih kecil
            while depth_next is not None and depth_next[0] < t_rgb:
                t_d, d_img = depth_next
                depth_buffer.append((t_d, d_img))
                diff = abs(t_rgb - t_d)
                if best_diff is None or diff < best_diff:
                    best_diff = diff
                    best_depth = (t_d, d_img)
                depth_next = next(depth_iter, None)

            # Cek satu frame depth setelah t_rgb (nearest neighbor)
            if depth_next is not None:
                t_d, d_img = depth_next
                diff = abs(t_rgb - t_d)
                if best_diff is None or diff < best_diff:
                    best_diff = diff
                    best_depth = (t_d, d_img)

            # Bersihkan buffer: buang depth yang jauh lebih tua dari t_rgb
            depth_buffer = [d for d in depth_buffer if abs(d[0] - t_rgb) < 1e9]

            if best_depth is not None and best_diff <= self.max_time_diff_ns:
                _, depth_img = best_depth
                yield t_rgb, rgb_img, depth_img

            rgb_next = next(rgb_iter, None)

    def count_frames(self) -> Tuple[int, int]:
        """Hitung jumlah frame RGB dan Depth (untuk informasi)."""
        rgb_count = 0
        depth_count = 0

        with Reader(self.path) as reader:
            for conn in reader.connections:
                if conn.topic == self.rgb_topic:
                    rgb_count = conn.msgcount
                elif conn.topic == self.depth_topic:
                    depth_count = conn.msgcount

        return rgb_count, depth_count


if __name__ == "__main__":
    reader = Db3Reader()
    rgb_count, depth_count = reader.count_frames()
    print(f"Frame RGB : {rgb_count}")
    print(f"Frame Depth: {depth_count}")

    print("\nMembaca 5 pasangan frame tersinkronisasi pertama...")
    for i, (t, rgb, depth) in enumerate(reader.iter_synced()):
        print(f"  [{i}] t={t} ns, RGB={rgb.shape}, Depth={depth.shape}, depth_range=({depth.min()},{depth.max()})")
        if i >= 4:
            break
