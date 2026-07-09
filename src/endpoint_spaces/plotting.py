from __future__ import annotations

import binascii
import struct
import zlib
from pathlib import Path

from endpoint_spaces.metrics import MetricRow
from endpoint_spaces.utils import ensure_dir


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    checksum = binascii.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + kind + data + struct.pack("!I", checksum)


def write_png_rgb(path: Path, width: int, height: int, pixels: bytes) -> None:
    ensure_dir(path.parent)
    raw_rows = []
    row_width = width * 3
    for row in range(height):
        start = row * row_width
        raw_rows.append(b"\x00" + pixels[start : start + row_width])
    payload = b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            _png_chunk(b"IHDR", struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)),
            _png_chunk(b"IDAT", zlib.compress(b"".join(raw_rows))),
            _png_chunk(b"IEND", b""),
        ]
    )
    path.write_bytes(payload)


def _cell_color(value: float) -> tuple[int, int, int]:
    clipped = max(0.0, min(1.0, value))
    red = int(248 - 210 * clipped)
    green = int(250 - 120 * clipped)
    blue = int(252 - 20 * clipped)
    return red, green, blue


def save_projection_heatmap(rows: list[MetricRow], path: Path) -> None:
    try:
        import matplotlib.pyplot as plt

        families = sorted({str(row["test_family"]) for row in rows})
        subspaces = sorted({str(row["subspace"]) for row in rows})
        matrix = [
            [
                next(
                    float(row["mean_projection_energy"])
                    for row in rows
                    if row["test_family"] == family and row["subspace"] == subspace
                )
                for subspace in subspaces
            ]
            for family in families
        ]
        ensure_dir(path.parent)
        figure, axis = plt.subplots(figsize=(max(6, len(subspaces)), max(4, len(families) * 0.7)))
        image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="Blues")
        axis.set_xticks(range(len(subspaces)), labels=subspaces, rotation=45, ha="right")
        axis.set_yticks(range(len(families)), labels=families)
        axis.set_title("Projection energy")
        figure.colorbar(image, ax=axis)
        figure.tight_layout()
        figure.savefig(path)
        plt.close(figure)
        return
    except ImportError:
        pass

    families = sorted({str(row["test_family"]) for row in rows})
    subspaces = sorted({str(row["subspace"]) for row in rows})
    cell_size = 40
    width = max(1, len(subspaces)) * cell_size
    height = max(1, len(families)) * cell_size
    pixels = bytearray(width * height * 3)
    values = {
        (str(row["test_family"]), str(row["subspace"])): float(row["mean_projection_energy"])
        for row in rows
    }
    for family_index, family in enumerate(families):
        for subspace_index, subspace in enumerate(subspaces):
            color = _cell_color(values.get((family, subspace), 0.0))
            for y_offset in range(cell_size):
                for x_offset in range(cell_size):
                    x = subspace_index * cell_size + x_offset
                    y = family_index * cell_size + y_offset
                    offset = (y * width + x) * 3
                    pixels[offset : offset + 3] = bytes(color)
    write_png_rgb(path, width, height, bytes(pixels))


def save_diagonal_advantage_bars(rows: list[MetricRow], path: Path) -> None:
    families = [str(row["family"]) for row in rows]
    values = [float(row["self_space_advantage"]) for row in rows]
    if not families:
        write_png_rgb(path, 1, 1, b"\xff\xff\xff")
        return
    cell_width = 64
    height = 160
    width = cell_width * len(families)
    pixels = bytearray(b"\xff\xff\xff" * width * height)
    max_abs = max(max(abs(value) for value in values), 1e-9)
    zero_y = height // 2
    for index, value in enumerate(values):
        bar_height = int((abs(value) / max_abs) * (height // 2 - 10))
        color = b"\x2d\x75\xbd" if value >= 0 else b"\xbd\x57\x2d"
        x_start = index * cell_width + 12
        x_end = (index + 1) * cell_width - 12
        y_start = zero_y - bar_height if value >= 0 else zero_y
        y_end = zero_y if value >= 0 else zero_y + bar_height
        for y in range(max(0, y_start), min(height, y_end)):
            for x in range(x_start, x_end):
                offset = (y * width + x) * 3
                pixels[offset : offset + 3] = color
    write_png_rgb(path, width, height, bytes(pixels))
