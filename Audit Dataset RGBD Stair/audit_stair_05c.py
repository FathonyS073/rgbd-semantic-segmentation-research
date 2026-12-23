
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset"
)

EXPECTED = {0, 128, 255}

print("=" * 65)
print("ST05C - AUDIT SELURUH MASK SEGMENTASI")
print("=" * 65)

for split in ["train", "val"]:
    folder = ROOT / split / "segmentations"
    files = sorted(folder.glob("*.png"))

    pixel_counts = Counter()
    unusual = []
    unreadable = []
    no_tread = 0
    no_riser = 0
    dimensions = Counter()

    for path in files:
        try:
            with Image.open(path) as img:
                arr = np.asarray(img)
                dimensions[arr.shape] += 1

            if arr.ndim != 2:
                unusual.append(
                    (path.name, "bukan mask 2D")
                )
                continue

            values, counts = np.unique(
                arr, return_counts=True
            )

            labels = {
                int(v): int(c)
                for v, c in zip(values, counts)
            }

            pixel_counts.update(labels)

            unexpected = set(labels) - EXPECTED

            if unexpected:
                unusual.append(
                    (path.name, sorted(unexpected))
                )

            if 255 not in labels:
                no_tread += 1

            if 128 not in labels:
                no_riser += 1

        except Exception as exc:
            unreadable.append(
                (path.name, str(exc))
            )

    total_pixels = sum(pixel_counts.values())

    print(f"\nSPLIT: {split.upper()}")
    print("Jumlah mask :", len(files))
    print("Dimensi     :", dict(dimensions))

    print("\nDistribusi label:")
    for value, name in [
        (0, "Background"),
        (128, "Riser"),
        (255, "Tread")
    ]:
        count = pixel_counts[value]
        pct = (
            100 * count / total_pixels
            if total_pixels else 0
        )

        print(
            f" {value:3d} {name:12s}: {pct:.2f}%"
        )

    print("\nMask tanpa tread :", no_tread)
    print("Mask tanpa riser :", no_riser)
    print("Label tidak resmi:", len(unusual))
    print("Gagal dibaca     :", len(unreadable))

    if unusual:
        print("Contoh masalah label:", unusual[:5])

    if unreadable:
        print("Contoh gagal dibaca:", unreadable[:5])

print("\n" + "=" * 65)
print("ST05C SELESAI")
print("Catatan: label tread/riser bukan label naik/turun.")
print("=" * 65)
