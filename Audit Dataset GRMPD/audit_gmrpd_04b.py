
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
import csv
import math

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\GMRPD"
)

OUT = Path(__file__).resolve().parent / "hasil_g04b"
OUT.mkdir(parents=True, exist_ok=True)

label_dir = ROOT / "label"
records = []
representatives = []

print("AUDIT GMRPD 04b - SELURUH LABEL")

for group in sorted(label_dir.iterdir()):
    if not group.is_dir():
        continue

    group_records = []

    for path in sorted(group.glob("*.png")):
        with Image.open(path) as img:
            label = np.array(img)

        counts = np.bincount(
            label.ravel(), minlength=256
        )

        total = label.size

        record = {
            "group": group.name,
            "file": path.name,
            "unknown_pct": 100 * counts[0] / total,
            "ground_pct": 100 * counts[1] / total,
            "anomaly_pct": 100 * counts[2] / total,
            "unexpected_pixels": int(counts[3:].sum())
        }

        records.append(record)
        group_records.append(record)

    # Pilih sampel dengan area anomali terbesar
    if group_records:
        best = max(
            group_records,
            key=lambda r: r["anomaly_pct"]
        )
        representatives.append(best)

        print(
            f"{group.name:12s}: "
            f"{len(group_records):4d} gambar, "
            f"anomali maksimum "
            f"{best['anomaly_pct']:.2f}%"
        )

csv_file = OUT / "distribusi_label_semua.csv"

with csv_file.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0].keys())
    )
    writer.writeheader()
    writer.writerows(records)

# Buat katalog RGB dari tiap kelompok
thumb_w, thumb_h = 320, 180
caption_h = 35
cols = 4
rows = math.ceil(len(representatives) / cols)

canvas = Image.new(
    "RGB",
    (cols * thumb_w, rows * (thumb_h + caption_h)),
    "white"
)

draw = ImageDraw.Draw(canvas)

for i, record in enumerate(representatives):
    rgb_path = (
        ROOT / "rgb"
        / record["group"]
        / record["file"]
    )

    with Image.open(rgb_path) as img:
        thumb = img.convert("RGB").resize(
            (thumb_w, thumb_h)
        )

    x = (i % cols) * thumb_w
    y = (i // cols) * (thumb_h + caption_h)

    canvas.paste(thumb, (x, y))

    caption = (
        f"{record['group']} / {record['file']} "
        f"({record['anomaly_pct']:.1f}%)"
    )
    draw.text(
        (x + 5, y + thumb_h + 6),
        caption,
        fill="black"
    )

catalog_file = OUT / "katalog_34_kelompok.png"
canvas.save(catalog_file)

print("\nRINGKASAN")
print("Total sampel:", len(records))
print(
    "Sampel tanpa anomali:",
    sum(r["anomaly_pct"] == 0 for r in records)
)
print(
    "Piksel di luar label 0, 1, 2:",
    sum(r["unexpected_pixels"] for r in records)
)

print("CSV:", csv_file)
print("Katalog:", catalog_file)
