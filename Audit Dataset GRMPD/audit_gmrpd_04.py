
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import csv

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\GMRPD"
)

OUT = Path(__file__).resolve().parent / "hasil_g04"
OUT.mkdir(exist_ok=True)

SAMPLES = [
    "scene08/0037",
    "scene19/0001",
    "scene23/0084",
    "firehydrant/0061"
]

rows = []

print("=" * 65)
print("AUDIT GMRPD 04 - LABEL SEGMENTASI")
print("=" * 65)

# Dua sampel untuk setiap kelompok
for group in sorted((ROOT / "label").iterdir()):
    if not group.is_dir():
        continue

    paths = sorted(group.glob("*.png"))
    if not paths:
        continue

    selected = [paths[0]]
    if len(paths) > 1:
        selected.append(paths[len(paths) // 2])

    for path in selected:
        label = np.asarray(Image.open(path))
        values, counts = np.unique(
            label, return_counts=True
        )

        row = {
            "group": group.name,
            "file": path.name,
            "unknown_pct": 100 * np.mean(label == 0),
            "ground_pct": 100 * np.mean(label == 1),
            "anomaly_pct": 100 * np.mean(label == 2),
            "unexpected_values": ",".join(
                str(int(v)) for v in values
                if v not in (0, 1, 2)
            )
        }

        rows.append(row)

# Simpan statistik
csv_path = OUT / "distribusi_label_68_sampel.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

print("Jumlah sampel dianalisis:", len(rows))

for field in [
    "unknown_pct", "ground_pct", "anomaly_pct"
]:
    numbers = [r[field] for r in rows]
    print(
        f"{field}: rata-rata={np.mean(numbers):.2f}%, "
        f"minimum={np.min(numbers):.2f}%, "
        f"maksimum={np.max(numbers):.2f}%"
    )

print("\nVISUALISASI LABEL")

# Warna: unknown abu-abu, ground hijau,
# anomaly merah.
colors = np.array([
    [130, 130, 130],
    [40, 190, 100],
    [230, 50, 50]
], dtype=np.uint8)

for key in SAMPLES:
    rgb = np.asarray(
        Image.open(
            ROOT / "rgb" / f"{key}.png"
        ).convert("RGB")
    )

    label = np.asarray(
        Image.open(
            ROOT / "label" / f"{key}.png"
        )
    )

    color_mask = np.zeros_like(rgb)
    valid = label <= 2
    color_mask[valid] = colors[label[valid]]

    # Overlay RGB dan mask
    overlay = (
        0.65 * rgb.astype(np.float32) +
        0.35 * color_mask.astype(np.float32)
    ).astype(np.uint8)

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4)
    )

    axes[0].imshow(rgb)
    axes[0].set_title("RGB Asli")

    axes[1].imshow(color_mask)
    axes[1].set_title("Mask Label")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay RGB + Label")

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()

    out_file = OUT / (
        key.replace("/", "_") + "_label.png"
    )

    fig.savefig(out_file, dpi=150)
    plt.close(fig)

    print("Disimpan:", out_file)

print("\nCSV disimpan:", csv_path)
print("Audit G04 tahap awal selesai.")
