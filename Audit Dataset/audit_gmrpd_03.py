
from pathlib import Path
from collections import defaultdict
from PIL import Image
import numpy as np
import csv

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\GMRPD"
)
DEPTH_DIR = ROOT / "depth_u16"

OUTPUT = Path(__file__).resolve().parent / "hasil_audit_g03.csv"

print("=" * 65)
print("AUDIT GMRPD 03 - KUALITAS DEPTH")
print("=" * 65)

results = []

# Dua sampel per kelompok; mencakup scene01–scene30
# dan kelompok khusus seperti pole, firehydrant, dll.
for group_dir in sorted(DEPTH_DIR.iterdir()):
    if not group_dir.is_dir():
        continue

    images = sorted(group_dir.glob("*.png"))
    if not images:
        continue

    selected = [images[0]]
    if len(images) > 1:
        selected.append(images[len(images) // 2])

    for path in selected:
        with Image.open(path) as img:
            depth = np.asarray(img).copy()

        if depth.ndim != 2:
            raise ValueError(f"Depth bukan 2D: {path}")

        # Status valid masih kandidat, belum terkonfirmasi
        zero_mask = depth == 0
        sentinel_mask = depth == 65535
        candidate_mask = (
            (depth > 0) & (depth < 65535)
        )

        total = depth.size
        candidate = depth[candidate_mask]

        row = {
            "group": group_dir.name,
            "file": path.name,
            "pct_zero": 100 * zero_mask.sum() / total,
            "pct_65535": 100 * sentinel_mask.sum() / total,
            "pct_candidate": 100 * candidate_mask.sum() / total,
            "min_candidate": "",
            "p50_candidate": "",
            "p95_candidate": "",
            "max_candidate": ""
        }

        if candidate.size:
            row["min_candidate"] = int(candidate.min())
            row["p50_candidate"] = float(
                np.percentile(candidate, 50)
            )
            row["p95_candidate"] = float(
                np.percentile(candidate, 95)
            )
            row["max_candidate"] = int(candidate.max())

        results.append(row)

        print(
            f"{group_dir.name:12s}/{path.name:12s} "
            f"zero={row['pct_zero']:6.2f}% "
            f"65535={row['pct_65535']:6.2f}% "
            f"kandidat={row['pct_candidate']:6.2f}% "
            f"p95={row['p95_candidate']}"
        )

# Simpan hasil sebagai CSV
with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 65)
print("RINGKASAN")
print("=" * 65)

print("Jumlah kelompok:", len(set(r["group"] for r in results)))
print("Jumlah sampel:", len(results))

for field in ["pct_zero", "pct_65535", "pct_candidate"]:
    values = [r[field] for r in results]
    print(
        f"{field}: mean={np.mean(values):.2f}%, "
        f"min={np.min(values):.2f}%, "
        f"max={np.max(values):.2f}%"
    )

print("\nHasil disimpan:", OUTPUT)
print("Catatan: status 1–65534 sebagai kandidat valid")
print("belum membuktikan satuan atau keakuratan depth.")
