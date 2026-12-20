
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\GMRPD"
)

SAMPLES = [
    "scene08/0037",
    "scene19/0001",
    "scene23/0084",
    "firehydrant/0061",
    "streetlamp/0024",
]

print("=" * 65)
print("G05 - AUDIT METADATA DAN NILAI DEPTH")
print("=" * 65)

for key in SAMPLES:
    depth_path = ROOT / "depth_u16" / f"{key}.png"
    label_path = ROOT / "label" / f"{key}.png"

    with Image.open(depth_path) as img:
        metadata = dict(img.info)
        depth = np.array(img, dtype=np.uint16)

    with Image.open(label_path) as img:
        label = np.array(img)

    print(f"\nSAMPEL: {key}")
    print("Metadata PNG:", metadata if metadata else "(kosong)")

    masks = {
        "semua": np.ones(depth.shape, dtype=bool),
        "ground_label_1": label == 1,
        "anomaly_label_2": label == 2,
        "unknown_label_0": label == 0,
    }

    for name, region in masks.items():
        total = np.count_nonzero(region)
        if total == 0:
            print(f"  {name}: tidak ada piksel")
            continue

        values = depth[region]

        pct_zero = 100 * np.mean(values == 0)
        pct_max = 100 * np.mean(values == 65535)
        pct_high = 100 * np.mean(
            (values >= 10000) & (values < 65535)
        )

        print(
            f"  {name:17s} "
            f"jumlah={total:7d} "
            f"zero={pct_zero:6.2f}% "
            f"65535={pct_max:6.2f}% "
            f"10000-65534={pct_high:6.2f}%"
        )

print("\nCATATAN:")
print("Angka 10000 hanya batas eksplorasi distribusi.")
print("Bukan ambang fisik validitas depth.")
print("Label ground adalah referensi segmentasi,")
print("bukan ground truth bidang 3D.")
