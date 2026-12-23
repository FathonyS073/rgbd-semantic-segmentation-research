
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset"
)

SPLITS = ["train", "val", "test"]


def get_depth_path(split, rgb_path):
    if split == "test":
        sample_id = rgb_path.stem.rsplit("_", 1)[-1]
        filename = f"Depth_{sample_id}.png"
    else:
        filename = rgb_path.stem + ".png"

    return ROOT / split / "depthes" / filename


print("=" * 70)
print("AUDIT RGB-D STAIR 03A - FORMAT DAN NILAI DEPTH")
print("=" * 70)

total_checked = 0
total_errors = 0

for split in SPLITS:

    rgb_dir = ROOT / split / "images"

    files = sorted(
        p for p in rgb_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not files:
        print(f"\n[ERROR] Tidak ada RGB pada {split}")
        total_errors += 1
        continue

    # Lima sampel tersebar dari awal sampai akhir
    positions = sorted(set([
        0,
        len(files) // 4,
        len(files) // 2,
        (3 * len(files)) // 4,
        len(files) - 1
    ]))

    print("\n" + "=" * 70)
    print(f"SPLIT: {split.upper()}")
    print(f"Total RGB: {len(files)}")
    print("=" * 70)

    for position in positions:
        rgb_path = files[position]
        depth_path = get_depth_path(split, rgb_path)

        print(f"\nSAMPEL: {rgb_path.stem}")

        if not depth_path.exists():
            print("[ERROR] Depth tidak ditemukan!")
            total_errors += 1
            continue

        try:
            with Image.open(rgb_path) as image:
                rgb_mode = image.mode
                rgb = np.asarray(image)

            with Image.open(depth_path) as image:
                depth_mode = image.mode
                depth_metadata = dict(image.info)
                depth = np.asarray(image)

            print(" RGB:")
            print("   Bentuk :", rgb.shape)
            print("   Mode   :", rgb_mode)
            print("   Dtype  :", rgb.dtype)

            print(" DEPTH:")
            print("   Bentuk :", depth.shape)
            print("   Mode   :", depth_mode)
            print("   Dtype  :", depth.dtype)
            print("   Min    :", depth.min())
            print("   Max    :", depth.max())

            if depth.ndim != 2:
                print(" [PERIKSA] Depth bukan gambar 2D.")
                total_errors += 1
                continue

            if rgb.shape[:2] != depth.shape:
                print(" [PERIKSA] Resolusi RGB-depth berbeda.")
                total_errors += 1
            else:
                print("   Resolusi RGB-depth: COCOK")

            # Statistik nilai raw, belum dikonversi ke meter
            zero_pct = 100 * np.mean(depth == 0)
            max_pct = 100 * np.mean(depth == 65535)

            nonzero = depth[depth > 0]

            print(f"   Depth = 0     : {zero_pct:.2f}%")
            print(f"   Depth = 65535 : {max_pct:.2f}%")

            if nonzero.size:
                print(
                    "   Median nonzero:",
                    float(np.median(nonzero))
                )
                print(
                    "   P95 nonzero   :",
                    float(np.percentile(nonzero, 95))
                )
            else:
                print("   [PERIKSA] Seluruh depth bernilai 0.")

            print(
                "   Metadata PNG:",
                list(depth_metadata.keys())
                if depth_metadata else "(kosong)"
            )

            total_checked += 1

        except Exception as error:
            print(" [ERROR]", repr(error))
            total_errors += 1

print("\n" + "=" * 70)
print("HASIL AUDIT ST03A")
print("=" * 70)

print("Sampel berhasil dibaca :", total_checked)
print("Masalah ditemukan      :", total_errors)

print("\nCATATAN:")
print("- Nilai depth masih dalam satuan asli file.")
print("- Belum diasumsikan sebagai mm atau meter.")
print("- Depth nol belum berarti lubang.")
print("- Pemeriksaan masih berdasarkan sampel.")
print("- Alignment piksel dan kalibrasi belum diuji.")

print("=" * 70)
