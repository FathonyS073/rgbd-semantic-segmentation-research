
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\GMRPD"
)

MODALITIES = ["rgb", "depth_u16", "depth_u8", "label"]

print("=" * 65)
print("AUDIT GMRPD 02 - FORMAT DAN RESOLUSI DATA")
print("=" * 65)

files = {}
stats = {}
errors = []

# BAGIAN 1: Mengumpulkan lokasi seluruh file
for modality in MODALITIES:
    folder = ROOT / modality

    files[modality] = {
        p.relative_to(folder).with_suffix("").as_posix(): p
        for p in folder.rglob("*.png")
    }

# BAGIAN 2: Memeriksa seluruh PNG
for modality in MODALITIES:

    sizes = Counter()
    modes = Counter()

    for key, path in files[modality].items():
        try:
            with Image.open(path) as img:
                sizes[img.size] += 1
                modes[img.mode] += 1

                # Periksa integritas PNG
                img.verify()

        except Exception as e:
            errors.append((modality, key, str(e)))

    stats[modality] = {
        "sizes": sizes,
        "modes": modes
    }

    print(f"\n[{modality.upper()}]")
    print("Jumlah file:", len(files[modality]))
    print("Resolusi:", dict(sizes))
    print("Mode gambar:", dict(modes))

# BAGIAN 3: Memeriksa kesesuaian resolusi
print("\n" + "=" * 65)
print("KESESUAIAN DIMENSI ANTARMODALITAS")
print("=" * 65)

keys = sorted(set.intersection(
    *(set(files[m]) for m in MODALITIES)
))

different_sizes = []

for key in keys:
    try:
        dimensions = {}

        for modality in MODALITIES:
            with Image.open(files[modality][key]) as img:
                dimensions[modality] = img.size

        if len(set(dimensions.values())) > 1:
            different_sizes.append((key, dimensions))

    except Exception as e:
        errors.append(("comparison", key, str(e)))

print("Sampel dibandingkan:", len(keys))
print("Dimensi berbeda:", len(different_sizes))

for item in different_sizes[:5]:
    print("Contoh perbedaan:", item)

# BAGIAN 4: Membaca beberapa sampel nyata
print("\n" + "=" * 65)
print("INSPEKSI PIXEL PADA SAMPEL")
print("=" * 65)

# Ambil contoh dari beberapa bagian dataset
sample_keys = [
    keys[i] for i in sorted(set([
        0,
        len(keys) // 4,
        len(keys) // 2,
        3 * len(keys) // 4,
        len(keys) - 1
    ]))
] if keys else []

for key in sample_keys:
    print(f"\nSampel: {key}")

    for modality in MODALITIES:
        try:
            with Image.open(files[modality][key]) as img:
                arr = np.array(img)

            print(
                f"  {modality:10s} "
                f"shape={str(arr.shape):18s} "
                f"dtype={str(arr.dtype):8s} "
                f"min={arr.min()} max={arr.max()}"
            )

            if modality == "label":
                values = np.unique(arr)
                print("  Nilai label:", values.tolist()[:30])

            if modality == "depth_u16":
                valid = arr[arr > 0]
                percentage = 100 * valid.size / arr.size

                print(
                    f"  Depth nonzero: {percentage:.2f}%"
                )

        except Exception as e:
            errors.append((modality, key, str(e)))

# BAGIAN 5: Ringkasan hasil audit
print("\n" + "=" * 65)
print("RINGKASAN G02")
print("=" * 65)

print("Jumlah error pembacaan:", len(errors))

for error in errors[:10]:
    print("ERROR:", error)

print("Sampel beda dimensi:", len(different_sizes))

if not errors:
    print("[OK] Tidak ditemukan error pembacaan PNG.")
else:
    print("[PERIKSA] Ada file yang bermasalah.")

print("\nAudit G02 selesai.")
