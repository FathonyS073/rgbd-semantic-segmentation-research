
from pathlib import Path
from collections import defaultdict, Counter
import re

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset"
)

SPLITS = {
    "train": [
        "images", "depthes",
        "labels", "segmentations"
    ],
    "val": [
        "images", "depthes",
        "labels", "segmentations"
    ],
    "test": [
        "images", "depthes",
        "extrinsicses", "pcds", "plys"
    ]
}

def get_key(path, split):
    stem = path.stem

    if split in ("train", "val"):
        # Nama lengkap tanpa ekstensi.
        return stem

    # Untuk test:
    # color_0 -> 0
    # Depth_0 -> 0
    # pointcloud_0 -> 0
    match = re.search(r"_(\d+)$", stem)

    if match:
        return match.group(1)

    return None


print("=" * 70)
print("AUDIT RGB-D STAIR 02B - VERIFIKASI PASANGAN")
print("=" * 70)

all_ok = True

for split, modalities in SPLITS.items():
    print(f"\n{'=' * 60}")
    print(f"SPLIT: {split.upper()}")
    print("=" * 60)

    indexes = {}

    for modality in modalities:
        folder = ROOT / split / modality

        if not folder.is_dir():
            print(f"[ERROR] Folder tidak ditemukan: {folder}")
            indexes[modality] = {}
            all_ok = False
            continue

        files = sorted(
            p for p in folder.iterdir()
            if p.is_file()
        )

        mapping = defaultdict(list)
        no_key = []

        for path in files:
            key = get_key(path, split)

            if key is None:
                no_key.append(path.name)
            else:
                mapping[key].append(path.name)

        duplicates = {
            key: names
            for key, names in mapping.items()
            if len(names) > 1
        }

        indexes[modality] = dict(mapping)

        print(f"\n{modality}")
        print(" Jumlah file       :", len(files))
        print(" Identitas unik    :", len(mapping))
        print(" Duplikat identitas:", len(duplicates))
        print(" Tanpa identitas   :", len(no_key))
        print(" Format           :", dict(
            Counter(p.suffix.lower() for p in files)
        ))

        if duplicates:
            all_ok = False
            print(" Contoh duplikat:")
            for key, names in list(duplicates.items())[:5]:
                print("  ", key, "->", names)

        if no_key:
            all_ok = False
            print(" Contoh tanpa identitas:", no_key[:5])

    rgb = set(indexes["images"].keys())

    print("\nPEMERIKSAAN PASANGAN DENGAN RGB")

    for modality in modalities[1:]:
        current = set(indexes[modality].keys())

        matched = rgb & current
        missing = sorted(rgb - current)
        extra = sorted(current - rgb)

        print(f"\n{modality}")
        print(" Pasangan cocok  :", len(matched))
        print(" RGB tanpa data :", len(missing))
        print(" Data tanpa RGB :", len(extra))

        if missing:
            all_ok = False
            print(" Contoh tidak ada:", missing[:5])

        if extra:
            all_ok = False
            print(" Contoh tanpa RGB:", extra[:5])

    # Tampilkan contoh satu pasangan lengkap.
    if rgb:
        first_key = sorted(rgb)[0]

        print("\nCONTOH PASANGAN:")
        print(" Identitas:", first_key)

        for modality in modalities:
            names = indexes[modality].get(first_key, [])
            print(f" {modality:16s}:", names)

print("\n" + "=" * 70)
print("HASIL AUDIT ST02B")
print("=" * 70)

if all_ok:
    print("[OK] Identitas file dan pasangan lengkap.")
else:
    print("[PERIKSA] Masih ada ketidaksesuaian.")

print("\nCatatan:")
print("- Audit berdasarkan identitas nama file.")
print("- Isi file belum diuji.")
print("- Alignment RGB-depth belum diuji.")
print("- Kalibrasi belum diverifikasi.")
print("- Kategori N4 belum diverifikasi.")
