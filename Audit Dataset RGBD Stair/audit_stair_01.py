
from pathlib import Path
from collections import Counter, defaultdict
import os

# ==================================================
# KONFIGURASI PATH
# ==================================================

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset"
)

# ==================================================
# AUDIT 01 - INVENTARIS DATASET
# ==================================================

print("=" * 70)
print("AUDIT RGB-D STAIR 01 - STRUKTUR DATASET")
print("=" * 70)

print("\nLOKASI DATASET:")
print(ROOT)

if not ROOT.is_dir():
    raise SystemExit(
        "\n[ERROR] Folder dataset tidak ditemukan. "
        "Periksa kembali path."
    )

# 1. ISI FOLDER UTAMA
print("\n[1] ISI FOLDER UTAMA")

top_items = sorted(
    ROOT.iterdir(),
    key=lambda p: (not p.is_dir(), p.name.lower())
)

for item in top_items[:60]:
    tipe = "DIR " if item.is_dir() else "FILE"
    print(f" [{tipe}] {item.name}")

if len(top_items) > 60:
    print(f" ... {len(top_items) - 60} item lainnya")

# 2. SCAN SELURUH FILE
print("\n[2] MEMINDAI DATASET...")

extensions = Counter()
top_folder_counts = Counter()
examples = defaultdict(list)
folder_structure = []
archives = []

total_files = 0
total_folders = 0
total_bytes = 0

for current, dirs, files in os.walk(ROOT):
    dirs.sort()
    files.sort()

    current_path = Path(current)
    relative_dir = current_path.relative_to(ROOT)

    total_folders += 1

    # Tampilkan struktur maksimal 3 tingkat
    if len(relative_dir.parts) <= 3:
        if len(folder_structure) < 100:
            folder_structure.append(str(relative_dir))

    for filename in files:
        path = current_path / filename
        relative = path.relative_to(ROOT)

        ext = path.suffix.lower() or "(tanpa ekstensi)"

        total_files += 1
        extensions[ext] += 1

        if relative.parts:
            group = relative.parts[0]
            top_folder_counts[group] += 1

        if len(examples[ext]) < 4:
            examples[ext].append(str(relative))

        if ext in {".zip", ".rar", ".7z", ".tar", ".gz"}:
            if len(archives) < 20:
                archives.append(str(relative))

        try:
            total_bytes += path.stat().st_size
        except OSError:
            print("[PERINGATAN] Tidak bisa membaca ukuran:", relative)

# 3. RINGKASAN
print("\n[3] RINGKASAN DATASET")

print("Jumlah folder:", total_folders)
print("Jumlah file  :", total_files)
print("Ukuran file  :", round(total_bytes / (1024 ** 3), 2), "GiB")

print("\n[4] DISTRIBUSI FORMAT FILE")

for ext, count in extensions.most_common():
    print(f" {ext:18s}: {count}")

print("\n[5] JUMLAH FILE PER FOLDER UTAMA")

for folder, count in top_folder_counts.most_common(30):
    print(f" {folder:40s}: {count}")

print("\n[6] STRUKTUR DIREKTORI")

for directory in folder_structure:
    print(" -", directory)

print("\n[7] CONTOH FILE PER FORMAT")

for ext, paths in sorted(examples.items()):
    print(f"\n FORMAT: {ext}")
    for item in paths:
        print("  -", item)

# 4. INFORMASI ARSIP
print("\n[8] PEMERIKSAAN ARSIP")

if archives:
    print("Ditemukan file arsip:")
    for name in archives:
        print(" -", name)

    print(
        "\n[CATATAN] Periksa apakah data di dalam "
        "arsip sudah diekstrak."
    )
else:
    print("Tidak ditemukan file arsip yang dikenali.")

# 5. PANDUAN AUDIT BERIKUTNYA
print("\n[9] IDENTIFIKASI FORMAT")

image_extensions = {".png", ".jpg", ".jpeg", ".bmp"}
pointcloud_extensions = {".pcd", ".ply"}
annotation_extensions = {".json", ".xml", ".txt", ".csv", ".mat"}

image_count = sum(extensions[e] for e in image_extensions)
pc_count = sum(extensions[e] for e in pointcloud_extensions)
annotation_count = sum(
    extensions[e] for e in annotation_extensions
)

print("File gambar terdeteksi     :", image_count)
print("File point cloud terdeteksi:", pc_count)
print("File anotasi/metadata      :", annotation_count)

print("\n" + "=" * 70)
print("AUDIT ST01 SELESAI")
print("=" * 70)

print("Catatan:")
print("- Program tidak mengubah file dataset.")
print("- Format RGB, depth, dan label belum diverifikasi.")
print("- Kalibrasi dan satuan depth belum diverifikasi.")
print("- Kategori N4 belum dinyatakan terpenuhi.")
