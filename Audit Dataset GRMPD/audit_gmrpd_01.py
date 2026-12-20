
from pathlib import Path
from collections import Counter

# Lokasi dataset GMRPD
ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\GMRPD"
)

MODALITIES = ["rgb", "depth_u16", "depth_u8", "label"]

print("=" * 65)
print("AUDIT GMRPD 01 - STRUKTUR DAN PASANGAN FILE")
print("=" * 65)

files = {}
all_valid = True

for modality in MODALITIES:
    folder = ROOT / modality

    if not folder.is_dir():
        print(f"[ERROR] Folder tidak ditemukan: {folder}")
        all_valid = False
        files[modality] = set()
        continue

    # Relative path mempertahankan identitas scene01, pole, dll.
    paths = {
        p.relative_to(folder).with_suffix("").as_posix()
        for p in folder.rglob("*.png")
    }

    files[modality] = paths
    print(f"{modality:12s}: {len(paths):5d} sampel")

# Periksa pasangan file pada empat modalitas
all_keys = set().union(*files.values())
complete_keys = set.intersection(*files.values())

print("\nHASIL PEMERIKSAAN PASANGAN")
print(f"Total identitas sampel : {len(all_keys)}")
print(f"Pasangan lengkap       : {len(complete_keys)}")
print(f"Pasangan tidak lengkap : {len(all_keys - complete_keys)}")

for modality in MODALITIES:
    missing = all_keys - files[modality]
    print(f"Data hilang - {modality:10s}: {len(missing)}")

    if missing:
        all_valid = False
        print("  Contoh:", sorted(missing)[:5])

# Statistik per kelompok scene
print("\nJUMLAH DATA PER KELOMPOK (RGB)")
scene_counts = Counter(
    key.split("/")[0] for key in files["rgb"]
)

for scene, count in sorted(scene_counts.items()):
    print(f"{scene:15s}: {count:4d}")

print("\n" + "=" * 65)

if all_valid and len(all_keys) == len(complete_keys):
    print("[OK] Semua identitas sampel memiliki 4 pasangan.")
else:
    print("[PERIKSA] Ada folder atau pasangan file bermasalah.")

print("=" * 65)
