
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset"
)

TEST = ROOT / "test"

SAMPLES = [0, 1, 64, 132]

print("=" * 65)
print("AUDIT ST03B - TRANSFORMASI DAN POINT CLOUD")
print("=" * 65)

def show_pcd_header(path):
    print("\nPCD HEADER:")

    with open(path, "rb") as f:
        for _ in range(30):
            line = f.readline()

            if not line:
                break

            decoded = line.decode(
                "ascii", errors="replace"
            ).strip()

            print(" ", decoded)

            if decoded.upper().startswith("DATA "):
                break

def show_ply_header(path):
    print("\nPLY HEADER:")

    with open(path, "rb") as f:
        for _ in range(40):
            line = f.readline()

            if not line:
                break

            decoded = line.decode(
                "ascii", errors="replace"
            ).strip()

            print(" ", decoded)

            if decoded == "end_header":
                break

for sample_id in SAMPLES:
    print("\n" + "=" * 65)
    print(f"SAMPEL TEST: {sample_id}")
    print("=" * 65)

    extrinsics = (
        TEST / "extrinsicses"
        / f"Extrinsics_{sample_id}.txt"
    )

    depth_path = (
        TEST / "depthes"
        / f"Depth_{sample_id}.png"
    )

    pcd = (
        TEST / "pcds"
        / f"pointcloud_{sample_id}.pcd"
    )

    ply = (
        TEST / "plys"
        / f"pointcloud_{sample_id}.ply"
    )

    print("\n[1] TRANSFORMASI")

    if extrinsics.exists():
        content = extrinsics.read_text(
            encoding="utf-8", errors="replace"
        )

        print(content[:3000])
    else:
        print("[ERROR] File transformasi hilang")

    print("\n[2] DEPTH PNG")

    if depth_path.exists():
        with Image.open(depth_path) as img:
            depth = np.asarray(img)
            print("Mode:", img.mode)

        print("Shape:", depth.shape)
        print("Dtype:", depth.dtype)
        print("Min:", depth.min())
        print("Max:", depth.max())

        print(
            "Percentile nonzero:",
            np.percentile(
                depth[depth > 0],
                [5, 50, 95]
            ) if np.any(depth > 0) else "kosong"
        )

    print("\n[3] POINT CLOUD")

    for path in [pcd, ply]:
        if path.exists():
            size_mb = path.stat().st_size / (1024**2)
            print(
                f"{path.suffix.upper()} : "
                f"{size_mb:.2f} MiB"
            )
        else:
            print("[ERROR] Hilang:", path.name)

    if pcd.exists():
        show_pcd_header(pcd)

    if ply.exists():
        show_ply_header(ply)

print("\n" + "=" * 65)
print("AUDIT ST03B SELESAI")
print("=" * 65)
print("Belum dilakukan konversi depth ke meter.")
print("Belum dilakukan RANSAC atau rekonstruksi.")
