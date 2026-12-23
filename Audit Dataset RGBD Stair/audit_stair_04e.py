
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset\test"
)

SAMPLES = [0, 5, 35, 37, 81, 121, 131, 132]

# Parameter empiris dari ST04b-3
AX = -611.357666
AY = 610.302246
CX = 321.603821
CY = 233.407471


def read_ply(path):
    with open(path, "rb") as f:
        header = []

        while True:
            raw = f.readline()
            if not raw:
                raise ValueError("Header PLY tidak lengkap")

            line = raw.decode("ascii").strip()
            header.append(line)

            if line == "end_header":
                break

        if "format binary_little_endian 1.0" not in header:
            raise ValueError("Format PLY tidak sesuai")

        expected = [
            "property double x",
            "property double y",
            "property double z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
        ]

        properties = [
            s for s in header if s.startswith("property ")
        ]

        if properties != expected:
            raise ValueError("Properti PLY tidak sesuai")

        vertex_line = next(
            s for s in header
            if s.startswith("element vertex ")
        )
        count = int(vertex_line.split()[-1])

        dtype = np.dtype([
            ("x", "<f8"),
            ("y", "<f8"),
            ("z", "<f8"),
            ("r", "u1"),
            ("g", "u1"),
            ("b", "u1"),
        ])

        cloud = np.fromfile(f, dtype=dtype, count=count)

        if len(cloud) != count:
            raise ValueError("Jumlah vertex tidak cocok")

        return cloud


print("=" * 70)
print("ST04B-4 - VALIDASI SEMUA TITIK PLY")
print("=" * 70)

for sid in SAMPLES:
    print(f"\nSAMPEL {sid}")
    print("-" * 50)

    try:
        with Image.open(
            ROOT / "images" / f"color_{sid}.png"
        ) as im:
            rgb = np.asarray(im.convert("RGB"))

        with Image.open(
            ROOT / "depthes" / f"Depth_{sid}.png"
        ) as im:
            depth = np.asarray(im)

        cloud = read_ply(
            ROOT / "plys" / f"pointcloud_{sid}.ply"
        )

        params = (
            ROOT / "extrinsicses"
            / f"Extrinsics_{sid}.txt"
        ).read_text().split()

        if len(params) != 5:
            raise ValueError("Parameter tidak berjumlah 5")

        A = float(params[1])
        H, W = rgb.shape[:2]

        x = cloud["x"]
        y = cloud["y"]
        z = cloud["z"]

        valid = (
            np.isfinite(x)
            & np.isfinite(y)
            & np.isfinite(z)
            & (np.abs(z) > 1e-6)
        )

        x, y, z = x[valid], y[valid], z[valid]
        good_cloud = cloud[valid]

        # Proyeksi seluruh titik 3D
        u = AX * x / z + CX
        v = AY * y / z + CY

        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)

        inside = (
            (ui >= 0) & (ui < W)
            & (vi >= 0) & (vi < H)
        )

        u, v = u[inside], v[inside]
        ui, vi = ui[inside], vi[inside]
        z = z[inside]
        good_cloud = good_cloud[inside]

        if len(z) == 0:
            print("[PERIKSA] Tidak ada proyeksi valid")
            continue

        # Periksa galat posisi terhadap pusat piksel.
        pixel_error = np.hypot(u - ui, v - vi)

        # Periksa kesesuaian warna RGB dan PLY.
        image_colors = rgb[vi, ui]

        cloud_colors = np.column_stack([
            good_cloud["r"],
            good_cloud["g"],
            good_cloud["b"]
        ])

        color_matches = np.all(
            image_colors == cloud_colors,
            axis=1
        )

        # Periksa titik yang jatuh pada piksel sama.
        pixel_ids = vi * W + ui
        unique_pixels = len(np.unique(pixel_ids))
        collisions = len(pixel_ids) - unique_pixels

        # Hubungan depth dan Z berdasarkan
        # hipotesis konversi pembagi 255.
        raw_depth = depth[vi, ui].astype(float)
        raw_pred = (-z) * 255000.0 / A

        quantized = np.rint(raw_pred)
        quantized_match = quantized == raw_depth

        z_from_png = -raw_depth * A / 255000.0
        depth_error = np.abs(z_from_png - z)

        print("Total PLY        :", len(cloud))
        print("XYZ finite       :", int(valid.sum()))
        print("Dalam gambar     :", len(z))
        print(
            "Di luar gambar   :",
            int(valid.sum() - len(z))
        )
        print("Tabrakan piksel  :", collisions)

        print("\nKONSISTENSI RGB")
        print(
            "Warna cocok      :",
            f"{100 * color_matches.mean():.3f}%"
        )
        print(
            "Median error px  :",
            f"{np.median(pixel_error):.6f}"
        )
        print(
            "P95 error px     :",
            f"{np.percentile(pixel_error, 95):.6f}"
        )

        print("\nKONSISTENSI DEPTH")
        print(
            "Depth 8-bit tepat:",
            f"{100 * quantized_match.mean():.3f}%"
        )
        print(
            "Median |Z error| :",
            f"{np.median(depth_error):.6f}"
        )
        print(
            "P95 |Z error|    :",
            f"{np.percentile(depth_error, 95):.6f}"
        )

    except Exception as exc:
        print("[ERROR]", repr(exc))

print("\n" + "=" * 70)
print("ST04B-4 SELESAI")
print("Belum membuktikan akurasi sensor independen.")
print("Satuan XYZ dan ground truth tetap perlu diverifikasi.")
print("=" * 70)
