
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset\test"
)

SAMPLES = [5, 35, 37, 81, 121, 131]


def read_ply(path):
    with open(path, "rb") as f:
        header = []

        while True:
            line = f.readline()
            if not line:
                raise ValueError("Header PLY tidak lengkap")

            s = line.decode("ascii").strip()
            header.append(s)

            if s == "end_header":
                break

        count = int(next(
            x.split()[-1] for x in header
            if x.startswith("element vertex ")
        ))

        dtype = np.dtype([
            ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
            ("r", "u1"), ("g", "u1"), ("b", "u1")
        ])

        points = np.fromfile(f, dtype=dtype, count=count)

    if len(points) != count:
        raise ValueError("Jumlah titik PLY tidak sesuai")

    return points


def encode_rgb(colors):
    a = np.asarray(colors, dtype=np.uint32).reshape(-1, 3)
    return (a[:, 0] << 16) | (a[:, 1] << 8) | a[:, 2]


def unique_matches(rgb, points):
    img_codes = encode_rgb(rgb)

    pc_colors = np.column_stack([
        points["r"], points["g"], points["b"]
    ])
    pc_codes = encode_rgb(pc_colors)

    iv, ii, ic = np.unique(
        img_codes, return_index=True, return_counts=True
    )
    pv, pi, pc = np.unique(
        pc_codes, return_index=True, return_counts=True
    )

    img_unique = ic == 1
    pc_unique = pc == 1

    shared, a, b = np.intersect1d(
        iv[img_unique],
        pv[pc_unique],
        return_indices=True
    )

    return ii[img_unique][a], pi[pc_unique][b]


print("=" * 70)
print("ST04B-2 - VALIDASI HIPOTESIS SKALA DEPTH")
print("=" * 70)

for sid in SAMPLES:
    rgb_path = ROOT / "images" / f"color_{sid}.png"
    depth_path = ROOT / "depthes" / f"Depth_{sid}.png"
    ply_path = ROOT / "plys" / f"pointcloud_{sid}.ply"
    ext_path = ROOT / "extrinsicses" / f"Extrinsics_{sid}.txt"

    print(f"\nSAMPEL {sid}")

    try:
        with Image.open(rgb_path) as im:
            rgb = np.asarray(im.convert("RGB"))

        with Image.open(depth_path) as im:
            depth = np.asarray(im)

        points = read_ply(ply_path)

        params = [
            float(x) for x in ext_path.read_text().split()
        ]

        if len(params) != 5:
            raise ValueError("Format transformasi bukan 5 angka")

        A = params[1]

        pixel_ids, point_ids = unique_matches(rgb, points)

        d = depth.reshape(-1)[pixel_ids].astype(float)
        z = np.asarray(points["z"][point_ids], dtype=float)

        valid = (d > 0) & np.isfinite(z)
        d, z = d[valid], z[valid]

        if len(d) < 100:
            print("[PERIKSA] Korespondensi terlalu sedikit")
            continue

        slope_fit, intercept_fit = np.polyfit(d, z, 1)

        # Dua kemungkinan kuantisasi 8-bit
        for denominator in [255, 256]:
            slope_hyp = -A / (denominator * 1000)
            z_pred = d * slope_hyp

            error = np.abs(z_pred - z)

            print(f"  Hipotesis denominator = {denominator}")
            print(f"  Slope hipotesis : {slope_hyp:.8f}")
            print(f"  Median |error| : {np.median(error):.6f}")
            print(f"  P95 |error|    : {np.percentile(error, 95):.6f}")

        print(f"  Jumlah pasangan : {len(d)}")
        print(f"  Slope hasil fit : {slope_fit:.8f}")
        print(f"  Intercept fit   : {intercept_fit:.8f}")

        ratio = (
            slope_fit / (-A / (255 * 1000))
        )
        print(f"  Rasio slope    : {ratio:.6f}")

    except Exception as e:
        print("[ERROR]", repr(e))

print("\n" + "=" * 70)
print("AUDIT SELESAI")
print("Keterangan:")
print("- Satuan XYZ belum dikonfirmasi secara independen.")
print("- Rumus yang diuji masih hipotesis.")
print("- Kecocokan dengan PLY bukan bukti akurasi sensor.")
print("=" * 70)
