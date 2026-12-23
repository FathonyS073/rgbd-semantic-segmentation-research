
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset"
)

TEST = ROOT / "test"

# Kandidat N4 dari hasil seleksi visual sebelumnya
SAMPLES = [5, 35, 37, 81, 121, 131]


def read_ply(path):
    """Baca PLY sesuai struktur hasil audit ST03b."""
    with open(path, "rb") as f:
        header = []

        while True:
            line = f.readline()
            if not line:
                raise ValueError("Header PLY tidak lengkap")

            line = line.decode("ascii").strip()
            header.append(line)

            if line == "end_header":
                break

        if "format binary_little_endian 1.0" not in header:
            raise ValueError("Format PLY tidak didukung")

        expected = [
            "property double x",
            "property double y",
            "property double z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
        ]

        actual = [
            item for item in header
            if item.startswith("property ")
        ]

        if actual != expected:
            raise ValueError("Struktur PLY berbeda")

        count_line = next(
            item for item in header
            if item.startswith("element vertex ")
        )
        count = int(count_line.split()[-1])

        dtype = np.dtype([
            ("x", "<f8"),
            ("y", "<f8"),
            ("z", "<f8"),
            ("r", "u1"),
            ("g", "u1"),
            ("b", "u1"),
        ])

        points = np.fromfile(
            f, dtype=dtype, count=count
        )

    if len(points) != count:
        raise ValueError("Jumlah titik tidak cocok")

    return points


def rgb_codes(rgb):
    """Ubah warna RGB menjadi kode integer 24-bit."""
    rgb = np.asarray(rgb, dtype=np.uint32).reshape(-1, 3)

    return (
        (rgb[:, 0] << 16)
        | (rgb[:, 1] << 8)
        | rgb[:, 2]
    )


def match_colors(image, points):
    """
    Cocokkan warna yang muncul tepat satu kali
    pada gambar dan tepat satu kali pada PLY.
    """
    img_codes = rgb_codes(image)

    ply_rgb = np.column_stack([
        points["r"],
        points["g"],
        points["b"],
    ])
    ply_codes = rgb_codes(ply_rgb)

    i_values, i_first, i_count = np.unique(
        img_codes,
        return_index=True,
        return_counts=True,
    )

    p_values, p_first, p_count = np.unique(
        ply_codes,
        return_index=True,
        return_counts=True,
    )

    unique_i = i_count == 1
    unique_p = p_count == 1

    i_keys = i_values[unique_i]
    p_keys = p_values[unique_p]

    i_indices = i_first[unique_i]
    p_indices = p_first[unique_p]

    shared, ii, pp = np.intersect1d(
        i_keys, p_keys,
        assume_unique=True,
        return_indices=True,
    )

    return i_indices[ii], p_indices[pp], len(shared)


def audit_sample(sample_id):
    rgb_path = TEST / "images" / f"color_{sample_id}.png"
    depth_path = TEST / "depthes" / f"Depth_{sample_id}.png"
    ply_path = TEST / "plys" / f"pointcloud_{sample_id}.ply"
    ext_path = (
        TEST / "extrinsicses"
        / f"Extrinsics_{sample_id}.txt"
    )

    print("\n" + "=" * 65)
    print("SAMPEL:", sample_id)
    print("=" * 65)

    with Image.open(rgb_path) as img:
        rgb = np.asarray(img.convert("RGB"))

    with Image.open(depth_path) as img:
        depth = np.asarray(img)

    points = read_ply(ply_path)

    print("RGB shape    :", rgb.shape)
    print("Depth shape  :", depth.shape)
    print("Depth dtype  :", depth.dtype)
    print("Jumlah PLY   :", len(points))

    # Baca parameter, tanpa menebak maknanya.
    values = ext_path.read_text(
        encoding="utf-8"
    ).split()

    print("Transformasi :", values)
    print("Jumlah nilai :", len(values))

    pixel_idx, point_idx, count = match_colors(
        rgb, points
    )

    print("\nKORESPONDENSI WARNA RGB-PLY")
    print("Warna unik cocok:", count)
    print(
        "Persentase dari titik PLY:",
        f"{100 * count / len(points):.2f}%"
    )

    if count < 100:
        print(
            "[BELUM CUKUP] Korespondensi warna "
            "terlalu sedikit."
        )
        return

    # Depth pada piksel RGB yang warnanya cocok.
    raw_depth = depth.reshape(-1)[pixel_idx].astype(float)

    # Koordinat Z pada titik PLY yang cocok.
    z = np.asarray(points["z"][point_idx], dtype=float)

    valid = (
        np.isfinite(raw_depth)
        & np.isfinite(z)
        & (raw_depth > 0)
    )

    d = raw_depth[valid]
    z = z[valid]

    print("\nPASANGAN NUMERIK")
    print("Jumlah valid:", len(d))

    if len(d) < 100 or np.std(d) < 1:
        print("[BELUM CUKUP] Variasi depth tidak memadai.")
        return

    print(
        "Raw depth P05/P50/P95:",
        np.percentile(d, [5, 50, 95])
    )
    print(
        "Z PLY P05/P50/P95:",
        np.percentile(z, [5, 50, 95])
    )

    correlation = np.corrcoef(d, z)[0, 1]

    if not np.isfinite(correlation) or np.std(z) < 1e-9:
        print("[PERIKSA] Korelasi tidak dapat dihitung.")
        return

    # Uji apakah terdapat hubungan linear.
    slope, intercept = np.polyfit(d, z, 1)

    predicted = slope * d + intercept

    denominator = np.sum((z - z.mean()) ** 2)
    r2 = (
        1 - np.sum((z - predicted) ** 2) / denominator
        if denominator > 0 else float("nan")
    )

    residual = np.abs(z - predicted)

    print("\nUJI HUBUNGAN DEPTH 8-BIT DAN Z")
    print(f"Korelasi     : {correlation:.5f}")
    print(f"Slope        : {slope:.8f}")
    print(f"Intercept    : {intercept:.8f}")
    print(f"R-squared    : {r2:.5f}")
    print(f"Median residu: {np.median(residual):.6f}")
    print(f"P95 residu   : {np.percentile(residual, 95):.6f}")

    print("\nCATATAN:")
    print("- Hubungan linear hanya diuji secara empiris.")
    print("- Slope bukan otomatis skala fisik resmi.")
    print("- Warna sama belum menjamin piksel ter-align.")
    print("- Perlu validasi lanjutan sebelum dipakai.")


print("=" * 65)
print("ST04B-1 - HUBUNGAN RGB, DEPTH, DAN POINT CLOUD")
print("=" * 65)

for sample_id in SAMPLES:
    try:
        audit_sample(sample_id)
    except Exception as exc:
        print(
            f"[ERROR] Sampel {sample_id}:",
            repr(exc)
        )

print("\n" + "=" * 65)
print("ST04B-1 SELESAI")
print("Kalibrasi metrik belum dinyatakan valid.")
print("=" * 65)
