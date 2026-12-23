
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

            item = line.decode("ascii").strip()
            header.append(item)

            if item == "end_header":
                break

        if "format binary_little_endian 1.0" not in header:
            raise ValueError("Format PLY berbeda")

        expected = [
            "property double x",
            "property double y",
            "property double z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
        ]

        actual = [
            line for line in header
            if line.startswith("property ")
        ]

        if actual != expected:
            raise ValueError("Struktur PLY tidak sesuai")

        count = int(next(
            line.split()[-1]
            for line in header
            if line.startswith("element vertex ")
        ))

        dtype = np.dtype([
            ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
            ("r", "u1"), ("g", "u1"), ("b", "u1")
        ])

        data = np.fromfile(f, dtype=dtype, count=count)

        if len(data) != count:
            raise ValueError("Jumlah titik tidak sesuai")

        return data


def encode_rgb(arr):
    a = np.asarray(arr, dtype=np.uint32).reshape(-1, 3)

    return (
        (a[:, 0] << 16)
        | (a[:, 1] << 8)
        | a[:, 2]
    )


def match_unique_colors(rgb, cloud):
    image_codes = encode_rgb(rgb)

    cloud_rgb = np.column_stack([
        cloud["r"], cloud["g"], cloud["b"]
    ])
    cloud_codes = encode_rgb(cloud_rgb)

    iv, ii, ic = np.unique(
        image_codes,
        return_index=True,
        return_counts=True
    )
    pv, pi, pc = np.unique(
        cloud_codes,
        return_index=True,
        return_counts=True
    )

    keep_i = ic == 1
    keep_p = pc == 1

    _, a, b = np.intersect1d(
        iv[keep_i],
        pv[keep_p],
        return_indices=True
    )

    return ii[keep_i][a], pi[keep_p][b]


def fit_projection(features, pixels):
    return np.linalg.lstsq(features, pixels, rcond=None)[0]


def pixel_errors(features, pixels, matrix):
    predicted = features @ matrix
    return np.linalg.norm(predicted - pixels, axis=1)


print("=" * 68)
print("ST04B-3 - AUDIT KONSISTENSI PROYEKSI 3D KE RGB")
print("=" * 68)

rng = np.random.default_rng(42)

for sid in SAMPLES:
    print(f"\nSAMPEL {sid}")
    print("-" * 48)

    try:
        with Image.open(
            ROOT / "images" / f"color_{sid}.png"
        ) as im:
            rgb = np.asarray(im.convert("RGB"))

        cloud = read_ply(
            ROOT / "plys" / f"pointcloud_{sid}.ply"
        )

        img_ids, cloud_ids = match_unique_colors(rgb, cloud)

        height, width = rgb.shape[:2]

        xyz = np.column_stack([
            cloud["x"][cloud_ids],
            cloud["y"][cloud_ids],
            cloud["z"][cloud_ids]
        ])

        valid = (
            np.isfinite(xyz).all(axis=1)
            & (np.abs(xyz[:, 2]) > 0.2)
        )

        xyz = xyz[valid]
        img_ids = img_ids[valid]

        if len(xyz) < 100:
            print("[PERIKSA] Korespondensi kurang dari 100")
            continue

        u = img_ids % width
        v = img_ids // width

        pixels = np.column_stack([u, v]).astype(float)

        # Model proyeksi empiris.
        # Tidak mengasumsikan orientasi sumbu kamera.
        z = xyz[:, 2]

        features = np.column_stack([
            xyz[:, 0] / z,
            xyz[:, 1] / z,
            np.ones(len(z))
        ])

        order = rng.permutation(len(z))
        boundary = int(len(z) * 0.75)

        train_ids = order[:boundary]
        test_ids = order[boundary:]

        train_x = features[train_ids]
        train_y = pixels[train_ids]

        # Estimasi awal dan penolakan outlier sederhana.
        inliers = np.ones(len(train_x), dtype=bool)

        for _ in range(4):
            matrix = fit_projection(
                train_x[inliers],
                train_y[inliers]
            )

            errors = pixel_errors(
                train_x, train_y, matrix
            )

            med = float(np.median(errors[inliers]))
            mad = float(
                np.median(np.abs(errors[inliers] - med))
            )

            threshold = max(2.0, med + 3 * 1.4826 * mad)
            new_inliers = errors <= threshold

            if np.count_nonzero(new_inliers) < 50:
                break

            inliers = new_inliers

        matrix = fit_projection(
            train_x[inliers],
            train_y[inliers]
        )

        test_error = pixel_errors(
            features[test_ids],
            pixels[test_ids],
            matrix
        )

        print("Korespondensi :", len(z))
        print("Training      :", len(train_ids))
        print("Testing       :", len(test_ids))
        print("Inlier fit    :", int(inliers.sum()))

        print("\nMatriks proyeksi empiris:")
        print(matrix)

        print("\nGalat reproyeksi pada testing:")
        print(
            " Median :", round(
                float(np.median(test_error)), 3
            ), "piksel"
        )
        print(
            " P95    :", round(
                float(np.percentile(test_error, 95)), 3
            ), "piksel"
        )
        print(
            " <= 2 px:", round(
                100 * float(np.mean(test_error <= 2)), 2
            ), "%"
        )
        print(
            " <= 5 px:", round(
                100 * float(np.mean(test_error <= 5)), 2
            ), "%"
        )

    except Exception as exc:
        print("[ERROR]", repr(exc))

print("\n" + "=" * 68)
print("ST04B-3 SELESAI")
print("Model ini empiris, bukan intrinsik kamera resmi.")
print("Tidak membuktikan satuan XYZ maupun akurasi sensor.")
print("=" * 68)
