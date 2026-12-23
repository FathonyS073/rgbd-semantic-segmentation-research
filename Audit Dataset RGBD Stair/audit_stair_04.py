
from pathlib import Path
import numpy as np

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset"
)

SAMPLES = [0, 1, 64, 132]


def read_pcd(path):
    with open(path, "rb") as f:
        header = []

        while True:
            line = f.readline()

            if not line:
                raise ValueError("Header PCD tidak lengkap")

            text = line.decode("ascii").strip()
            header.append(text)

            if text.startswith("DATA "):
                if text != "DATA binary":
                    raise ValueError(
                        f"Format PCD belum didukung: {text}"
                    )
                break

        info = {}
        for item in header:
            parts = item.split()
            if parts:
                info[parts[0]] = parts[1:]

        if (info.get("FIELDS") != ["x", "y", "z", "rgb"]
                or info.get("SIZE") != ["4", "4", "4", "4"]
                or info.get("TYPE") != ["F", "F", "F", "F"]):
            raise ValueError("Struktur PCD tidak sesuai")

        count = int(info["POINTS"][0])

        data = np.fromfile(
            f, dtype="<f4", count=count * 4
        )

    if data.size != count * 4:
        raise ValueError("Jumlah data PCD tidak cocok")

    return data.reshape(-1, 4)[:, :3]


def read_ply(path):
    with open(path, "rb") as f:
        header = []

        while True:
            line = f.readline()

            if not line:
                raise ValueError("Header PLY tidak lengkap")

            text = line.decode("ascii").strip()
            header.append(text)

            if text == "end_header":
                break

        if "format binary_little_endian 1.0" not in header:
            raise ValueError("Format PLY belum didukung")

        expected_properties = [
            "property double x",
            "property double y",
            "property double z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
        ]

        actual_properties = [
            line for line in header
            if line.startswith("property ")
        ]

        if actual_properties != expected_properties:
            raise ValueError("Struktur properti PLY berbeda")

        vertex_line = next(
            line for line in header
            if line.startswith("element vertex ")
        )
        count = int(vertex_line.split()[-1])

        dtype = np.dtype([
            ("x", "<f8"), ("y", "<f8"),
            ("z", "<f8"),
            ("r", "u1"), ("g", "u1"), ("b", "u1")
        ])

        data = np.fromfile(f, dtype=dtype, count=count)

    if len(data) != count:
        raise ValueError("Jumlah data PLY tidak cocok")

    return np.column_stack([
        data["x"], data["y"], data["z"]
    ])


def summarize(name, points):
    valid = np.isfinite(points).all(axis=1)
    xyz = points[valid]

    print(f"\n {name}")
    print(" Total titik  :", len(points))
    print(" Titik valid  :", len(xyz))
    print(" Tidak valid  :", int((~valid).sum()))

    if len(xyz) == 0:
        return

    for axis, i in zip("XYZ", range(3)):
        values = xyz[:, i]
        q = np.percentile(values, [0, 5, 50, 95, 100])

        print(
            f" {axis}: min={q[0]:.4f}, "
            f"P05={q[1]:.4f}, "
            f"median={q[2]:.4f}, "
            f"P95={q[3]:.4f}, "
            f"max={q[4]:.4f}"
        )


print("=" * 70)
print("AUDIT RGB-D STAIR 04A - NILAI POINT CLOUD 3D")
print("=" * 70)

for sample_id in SAMPLES:
    print("\n" + "=" * 70)
    print("SAMPEL:", sample_id)

    pcd_path = (
        ROOT / "test" / "pcds"
        / f"pointcloud_{sample_id}.pcd"
    )
    ply_path = (
        ROOT / "test" / "plys"
        / f"pointcloud_{sample_id}.ply"
    )

    try:
        pcd_xyz = read_pcd(pcd_path)
        ply_xyz = read_ply(ply_path)

        summarize("PCD", pcd_xyz)
        summarize("PLY", ply_xyz)

        if len(pcd_xyz) == len(ply_xyz):
            valid = (
                np.isfinite(pcd_xyz).all(axis=1)
                & np.isfinite(ply_xyz).all(axis=1)
            )

            if np.any(valid):
                distance = np.linalg.norm(
                    pcd_xyz[valid] - ply_xyz[valid],
                    axis=1
                )

                print("\n KONSISTENSI BARIS PCD VS PLY")
                print(
                    " Median selisih XYZ:",
                    float(np.median(distance))
                )
                print(
                    " P95 selisih XYZ   :",
                    float(np.percentile(distance, 95))
                )
                print(
                    " Maks selisih XYZ  :",
                    float(distance.max())
                )
                print(
                    " Catatan: perbandingan mengasumsikan "
                    "urutan titik sama."
                )
        else:
            print("[PERIKSA] Jumlah titik berbeda.")

    except Exception as error:
        print("[ERROR]", repr(error))

print("\n" + "=" * 70)
print("ST04A SELESAI")
print("Satuan XYZ dan ground truth belum dikonfirmasi.")
print("=" * 70)
