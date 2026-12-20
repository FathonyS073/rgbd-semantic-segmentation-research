
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\GMRPD"
)

SAMPLES = [
    "scene08/0037",
    "scene19/0001",
    "scene23/0084",
    "firehydrant/0061"
]

OUT = Path(__file__).resolve().parent / "visualisasi_g03b"
OUT.mkdir(exist_ok=True)

for key in SAMPLES:
    rgb_path = ROOT / "rgb" / f"{key}.png"
    depth_path = ROOT / "depth_u16" / f"{key}.png"

    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    depth = np.array(Image.open(depth_path))

    print(f"\nSAMPEL: {key}")
    print("Minimum:", depth.min())
    print("Maksimum:", depth.max())

    unique, counts = np.unique(depth, return_counts=True)
    top_idx = np.argsort(counts)[-10:][::-1]

    print("10 nilai paling sering muncul:")
    for i in top_idx:
        print(f"  {int(unique[i]):6d}: {int(counts[i]):8d} piksel")

    for low, high in [
        (0, 1),
        (1, 10000),
        (10000, 20000),
        (20000, 60000),
        (60000, 65535),
        (65535, 65536)
    ]:
        count = np.count_nonzero(
            (depth >= low) & (depth < high)
        )
        print(
            f"  [{low}, {high}): "
            f"{100 * count / depth.size:.2f}%"
        )

    # Menampilkan nilai mentah tanpa menganggapnya meter
    display = depth.astype(float)
    display[(depth == 0) | (depth == 65535)] = np.nan

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].imshow(rgb)
    axes[0].set_title("RGB")

    im = axes[1].imshow(display, cmap="viridis")
    axes[1].set_title("Depth mentah (uint16)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)

    axes[2].hist(
        depth[(depth > 0) & (depth < 65535)],
        bins=100
    )
    axes[2].set_title("Histogram depth mentah")
    axes[2].set_xlabel("Nilai uint16")

    for ax in axes[:2]:
        ax.axis("off")

    fig.tight_layout()

    output = OUT / (key.replace("/", "_") + ".png")
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print("Gambar disimpan:", output)

print("\nAudit G03b selesai.")
