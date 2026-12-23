
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import numpy as np

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset"
)

OUT = Path(__file__).resolve().parent / "Hasil Audit"
OUT.mkdir(exist_ok=True)

W, H = 240, 190
COLS = 3

def pick_evenly(paths, count):
    paths = sorted(paths)
    if not paths:
        return []
    n = min(count, len(paths))
    if n == 1:
        return paths[:1]
    return [
        paths[round(i * (len(paths) - 1) / (n - 1))]
        for i in range(n)
    ]

def select_samples(split):
    folder = ROOT / split / "images"
    files = [
        p for p in folder.iterdir()
        if p.suffix.lower() in (".jpg", ".png")
    ]

    if split == "test":
        return pick_evenly(files, 12)

    groups = {
        "color": [],
        "park": [],
        "sh_color": [],
        "other": []
    }

    for p in files:
        name = p.stem.lower()
        if name.startswith("sh_color"):
            groups["sh_color"].append(p)
        elif name.startswith("park"):
            groups["park"].append(p)
        elif name.startswith("color"):
            groups["color"].append(p)
        else:
            groups["other"].append(p)

    selected = []
    for group in groups.values():
        selected.extend(pick_evenly(group, 4))

    return selected

def fit_image(im):
    im = ImageOps.contain(im.convert("RGB"), (W, H))
    result = Image.new("RGB", (W, H), "#222222")
    result.paste(
        im, ((W-im.width)//2, (H-im.height)//2)
    )
    return result

def load_panels(split, rgb_path):
    rgb = Image.open(rgb_path).convert("RGB")

    if split == "test":
        number = rgb_path.stem.rsplit("_", 1)[-1]
        depth_path = (
            ROOT / split / "depthes" / f"Depth_{number}.png"
        )
    else:
        depth_path = (
            ROOT / split / "depthes" / (rgb_path.stem + ".png")
        )

    depth = Image.open(depth_path).convert("L")
    depth_panel = fit_image(depth)

    if split in ("train", "val"):
        seg_path = (
            ROOT / split / "segmentations"
            / (rgb_path.stem + ".png")
        )

        mask = np.asarray(Image.open(seg_path).convert("L"))
        colors = np.zeros((*mask.shape, 3), dtype=np.uint8)

        # Hijau = tread, merah = riser
        colors[mask == 255] = [40, 220, 80]
        colors[mask == 128] = [240, 60, 60]

        alpha = Image.fromarray(
            ((mask == 128) | (mask == 255)).astype("uint8") * 105
        )

        overlay = Image.composite(
            Image.fromarray(colors), rgb, alpha
        )
    else:
        overlay = rgb.copy()

    return [
        fit_image(rgb),
        depth_panel,
        fit_image(overlay)
    ]

def create_montage(split):
    selected = select_samples(split)

    if not selected:
        print("[PERIKSA] Tidak ada sampel:", split)
        return

    tile_w = 3 * W + 16
    tile_h = H + 52
    rows = (len(selected) + COLS - 1) // COLS

    sheet = Image.new(
        "RGB",
        (tile_w * COLS, tile_h * rows),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    print(f"\n{split.upper()}: {len(selected)} sampel")

    for i, path in enumerate(selected):
        x = (i % COLS) * tile_w
        y = (i // COLS) * tile_h

        draw.text(
            (x + 6, y + 4),
            f"{split}/{path.stem}",
            fill="black"
        )

        try:
            panels = load_panels(split, path)

            for j, panel in enumerate(panels):
                sheet.paste(
                    panel, (x + j * W, y + 24)
                )

            labels = ["RGB", "DEPTH 8-bit", "SEG Overlay"]
            if split == "test":
                labels[-1] = "RGB (tanpa mask)"

            for j, label in enumerate(labels):
                draw.text(
                    (x + j * W + 5, y + H + 27),
                    label,
                    fill="black"
                )

        except Exception as e:
            print("[ERROR]", path.name, repr(e))

    output_path = OUT / f"ST05_{split}_montage.png"
    sheet.save(output_path)
    print("Disimpan:", output_path)

print("=" * 65)
print("ST05 - AUDIT VISUAL KATEGORI N4")
print("=" * 65)

for split in ["train", "val", "test"]:
    create_montage(split)

print("\nSelesai.")
print("Hijau = stair tread, merah = riser.")
print("Depth masih 8-bit mentah, bukan meter.")
