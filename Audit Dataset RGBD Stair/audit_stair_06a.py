
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import math

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset"
)

OUT = (
    Path(__file__).resolve().parent
    / "Hasil Audit" / "ST06a_kandidat_N4.png"
)

# Kandidat berdasarkan pemeriksaan kolase awal.
# Belum dinyatakan sebagai label N4 final.
CANDIDATES = [
    ("train", "sh_color_100"),
    ("train", "sh_color_99_r"),
    ("val", "color_204_night_r"),
    ("val", "sh_color_100_l"),
    ("val", "sh_color_98_l"),
    ("test", "color_35"),
    ("test", "color_60"),
    ("test", "color_110"),
]

W, H = 560, 420
COLS = 2
CELL_H = H + 40
ROWS = math.ceil(len(CANDIDATES) / COLS)

sheet = Image.new(
    "RGB", (W * COLS, CELL_H * ROWS), "white"
)
draw = ImageDraw.Draw(sheet)

for idx, (split, name) in enumerate(CANDIDATES):
    folder = ROOT / split / "images"

    matches = [
        p for p in folder.glob(name + ".*")
        if p.suffix.lower() in {".jpg", ".png"}
    ]

    x = (idx % COLS) * W
    y = (idx // COLS) * CELL_H

    draw.text(
        (x + 10, y + 8),
        f"{split}/{name}",
        fill="black"
    )

    if not matches:
        print("[TIDAK DITEMUKAN]", split, name)
        continue

    with Image.open(matches[0]) as img:
        rgb = ImageOps.contain(
            img.convert("RGB"), (W, H)
        )

    sheet.paste(
        rgb,
        (x + (W - rgb.width) // 2, y + 30)
    )

    print("[OK]", split, name)

OUT.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUT)

print("\nDisimpan:", OUT)
print("Periksa arah tangga secara manual.")
print("Belum ada label N4 yang ditetapkan.")
