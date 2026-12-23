
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import math

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\RGB-D stair dataset"
)

OUT = (
    Path(__file__).resolve().parent
    / "Hasil Audit" / "ST06c_Test"
)
OUT.mkdir(parents=True, exist_ok=True)

FILES = sorted(
    (ROOT / "test" / "images").glob("color_*.png"),
    key=lambda p: int(p.stem.split("_")[-1])
)

COLS = 4
ROWS = 6
PER_PAGE = COLS * ROWS

W, H = 280, 210
CELL_H = H + 35

pages = math.ceil(len(FILES) / PER_PAGE)

for page in range(pages):
    selected = FILES[
        page * PER_PAGE:(page + 1) * PER_PAGE
    ]

    sheet = Image.new(
        "RGB",
        (COLS * W, ROWS * CELL_H),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for i, path in enumerate(selected):
        x = (i % COLS) * W
        y = (i // COLS) * CELL_H

        with Image.open(path) as im:
            img = ImageOps.contain(
                im.convert("RGB"),
                (W - 10, H - 10)
            )

        sheet.paste(
            img,
            (x + (W - img.width) // 2,
             y + 25)
        )

        draw.text(
            (x + 10, y + 6),
            path.stem,
            fill="black"
        )

    output = OUT / f"test_page_{page + 1:02d}.png"
    sheet.save(output)
    print("[OK]", output.name)

print("\nTotal gambar:", len(FILES))
print("Total kolase:", pages)
print("Lokasi:", OUT)
print("Belum ada klasifikasi N4 otomatis.")
