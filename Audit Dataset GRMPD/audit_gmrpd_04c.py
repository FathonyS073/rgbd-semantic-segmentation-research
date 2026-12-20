
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import pandas as pd
import math

ROOT = Path(
    r"D:\Magister UB Filkom\Prepare M.kom"
    r"\Computer Vision\dataset\GMRPD"
)

AUDIT = Path(__file__).resolve().parent
CSV_INPUT = AUDIT / "hasil_g04b" / "distribusi_label_semua.csv"
OUT = AUDIT / "hasil_g04c"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(CSV_INPUT)

selected = []

for group, group_df in df.groupby("group", sort=True):
    group_df = group_df.sort_values("file").reset_index(drop=True)

    # Pilih awal, tengah, dan anomali terbesar
    candidates = [
        group_df.iloc[0],
        group_df.iloc[len(group_df) // 2],
        group_df.loc[group_df["anomaly_pct"].idxmax()]
    ]

    seen = set()

    for row in candidates:
        if row["file"] in seen:
            continue

        seen.add(row["file"])
        selected.append({
            "group": group,
            "file": row["file"],
            "anomaly_pct": row["anomaly_pct"],
            "kategori_manual": "",
            "contoh_objek": "",
            "catatan": ""
        })

review = pd.DataFrame(selected)
review.to_csv(
    OUT / "template_audit_kategori.csv",
    index=False,
    encoding="utf-8-sig"
)

# Buat katalog per halaman
COLS = 4
ROWS = 5
PER_PAGE = COLS * ROWS
TW, TH = 320, 180
CAPTION_H = 38

pages = math.ceil(len(selected) / PER_PAGE)

for page in range(pages):
    subset = selected[
        page * PER_PAGE:(page + 1) * PER_PAGE
    ]

    canvas = Image.new(
        "RGB",
        (COLS * TW, ROWS * (TH + CAPTION_H)),
        "white"
    )
    draw = ImageDraw.Draw(canvas)

    for i, record in enumerate(subset):
        path = (
            ROOT / "rgb"
            / record["group"]
            / record["file"]
        )

        with Image.open(path) as img:
            thumb = ImageOps.fit(
                img.convert("RGB"), (TW, TH)
            )

        x = (i % COLS) * TW
        y = (i // COLS) * (TH + CAPTION_H)

        canvas.paste(thumb, (x, y))

        caption = (
            f"{record['group']}/{record['file']} "
            f"anomali={record['anomaly_pct']:.1f}%"
        )
        draw.text(
            (x + 5, y + TH + 7),
            caption,
            fill="black"
        )

    filepath = OUT / f"katalog_kategori_{page+1:02d}.png"
    canvas.save(filepath)
    print("Disimpan:", filepath)

print("\nJumlah gambar terpilih:", len(selected))
print("Jumlah halaman katalog:", pages)
print("Template audit:", OUT / "template_audit_kategori.csv")
