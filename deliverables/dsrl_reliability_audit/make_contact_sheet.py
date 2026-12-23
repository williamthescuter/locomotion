from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(r"<workspace>\deliverables\dsrl_reliability_audit")
paths = sorted((root / "screenshots").glob("*.png"), key=lambda p: int(p.stem.split("-")[-1]))
if len(paths) != 15:
    raise RuntimeError(f"Expected 15 screenshots, found {len(paths)}")

thumb_w, thumb_h = 600, 338
label_h = 34
cols = 3
rows = (len(paths) + cols - 1) // cols
sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "#d9dee7")
draw = ImageDraw.Draw(sheet)
font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 20)

for index, path in enumerate(paths):
    image = Image.open(path).convert("RGB")
    image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
    x = (index % cols) * thumb_w
    y = (index // cols) * (thumb_h + label_h)
    tile = Image.new("RGB", (thumb_w, thumb_h), "white")
    tile.paste(image, ((thumb_w - image.width) // 2, (thumb_h - image.height) // 2))
    sheet.paste(tile, (x, y))
    draw.text((x + 12, y + thumb_h + 5), f"Page {index + 1}", fill="#152033", font=font)

output = root / "contact_sheet.jpg"
sheet.save(output, quality=88, optimize=True)
print(f"Created {output}")
print(f"Dimensions: {sheet.width} x {sheet.height}")
print(f"Size: {output.stat().st_size / 1024 / 1024:.2f} MB")
for path in paths:
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")
