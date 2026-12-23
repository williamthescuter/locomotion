from pathlib import Path
import re
from PIL import Image, ImageDraw

root = Path(r"<workspace>\deliverables\dsrl_reliability_audit")
screens = root / "english_6min_screenshots"
paths = [screens / f"page-{i}.png" for i in range(1, 9)]
for path in paths:
    print(f"{path.name}: {path.stat().st_size / 1024:.1f} KiB")

thumb_w, thumb_h = 480, 270
margin, label_h = 16, 28
sheet = Image.new("RGB", (2 * thumb_w + 3 * margin, 4 * (thumb_h + label_h) + 5 * margin), "#d8d8d8")
draw = ImageDraw.Draw(sheet)
for index, path in enumerate(paths):
    image = Image.open(path).convert("RGB")
    image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
    col, row = index % 2, index // 2
    x = margin + col * (thumb_w + margin)
    y = margin + row * (thumb_h + label_h + margin)
    sheet.paste(image, (x, y + label_h))
    draw.text((x, y + 5), f"Slide {index + 1}", fill="#111111")
out = root / "english_6min_contact_sheet.jpg"
sheet.save(out, quality=88, optimize=True)
print(f"Contact sheet: {out} ({out.stat().st_size / 1024:.1f} KiB)")

script = (root / "english_6min" / "English_Speaker_Script.md").read_text(encoding="utf-8")
spoken = "\n".join(line for line in script.splitlines() if line and not line.startswith("#"))
words = re.findall(r"\b[\w’'-]+\b", spoken)
print(f"Spoken word count: {len(words)}")
