from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import matplotlib

ROOT = Path(r"<workspace>")
MEDIA = ROOT / "deliverables" / "team3_integrated" / "presentation" / "team3_english_deck" / "media"
MEDIA.mkdir(parents=True, exist_ok=True)
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
FONT_BOLD = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"

def font(size, bold=False):
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT), size)

# Actual Walker2D rollout frames and captions from Yuxiang's report.
with Image.open(ROOT / "references/dppo_qa/page-001.png") as image:
    image.convert("RGB").crop((65, 300, 930, 570)).save(MEDIA / "dppo_walker_sequence.jpg", quality=94)
with Image.open(ROOT / "references/dppo_qa/page-003.png") as image:
    image.convert("RGB").crop((60, 235, 935, 580)).save(MEDIA / "dppo_displacement.jpg", quality=94)

# Translate the annotations on Kaidi's measured foot-force plot; curves and numeric data are unchanged.
with Image.open(ROOT / "references/kaidi_docx_read/unpacked/word/media/image6.png") as source:
    image = source.convert("RGB")
draw = ImageDraw.Draw(image)
white = (255, 255, 255)
ink = (40, 50, 52)
teal = (20, 130, 120)
orange = (190, 90, 45)
draw.rectangle((120, 35, 850, 112), fill=white)
draw.text((155, 48), "Dashed lines mark right-foot loading events", font=font(30), fill=ink)
draw.rectangle((1260, 32, 1755, 112), fill=white)
draw.line((1300, 65, 1380, 65), fill=teal, width=7)
draw.text((1400, 46), "Left foot", font=font(28), fill=ink)
draw.line((1510, 65, 1590, 65), fill=orange, width=7)
draw.text((1605, 46), "Right foot", font=font(28), fill=ink)
draw.rectangle((20, 175, 100, 430), fill=white)
ylabel = Image.new("RGBA", (300, 55), (255, 255, 255, 0))
ImageDraw.Draw(ylabel).text((0, 4), "Vertical force (kN)", font=font(28), fill=ink)
ylabel = ylabel.rotate(90, expand=True)
image.paste(ylabel, (28, 175), ylabel)
draw.rectangle((790, 520, 1010, 602), fill=white)
draw.text((845, 540), "Time (s)", font=font(30), fill=ink)
image.save(MEDIA / "humanoid_gait_forces_english.png")

print(MEDIA)
