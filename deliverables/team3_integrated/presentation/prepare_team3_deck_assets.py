from pathlib import Path
import shutil
from PIL import Image

ROOT = Path(r"<workspace>")
OUT = ROOT / "deliverables" / "team3_integrated" / "presentation" / "team3_english_deck"
MEDIA = OUT / "media"
MEDIA.mkdir(parents=True, exist_ok=True)

copies = {
    ROOT / "dsrl_walker_reliability/runs/actor_dose_multiseed/analysis/actor_dose_primary_contrasts.png": "actor_primary.png",
    ROOT / "dsrl_walker_reliability/runs/critic_continuation_multiseed/analysis/multiseed_primary_replication.png": "critic_primary.png",
    ROOT / "dsrl_walker_reliability/runs/qualitative/source_vs_actor200k_seed2_poster.png": "walker_comparison.png",
    ROOT / "references/kaidi_docx_read/unpacked/word/media/image6.png": "humanoid_gait_forces.png",
}
for source, name in copies.items():
    shutil.copy2(source, MEDIA / name)

for page in (1, 3):
    source = ROOT / f"references/dppo_images/page{page}_img{page}.png"
    with Image.open(source) as image:
        image.convert("RGB").save(MEDIA / f"dppo_page{page}.jpg", quality=92)

print(MEDIA)
