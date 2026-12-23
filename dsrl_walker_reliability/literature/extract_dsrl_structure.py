from pathlib import Path
from bs4 import BeautifulSoup

root = Path(__file__).resolve().parent
soup = BeautifulSoup((root / "dsrl_2506_15799_v2.html").read_text(encoding="utf-8"), "html.parser")
lines = []
for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "table", "figure"]):
    if tag.find_parent(["table", "figure"]):
        continue
    text = " ".join(tag.get_text(" ", strip=True).split())
    if text:
        lines.append(f"[{tag.name.upper()}] {text}")
    if tag.name == "figure":
        for image in tag.find_all("img"):
            lines.append(f"[IMAGE] src={image.get('src', '')} alt={image.get('alt', '')}")
(root / "dsrl_2506_15799_structured.txt").write_text("\n\n".join(lines), encoding="utf-8")
print(f"Saved {len(lines)} structured blocks")
