from pathlib import Path
from urllib.request import Request, urlopen
from bs4 import BeautifulSoup

out = Path(__file__).resolve().parent
base = "https://arxiv.org/html/2506.15799v2/"
for name in ["mujoco_walker", "mujoco_hopper", "mujoco_halfcheetah"]:
    url = base + name + ".svg"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=60) as response:
        svg = response.read().decode("utf-8")
    (out / f"{name}.svg").write_text(svg, encoding="utf-8")
    soup = BeautifulSoup(svg, "xml")
    labels = []
    for tag in soup.find_all("text"):
        text = " ".join(tag.get_text(" ", strip=True).split())
        if text:
            labels.append(text)
    (out / f"{name}_labels.txt").write_text("\n".join(labels), encoding="utf-8")
    print(name, labels)
