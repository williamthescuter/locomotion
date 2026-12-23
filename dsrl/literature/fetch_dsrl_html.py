"""Save the arXiv HTML and a searchable text extraction for DSRL v2."""
from pathlib import Path
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup

out = Path(__file__).resolve().parent
url = "https://arxiv.org/html/2506.15799v2"
request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urlopen(request, timeout=60) as response:
    html = response.read().decode("utf-8")
(out / "dsrl_2506_15799_v2.html").write_text(html, encoding="utf-8")
soup = BeautifulSoup(html, "html.parser")
for tag in soup(["script", "style"]):
    tag.decompose()
text = soup.get_text("\n", strip=True)
(out / "dsrl_2506_15799_v2.txt").write_text(text, encoding="utf-8")
print(f"Saved {len(html)} HTML characters and {len(text)} text characters from {url}")
