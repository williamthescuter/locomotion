import csv
import math
from collections import defaultdict
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "results/paired_counts.csv"
families = defaultdict(list)
with path.open(newline="", encoding="utf-8") as stream:
    for row in csv.DictReader(stream):
        a, b = int(row["only_a"]), int(row["only_b"])
        p = min(1.0, 2 * sum(math.comb(a + b, i) for i in range(min(a, b) + 1)) / 2**(a + b))
        families[row["family"]].append((p, row["comparison"], b-a))

for family, tests in families.items():
    adjusted = 0.0
    for rank, (p, label, difference) in enumerate(sorted(tests)):
        adjusted = max(adjusted, min(1.0, (len(tests) - rank) * p))
        print(f"{family:9} {label:23} {difference:+3} pp  exact p={p:.6f}  Holm p={adjusted:.6f}")
