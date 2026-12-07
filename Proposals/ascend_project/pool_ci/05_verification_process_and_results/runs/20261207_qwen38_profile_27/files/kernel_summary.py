import collections
import csv
import sys

path = sys.argv[1]
tot = collections.Counter()
cnt = collections.Counter()
typ = collections.Counter()
with open(path, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        try:
            dur = float(row["Duration(us)"])
        except Exception:
            continue
        name = row["Name"]
        tot[name] += dur
        cnt[name] += 1
        typ[row.get("Type", "")] += dur

print("TOTAL_MS", round(sum(tot.values()) / 1000, 1))
print("BY_TYPE")
for k, v in typ.most_common():
    print(" ", k, round(v / 1000, 2))
print("TOP_NAME")
for name, v in tot.most_common(15):
    print(" ", round(v / 1000, 2), cnt[name], name[:110])
