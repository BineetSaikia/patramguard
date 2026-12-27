import json, os, joblib
from PIL import Image
from sklearn.linear_model import LogisticRegression
from pipeline import analyse, decide
from checks import norm

LIMIT = int(os.environ.get("LIMIT", 0))

def load(split):
    with open(f"data/{split}/labels.json") as f:
        items = list(json.load(f).items())
    items = items[:LIMIT] if LIMIT else items
    rows = []
    for i, (name, truth) in enumerate(items, 1):
        res = analyse(Image.open(f"data/{split}/{name}").convert("RGB"))
        for field, r in res.items():
            ok = (not r["missing"] and norm(r["value"]) == norm(truth[field])) or (r["missing"] and not truth[field])
            rows.append({**r, "doc": name, "field": field, "ok": int(ok)})
        print(split, i, "/", len(items), flush=True)
    with open(f"rows_{split}.json", "w") as out:
        json.dump(rows, out)
    return rows

train, calib, test = load("train"), load("calib"), load("test")

ys = [r["ok"] for r in train]
clf = LogisticRegression(max_iter=1000).fit([r["signals"] for r in train], ys) if len(set(ys)) > 1 else None
for r in calib + test:
    r["score"] = float(clf.predict_proba([r["signals"]])[0, 1]) if clf else float(ys[0])

def measure(rows, t):
    acc = [r["ok"] for r in rows if decide(r, r["score"], t) == "accept"]
    return len(acc) / len(rows), (sum(acc) / len(acc) if acc else 0), len(acc) - sum(acc)

threshold = 1.01
for t in [i / 1000 for i in range(999, 0, -1)]:
    cov, a, _ = measure(calib, t)
    if cov and a >= 0.99:
        threshold = t
joblib.dump((clf, threshold), "model.joblib")

right = sum(r["ok"] for r in test)
cov, a, wrong = measure(test, threshold)
report = (f"Test fields: {len(test)}\n"
          f"Baseline: accepts 100%, accuracy {right / len(test):.2%}, silent errors {len(test) - right}\n"
          f"PatramGuard: accepts {cov:.2%}, accuracy {a:.2%}, silent errors {wrong}, threshold {threshold}")
print(report)
with open("results.txt", "w") as out:
    out.write(report)
