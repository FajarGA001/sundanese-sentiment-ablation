"""Analisis hasil train.py. Jalankan: python analyze.py  (hasil ada di folder analysis/)"""
import os, re, json, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

OUT, DRIVE = "analysis", "/content/drive/MyDrive/UAS_DL"
os.makedirs(OUT, exist_ok=True)
LABELS = ["negative", "neutral", "positive"]
MODELS = ["baseline", "proposed", "no_conv", "no_lstm", "no_dense", "conv_conv"]
res = json.load(open("results/results.json"))
pred = {m: pd.read_csv(f"results/{m}_pred.csv") for m in MODELS}
f1 = lambda y, p: f1_score(y, p, labels=LABELS, average="macro", zero_division=0)
report = []
def say(title, body):
    text = f"\n## {title}\n\n{body}\n"; print(text); report.append(text)
def block(df):
    return "```\n" + df.to_string() + "\n```"

# 1. Tabel hasil, pengaruh layer, dan interval kepercayaan bootstrap
y = pred["proposed"].label.values
rng = np.random.default_rng(42)
boot = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
rows = []
for m in MODELS:
    r = res[m]; p = pred[m].pred.values
    diff = [f1(y[i], p[i]) - f1(y[i], pred["proposed"].pred.values[i]) for i in boot]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    rows.append({"model": m, "precision": r["precision"], "recall": r["recall"], "macro_f1": r["f1-score"],
                 "delta_vs_proposed": r["f1-score"] - res["proposed"]["f1-score"], "ci95_low": lo, "ci95_high": hi,
                 "params": r.get("params"), "seconds": r.get("seconds")})
t = pd.DataFrame(rows).set_index("model").round(4)
t.to_csv(f"{OUT}/comparison.csv")
say("Perbandingan model (data uji)", block(t))
abl = t.loc[["no_conv", "no_lstm", "no_dense"], "delta_vs_proposed"]
worst = abl.idxmin()
name = {"no_conv": "Conv1D", "no_lstm": "BiLSTM", "no_dense": "Dense"}[worst]
if abl[worst] >= 0:
    msg = "Tidak ada layer yang penghapusannya menurunkan macro-F1."
else:
    noisy = t.loc[worst, "ci95_high"] >= 0
    msg = (f"Penurunan terbesar terjadi saat {name} dihapus ({abl[worst]:+.4f}). " +
           ("Interval 95% mencakup nol, jadi bukti ini LEMAH." if noisy else "Interval 95% tidak mencakup nol."))
say("Layer paling berpengaruh", msg + "\nCatatan: hanya satu seed (42).")
ax = t.macro_f1.plot.bar(figsize=(8, 4)); ax.set_ylabel("macro-F1 (test)"); plt.tight_layout()
plt.savefig(f"{OUT}/f1_comparison.png", dpi=200); plt.close()

# 2. Overfitting / underfitting
fig, axes = plt.subplots(2, 3, figsize=(13, 7)); rows = []
for ax, m in zip(axes.ravel(), MODELS[1:]):
    h = np.array(json.load(open(f"results/{m}_hist.json")))
    x = np.arange(1, len(h) + 1)
    ax.plot(x, h[:, 0], label="train"); ax.plot(x, h[:, 1], label="valid"); ax.set_title(m); ax.legend()
    ax.set_xlabel("epoch"); ax.set_ylabel("loss")
    rows.append({"model": m, "epoch_valid_loss_min": int(h[:, 1].argmin()) + 1, "valid_loss_min": h[:, 1].min(),
                 "train_loss_akhir": h[-1, 0], "valid_loss_akhir": h[-1, 1], "gap_akhir": h[-1, 1] - h[-1, 0]})
axes.ravel()[-1].axis("off"); plt.tight_layout(); plt.savefig(f"{OUT}/loss_curves.png", dpi=200); plt.close()
g = pd.DataFrame(rows).set_index("model").round(4); g.to_csv(f"{OUT}/overfitting.csv")
say("Overfitting / underfitting", block(g) +
    "\nOverfitting: loss latih terus turun, loss validasi naik setelah titik minimum. Underfitting: keduanya tetap tinggi.")

# 3. Analisis kesalahan model usulan
tok = lambda s: re.findall(r"\w+|[^\w\s]", s.lower())[:96]
vocab = {w for s in pd.read_csv("data/train.csv").text for w in tok(s)}
d = pred["proposed"].copy()
d["n_token"] = d.text.map(lambda s: len(tok(s)))
d["oov"] = d.text.map(lambda s: np.mean([w not in vocab for w in tok(s)]))
d["salah"] = d.label != d.pred
err = d[d.salah]
say("Pasangan kesalahan (baris = label asli, kolom = prediksi)", block(pd.crosstab(err.label, err.pred)))
d["panjang"] = pd.cut(d.n_token, [0, 10, 20, 40, 1000], labels=["1-10", "11-20", "21-40", ">40"])
d["porsi_oov"] = pd.cut(d.oov, [-1, .1, .2, .3, 1], labels=["0-10%", "10-20%", "20-30%", ">30%"])
for col in ["panjang", "porsi_oov"]:
    say(f"Tingkat kesalahan menurut {col}", block(d.groupby(col, observed=False).salah.agg(["count", "mean"]).round(3)))
err.to_csv(f"{OUT}/all_errors.csv", index=False)
# contoh beragam: ambil bergiliran dari tiap pasangan (label, prediksi)
s = err.sample(frac=1, random_state=42)
s = s.assign(urut=s.groupby(["label", "pred"]).cumcount()).sort_values("urut", kind="stable").head(10)
say("10 contoh salah prediksi (isi dugaan penyebabnya sendiri)", "\n".join(
    f"{i}. [asli: {r.label} | prediksi: {r.pred} | OOV {r.oov:.0%}] {r.text}" for i, r in enumerate(s.itertuples(), 1)))

# 4. Biaya tambahan layer
c = t.loc[MODELS[1:], ["macro_f1", "params", "seconds"]]
say("Kinerja vs parameter vs waktu latih", block(c))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col in zip(axes, ["params", "seconds"]):
    ax.scatter(c[col], c.macro_f1)
    for m, r in c.iterrows():
        ax.annotate(m, (r[col], r.macro_f1), fontsize=8)
    ax.set_xlabel(col); ax.set_ylabel("macro-F1")
plt.tight_layout(); plt.savefig(f"{OUT}/cost.png", dpi=200); plt.close()

# 5. Gambar arsitektur dan tabel arsitektur
a = pd.read_csv("results/proposed_arch.csv")
say("Tabel arsitektur model usulan", block(a))
steps = ["Input token (maks. 96)", "Embedding 100", "Dropout 0.4", "Conv1D k=3, 128, ReLU", "MaxPool 2",
         "BiLSTM 2 x 64", "Global max pooling", "Dense 64, ReLU", "Dropout 0.4", "Dense 3, softmax"]
fig, ax = plt.subplots(figsize=(4, 8)); ax.axis("off"); ax.set_ylim(-len(steps), 1); ax.set_xlim(0, 1)
for i, label in enumerate(steps):
    ax.text(.5, -i, label, ha="center", va="center", bbox=dict(boxstyle="round", fc="#e8f0fe", ec="#333"))
    if i:
        ax.annotate("", (.5, -i + .28), (.5, -i + .72), arrowprops=dict(arrowstyle="->"))
plt.savefig(f"{OUT}/architecture.png", dpi=200, bbox_inches="tight"); plt.close()

open(f"{OUT}/report.md", "w").write("# Analisis hasil\n" + "".join(report))
if os.path.isdir("/content/drive/MyDrive"):
    for folder in ["data", "results", "analysis"]:
        shutil.copytree(folder, f"{DRIVE}/{folder}", dirs_exist_ok=True)
    for f in ["train.py", "analyze.py", "requirements.txt"]:
        if os.path.exists(f):
            shutil.copy(f, DRIVE)
    print("\nTersimpan di Drive:", DRIVE)
else:
    print("\nPERINGATAN: Drive belum di-mount, hasil hanya ada di folder analysis/")
