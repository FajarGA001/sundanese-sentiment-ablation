import os; os.makedirs('results', exist_ok=True)
import re, random, json, time, collections, numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.nn.utils.rnn import pack_padded_sequence as pack, pad_packed_sequence as unpack

SEED, MAXLEN, LABELS = 42, 96, ["negative","neutral","positive"]
D = {s: pd.read_csv(f"data/{s}.csv") for s in ["train","valid","test"]}
tok = lambda t: re.findall(r"\w+|[^\w\s]", t.lower())[:MAXLEN]
cnt = collections.Counter(w for t in D["train"].text for w in tok(t))
vocab = {w:i+2 for i,w in enumerate(cnt)}
def enc(df):
    X = torch.zeros(len(df), MAXLEN, dtype=torch.long); L = []
    for i,t in enumerate(df.text):
        ids = [vocab.get(w,1) for w in tok(t)]; X[i,:len(ids)] = torch.tensor(ids); L.append(len(ids))
    return X, torch.tensor(L), torch.tensor([LABELS.index(l) for l in df.label])
E = {s: enc(d) for s,d in D.items()}

class Net(nn.Module):
    def __init__(s, layers):
        super().__init__(); s.kinds = layers; s.emb = nn.Embedding(len(vocab)+2,100,padding_idx=0)
        s.mods = nn.ModuleList(); d = 100
        for k in layers:
            if k=="conv": s.mods.append(nn.Conv1d(d,128,3,padding=1)); d=128
            if k=="lstm": s.mods.append(nn.LSTM(d,64,batch_first=True,bidirectional=True)); d=128
            if k=="dense": s.mods.append(nn.Linear(d,64)); d=64
        s.drop = nn.Dropout(0.4); s.out = nn.Linear(d,3)
    def forward(s, x, L):
        x = x[:, :int(L.max())]; h = s.drop(s.emb(x)); seq = True; pooled = False
        mask = lambda h: torch.arange(h.size(1),device=h.device)[None,:] < L.to(h.device)[:,None]
        gmp = lambda h: h.masked_fill(~mask(h)[...,None], -1e9).max(1).values
        for k,m in zip(s.kinds, s.mods):
            if k=="conv":
                h = torch.relu(m((h*mask(h)[...,None]).transpose(1,2))).transpose(1,2)
                if not pooled:
                    h = nn.functional.max_pool1d(h.transpose(1,2),2,ceil_mode=True).transpose(1,2)
                    L = (L+1)//2; pooled = True
            elif k=="lstm":
                o,_ = m(pack(h, L.cpu(), batch_first=True, enforce_sorted=False))
                h,_ = unpack(o, batch_first=True, total_length=h.size(1))
            else:
                if seq: h = gmp(h); seq = False
                h = torch.relu(m(h))
        if seq: h = gmp(h)
        return s.out(s.drop(h))

ARCH = {"proposed":["conv","lstm","dense"], "no_conv":["lstm","dense"],
        "no_lstm":["conv","dense"], "no_dense":["conv","lstm"], "conv_conv":["conv","conv","dense"]}
dev = "cuda" if torch.cuda.is_available() else "cpu"; lossf = nn.CrossEntropyLoss()
def evaluate(m, s):
    m.eval(); X,L,y = E[s]
    with torch.no_grad(): o = m(X.to(dev), L).cpu()
    return lossf(o,y).item(), o.argmax(1).numpy(), y.numpy()
def report(y,p):
    r = classification_report(y,p,output_dict=True,zero_division=0)["macro avg"]
    return {**r, "cm": confusion_matrix(y,p).tolist()}
def save_cm(name, cm):
    ConfusionMatrixDisplay(np.array(cm), display_labels=LABELS).plot(cmap="Blues")
    plt.title(name); plt.savefig(f"results/{name}_cm.png", dpi=200); plt.close()

res = {}
vec = TfidfVectorizer(tokenizer=tok, token_pattern=None)
clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(D["train"].text), E["train"][2].numpy())
res["baseline"] = report(E["test"][2].numpy(), clf.predict(vec.transform(D["test"].text)))
save_cm("baseline", res["baseline"]["cm"])
D["test"].assign(pred=[LABELS[i] for i in clf.predict(vec.transform(D["test"].text))]).to_csv("results/baseline_pred.csv", index=False)
res["baseline"]["params"] = int(clf.coef_.size + clf.intercept_.size)

for name, layers in ARCH.items():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    m = Net(layers).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    info = {"conv":("Conv1D k=3","ReLU",128), "lstm":("BiLSTM","tanh/sigmoid",128), "dense":("Dense","ReLU",64)}
    mods = [("Embedding","-",100,m.emb)] + [(*info[k],q) for k,q in zip(layers,m.mods)] + [("Output","softmax",3,m.out)]
    pd.DataFrame([(a,c,b,sum(p.numel() for p in q.parameters())) for a,b,c,q in mods],
        columns=["layer","output_size","activation","params"]).to_csv(f"results/{name}_arch.csv", index=False)
    X,L,y = E["train"]; best = -1; hist = []; t0 = time.time()
    for ep in range(20):
        m.train(); total = 0
        for i in torch.randperm(len(y)).split(32):
            loss = lossf(m(X[i].to(dev), L[i]), y[i].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); total += loss.item()*len(i)
        vl, p, t = evaluate(m,"valid"); f = report(t,p)["f1-score"]
        hist.append((total/len(y), vl))
        if f > best: best = f; torch.save(m.state_dict(), f"results/{name}.pt")
    secs = time.time()-t0
    json.dump(hist, open(f"results/{name}_hist.json","w"))
    m.load_state_dict(torch.load(f"results/{name}.pt")); _,p,t = evaluate(m,"test")
    res[name] = {**report(t,p), "params": sum(q.numel() for q in m.parameters()), "seconds": secs}
    save_cm(name, res[name]["cm"])
    D["test"].assign(pred=[LABELS[i] for i in p]).to_csv(f"results/{name}_pred.csv", index=False)
    plt.figure(); plt.plot(hist); plt.legend(["train","valid"]); plt.xlabel("epoch")
    plt.ylabel("loss"); plt.title(name); plt.savefig(f"results/{name}_loss.png", dpi=200); plt.close()
    print("selesai:", name)

json.dump(res, open("results/results.json","w"), indent=2)
table = pd.DataFrame(res).T.drop(columns="cm"); table.to_csv("results/table.csv"); print(table)
