import math

import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN = "data/TinyStories-train.txt"
T, BS, LR, STEPS = 128, 32, 1e-2, 1000

text = open(TRAIN, encoding="utf-8", errors="replace").read(5_000_000)
itos = sorted(set(text))
stoi = {c: i for i, c in enumerate(itos)}
data = torch.tensor([stoi[c] for c in text])
V = len(itos)


def get_batch():
    i = torch.randint(0, len(data) - T - 1, (BS,)).tolist()
    x = torch.stack([data[j : j + T] for j in i])
    y = torch.stack([data[j + 1 : j + T + 1] for j in i])
    return x, y


model = nn.Embedding(V, V)
opt = torch.optim.AdamW(model.parameters(), lr=LR)

print(f"V={V} ln(V)={math.log(V):.3f}")
for step in range(1, STEPS + 1):
    x, y = get_batch()
    loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        print(f"step {step} loss {loss.item():.3f}")

with torch.no_grad():
    nxt = torch.tensor([stoi["\n"]])
    out = []
    for _ in range(500):
        p = torch.softmax(model(nxt)[0], -1)
        nxt = torch.multinomial(p, 1)
        out.append(itos[nxt.item()])
    print("".join(out))
