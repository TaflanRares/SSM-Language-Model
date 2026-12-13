# pyright: reportPrivateImportUsage=false
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN = "data/TinyStories-train.txt"
D, N = 64, 16  # width, state size
T, BS, LR, STEPS = 128, 32, 3e-3, 2000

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


class SSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, N + 1).float()).repeat(D, 1)
        )
        self.B = nn.Parameter(torch.ones(D, N))
        self.C = nn.Parameter(torch.randn(D, N) / math.sqrt(N))
        self.skip = nn.Parameter(torch.ones(D))
        self.dt_log = nn.Parameter(
            torch.rand(D) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )

    def forward(self, x, h):
        dt = self.dt_log.exp().unsqueeze(-1)  # (D,1)
        dA = torch.exp(-dt * self.A_log.exp())  # (D,N)
        dB = dt * self.B
        ys = []
        for t in range(x.shape[1]):
            h = dA * h + dB * x[:, t].unsqueeze(-1)
            ys.append((h * self.C).sum(-1))
        return torch.stack(ys, 1) + self.skip * x, h


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.ssm = SSM()
        self.head = nn.Linear(D, V)

    def forward(self, idx, h=None):
        if h is None:
            h = torch.zeros(idx.shape[0], D, N)
        y, h = self.ssm(self.emb(idx), h)
        return self.head(F.silu(y)), h


m = LM()
opt = torch.optim.AdamW(m.parameters(), lr=LR)

print(f"V={V} ln(V)={math.log(V):.3f}")
for step in range(1, STEPS + 1):
    x, y = get_batch()
    loss = F.cross_entropy(m(x)[0].reshape(-1, V), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        print(f"step {step} loss {loss.item():.3f}")

with torch.no_grad():
    logits, h = m(torch.tensor([[stoi["\n"]]]))
    out = []
    for _ in range(500):
        nxt = torch.multinomial(torch.softmax(logits[0, -1] / 0.8, -1), 1)
        out.append(itos[nxt.item()])
        logits, h = m(nxt.view(1, 1), h)
    print("".join(out))
