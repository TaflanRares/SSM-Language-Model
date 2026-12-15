# pyright: reportPrivateImportUsage=false
# Minimal char-level selective SSM on TinyStories.
# python ssm_char.py                                  # train
# python ssm_char.py --prompt "Once upon a time"      # run

# libraries
import argparse
import math
import time

# numpy and pytorch
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT = "ckpt.pt"
D, N, L = 64, 16, 2  # model width, state size, layers
T, BS, LR = 128, 32, 3e-3  # context, batch, peak lr
EVAL_EVERY, GEN_TOKENS, TEMP = 100, 3000, 0.8
EOS = "\x03"
FOLD = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\xa0": " ",
}


# ---------- data ----------
TRAIN, VAL = "data/TinyStories-train.txt", "data/TinyStories-valid.txt"
TRAIN_CHARS, VAL_CHARS = 20_000_000, 2_000_000


def load_text(path, n):
    raw = open(path, encoding="utf-8", errors="replace").read(n)
    for a, b in FOLD.items():
        raw = raw.replace(a, b)
    raw = raw.replace("<|endoftext|>", EOS)
    return raw.encode("ascii", "ignore").decode()


def make_data():
    tr_text, va_text = load_text(TRAIN, TRAIN_CHARS), load_text(VAL, VAL_CHARS)
    itos = sorted(set(tr_text))
    lut = np.full(256, itos.index(" "), dtype=np.int64)
    for i, c in enumerate(itos):
        lut[ord(c)] = i

    def enc(s: str) -> torch.Tensor:
        return torch.from_numpy(lut[np.frombuffer(s.encode(), dtype=np.uint8)])

    return enc(tr_text), enc(va_text), itos


def get_batch(d):
    i = torch.randint(0, len(d) - T - 1, (BS,)).tolist()
    x = torch.stack([d[j : j + T] for j in i])
    y = torch.stack([d[j + 1 : j + T + 1] for j in i])
    return x, y


# ---------- model ----------
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.in_proj = nn.Linear(D, 2 * D)  # -> x, gate
        self.dt_proj = nn.Linear(D, D)  # input-dependent step size
        self.B_proj = nn.Linear(D, N, bias=False)  # input-dependent B
        self.C_proj = nn.Linear(D, N, bias=False)  # input-dependent C
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, N + 1).float()).repeat(D, 1)
        )
        self.skip = nn.Parameter(torch.ones(D))
        self.out_proj = nn.Linear(D, D)
        # dt init in [1e-3, 1e-1]
        dt = torch.exp(
            torch.rand(D) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, u, h):
        x, g = self.in_proj(self.norm(u)).chunk(2, -1)
        x = F.silu(x)
        dt = F.softplus(self.dt_proj(x))  # (B,T,D)
        Bm, Cm = self.B_proj(x), self.C_proj(x)  # (B,T,N)
        dA = torch.exp(dt.unsqueeze(-1) * -torch.exp(self.A_log))  # (B,T,D,N)
        dBx = (dt * x).unsqueeze(-1) * Bm.unsqueeze(2)
        ys = []
        for t in range(u.shape[1]):
            h = dA[:, t] * h + dBx[:, t]
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
        y = (torch.stack(ys, 1) + self.skip * x) * F.silu(g)
        return u + self.out_proj(y), h


class LM(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.blocks = nn.ModuleList(Block() for _ in range(L))
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, V)

    def forward(self, idx, hs=None):
        u = self.emb(idx)
        hs = hs or [torch.zeros(idx.shape[0], D, N) for _ in self.blocks]
        new = []
        for blk, h in zip(self.blocks, hs):
            u, h = blk(u, h)
            new.append(h)
        return self.head(self.norm(u)), new


def loss_fn(m, x, y):
    logits, _ = m(x)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


# ---------- train / generate ----------
def train(steps):
    tr, va, itos = make_data()
    V = len(itos)
    m = LM(V)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    print(
        f"V={V} params={sum(p.numel() for p in m.parameters()):,} "
        f"init_loss={loss_fn(m, *get_batch(tr)).item():.3f} ln(V)={math.log(V):.3f}"
    )
    t0 = time.time()
    for step in range(1, steps + 1):
        lr = (
            LR
            * min(1, step / 100)
            * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        loss = loss_fn(m, *get_batch(tr))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % EVAL_EVERY == 0 or step == 1:
            with torch.no_grad():
                v = float(
                    np.mean([loss_fn(m, *get_batch(va)).item() for _ in range(20)])
                )
            print(
                f"step {step:5d} train {loss.item():.3f} val {v:.3f} "
                f"bpc {v / math.log(2):.3f}  {time.time() - t0:.0f}s"
            )
            torch.save({"model": m.state_dict(), "itos": itos}, CKPT)
    torch.save({"model": m.state_dict(), "itos": itos}, CKPT)


@torch.no_grad()
def generate(prompt):
    ck = torch.load(CKPT, weights_only=True)
    itos = ck["itos"]
    stoi = {c: i for i, c in enumerate(itos)}
    m = LM(len(itos))
    m.load_state_dict(ck["model"])
    ids = [stoi[c] for c in prompt if c in stoi]
    if not ids:
        raise SystemExit("prompt has no characters from the vocab")
    logits, hs = m(torch.tensor([ids]))
    out = list(prompt)
    for _ in range(GEN_TOKENS):
        p = torch.softmax(logits[0, -1] / TEMP, -1)
        nxt = torch.multinomial(p, 1)
        out.append(itos[nxt.item()])
        logits, hs = m(nxt.view(1, 1), hs)
    print("".join(out).replace(EOS, "\n<EOS>\n"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prompt", default=None, help="generate from ckpt.pt instead of training"
    )
    ap.add_argument("--steps", type=int, default=3000, help="training steps")
    a = ap.parse_args()
    generate(a.prompt) if a.prompt else train(a.steps)
