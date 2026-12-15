"""traj.py - trajectory prediction on KITTI-MOTS GT tracks (image-plane centroids), first-pass check (S).

    python p1/traj.py --model lstm      # lstm | sociallstm | socialgan | trajectron
8 observed frames -> 12 future frames (10 Hz). Coordinates normalised by image size; errors reported x100
(percent of image size). Train sequences 0000-0015, test 0016-0020.
"Chance" = ADE of the static predictor (last observed position); constant-velocity ADE is in the notes.
Pass: loss decreased and single-sample test ADE < static ADE.
Compact Workshop implementations of each paper's core:
  lstm        LSTM encoder-decoder on displacements (Vanilla LSTM baseline of Alahi et al. 2016)
  sociallstm  Social LSTM (Alahi et al. 2016): one LSTM per agent, 4x4 social pooling grid of neighbour hidden
              states, bivariate Gaussian output (diagonal here); all agents rolled out jointly (no future leakage)
  socialgan   Social GAN (Gupta et al. 2018): LSTM generator with pooling module (MLP + max-pool over
              neighbours) and noise, LSTM discriminator, variety loss best-of-4
  trajectron  Trajectron++-lite (Salzmann et al. 2020): CVAE with history + edge (neighbour) encoders,
              Gaussian output; Workshop: continuous latent instead of the discrete 25-way latent, no dynamics
              integration
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, device, load_npz, loss_decreased, seed_all  # noqa: E402

OBS, PRED, HID = 8, 12, 64
SC = 10.0                                                   # displacement scale for the networks


def load(dev):
    z = load_npz("kmots_traj.npz")
    g = lambda k: torch.from_numpy(z[k]).to(dev)
    return {s: (g(f"xy_{s}"), g(f"nb_{s}"), g(f"nm_{s}")) for s in ("train", "test")}


def ade_fde(pred, gt):
    d = (pred - gt).norm(dim=-1)
    return d.mean().item() * 100, d[:, -1].mean().item() * 100


class Seq2Seq(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(2, HID)
        self.enc = nn.LSTM(HID, HID, batch_first=True)
        self.dec = nn.LSTMCell(HID, HID)
        self.out = nn.Linear(HID, 2)

    def forward(self, xy, nb=None, nm=None, y=None):
        d = (xy[:, 1:OBS] - xy[:, :OBS - 1]) * SC
        _, (h, c) = self.enc(self.emb(d))
        h, c = h[0], c[0]
        step, pos, outs = d[:, -1], xy[:, OBS - 1], []
        for _ in range(PRED):
            h, c = self.dec(self.emb(step), (h, c))
            step = self.out(h)
            pos = pos + step / SC
            outs.append(pos)
        return torch.stack(outs, 1), None


class SocialLSTM(nn.Module):
    def __init__(self, grid=4, size=0.3):
        super().__init__()
        self.g, self.size = grid, size
        self.emb = nn.Linear(2, HID)
        self.soc = nn.Linear(grid * grid * HID, HID)
        self.cell = nn.LSTMCell(2 * HID, HID)
        self.out = nn.Linear(HID, 4)                              # mean (2) + log sigma (2)

    def pool(self, pos, h, alive):                                 # pos [B, A, 2], h [B, A, H], alive [B, A]
        b, a, _ = pos.shape
        rel = pos[:, None] - pos[:, :, None]                        # [B, A(self), A(other), 2]
        cell = ((rel / self.size + 0.5) * self.g).floor().long()
        inside = (cell >= 0).all(-1) & (cell < self.g).all(-1) & alive[:, None] & alive[:, :, None]
        inside &= ~torch.eye(a, dtype=torch.bool, device=pos.device)[None]
        idx = (cell[..., 0] * self.g + cell[..., 1]).clamp(0, self.g * self.g - 1)
        oh = F.one_hot(idx, self.g * self.g).float() * inside[..., None]       # [B, A, A, G2]
        t = torch.einsum("bijg,bjh->bigh", oh, h)                           # [B, A, G2, H]
        return F.relu(self.soc(t.flatten(2)))

    def forward(self, xy, nb, nm, y=None):
        pos_all = torch.cat([xy[:, None], nb], 1)                          # [B, A, T, 2]
        alive = torch.cat([torch.ones_like(nm[:, :1, 0]), nm[:, :, OBS - 1]], 1).bool()
        b, a = alive.shape
        h = torch.zeros(b, a, HID, device=xy.device)
        c = torch.zeros_like(h)
        pos = pos_all[:, :, 0]
        mus, sig = [], []
        for t in range(1, OBS + PRED):
            soc = self.pool(pos, h, alive)
            if t < OBS:                                                   # observed: true displacement
                d = (pos_all[:, :, t] - pos_all[:, :, t - 1]) * SC
                obs_ok = torch.cat([torch.ones_like(nm[:, :1, t]), nm[:, :, t] * nm[:, :, t - 1]], 1)[..., None]
                d = d * obs_ok
            x = torch.cat([F.relu(self.emb(d if t < OBS else step)), soc], -1)
            hh, cc = self.cell(x.flatten(0, 1), (h.flatten(0, 1), c.flatten(0, 1)))
            h, c = hh.view(b, a, HID), cc.view(b, a, HID)
            o = self.out(h)
            step = o[..., :2]
            if t < OBS:
                pos = pos_all[:, :, t]
            else:
                pos = pos + step / SC
                mus.append(pos[:, 0])
                sig.append(o[:, 0, 2:].clamp(-6, 3))
        return torch.stack(mus, 1), torch.stack(sig, 1)


class Pool(nn.Module):
    """Social GAN pooling module: relative position + neighbour hidden -> MLP -> max over neighbours."""

    def __init__(self):
        super().__init__()
        self.m = nn.Sequential(nn.Linear(2 + HID, HID), nn.ReLU(), nn.Linear(HID, HID))

    def forward(self, pos, h, alive):
        rel = (pos[:, None] - pos[:, :, None]) * SC
        hh = h[:, None].expand(-1, h.shape[1], -1, -1)
        f = self.m(torch.cat([rel, hh], -1))
        f = f.masked_fill(~(alive[:, None] & alive[:, :, None])[..., None], -1e4)
        return f.max(2).values[:, 0].clamp_min(-1e3)


class SGANGen(nn.Module):
    def __init__(self, zdim=8):
        super().__init__()
        self.zdim = zdim
        self.emb = nn.Linear(2, HID)
        self.enc = nn.LSTM(HID, HID, batch_first=True)
        self.pool = Pool()
        self.ctx = nn.Linear(2 * HID + zdim, HID)
        self.dec = nn.LSTMCell(HID, HID)
        self.out = nn.Linear(HID, 2)

    def forward(self, xy, nb, nm, y=None):
        pos_all = torch.cat([xy[:, None], nb], 1)
        alive = torch.cat([torch.ones_like(nm[:, :1, 0]), nm[:, :, OBS - 1]], 1).bool()
        b, a = alive.shape
        d = (pos_all[:, :, 1:OBS] - pos_all[:, :, :OBS - 1]) * SC
        _, (h, _) = self.enc(self.emb(d.flatten(0, 1)))
        h = h[0].view(b, a, HID)
        p = self.pool(pos_all[:, :, OBS - 1], h, alive)
        z = torch.randn(b, self.zdim, device=xy.device)
        hd = torch.tanh(self.ctx(torch.cat([h[:, 0], p, z], -1)))
        cd = torch.zeros_like(hd)
        step, pos, outs = d[:, 0, -1], xy[:, OBS - 1], []
        for _ in range(PRED):
            hd, cd = self.dec(self.emb(step), (hd, cd))
            step = self.out(hd)
            pos = pos + step / SC
            outs.append(pos)
        return torch.stack(outs, 1), None


class SGANDisc(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(2, HID)
        self.enc = nn.LSTM(HID, HID, batch_first=True)
        self.cls = nn.Sequential(nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, 1))

    def forward(self, traj):                                          # traj [B, 20, 2]
        _, (h, _) = self.enc(self.emb((traj[:, 1:] - traj[:, :-1]) * SC))
        return self.cls(h[0]).squeeze(1)


class TrajCVAE(nn.Module):
    def __init__(self, zdim=16):
        super().__init__()
        self.zdim = zdim
        self.emb = nn.Linear(2, HID)
        self.hist = nn.LSTM(HID, HID, batch_first=True)
        self.edge = nn.LSTM(HID, HID, batch_first=True)
        self.fut = nn.LSTM(HID, HID, batch_first=True, bidirectional=True)
        self.prior = nn.Linear(2 * HID, 2 * zdim)
        self.post = nn.Linear(4 * HID, 2 * zdim)
        self.init = nn.Linear(2 * HID + zdim, HID)
        self.dec = nn.GRUCell(HID, HID)
        self.out = nn.Linear(HID, 4)

    def encode(self, xy, nb, nm):
        d = (xy[:, 1:OBS] - xy[:, :OBS - 1]) * SC
        _, (hh, _) = self.hist(self.emb(d))
        rel = (nb[:, :, :OBS] - xy[:, None, :OBS]) * SC * nm[:, :, :OBS, None]       # neighbour relative pos.
        b, k = rel.shape[:2]
        _, (he, _) = self.edge(self.emb(rel.flatten(0, 1)))
        he = (he[0].view(b, k, HID) * nm[:, :, OBS - 1, None]).sum(1)
        return torch.cat([hh[0], he], -1), d[:, -1]

    def forward(self, xy, nb, nm, y=None):
        x, last = self.encode(xy, nb, nm)
        pm, pl = self.prior(x).chunk(2, -1)
        kl = torch.zeros((), device=xy.device)
        if y is not None:                                                      # training: posterior
            fd = (y - torch.cat([xy[:, OBS - 1:OBS], y[:, :-1]], 1)) * SC
            _, (hf, _) = self.fut(self.emb(fd))
            qm, ql = self.post(torch.cat([x, hf.transpose(0, 1).flatten(1)], -1)).chunk(2, -1)
            zz = qm + torch.randn_like(qm) * (0.5 * ql).exp()
            kl = 0.5 * (pl - ql + (ql.exp() + (qm - pm) ** 2) / pl.exp() - 1).sum(-1).mean()
        else:
            zz = pm
        h = torch.tanh(self.init(torch.cat([x, zz], -1)))
        step, pos, mus, sig = last, xy[:, OBS - 1], [], []
        for _ in range(PRED):
            h = self.dec(self.emb(step), h)
            o = self.out(h)
            step = o[:, :2]
            pos = pos + step / SC
            mus.append(pos)
            sig.append(o[:, 2:].clamp(-6, 3))
        self.kl = kl
        return torch.stack(mus, 1), torch.stack(sig, 1)


def gauss_nll(mu, logs, y):
    return (0.5 * ((y - mu) * SC / logs.exp()) ** 2 + logs).sum(-1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["lstm", "sociallstm", "socialgan", "trajectron"])
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    seed_all()
    dev = device()
    data = load(dev)
    xy, nb, nm = data["train"]
    net = {"lstm": Seq2Seq, "sociallstm": SocialLSTM, "socialgan": SGANGen, "trajectron": TrajCVAE}[a.model]().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    if a.model == "socialgan":
        disc = SGANDisc().to(dev)
        optd = torch.optim.Adam(disc.parameters(), 1e-3)
    run = Run(f"traj_{a.model}", "TRAJ", "S-train", a.max_min)
    for step in range(1, a.steps + 1):
        j = torch.randint(0, len(xy), (a.bs,), device=dev)
        x, n, m = xy[j], nb[j], nm[j]
        y = x[:, OBS:]
        if a.model == "socialgan":
            preds = [net(x, n, m)[0] for _ in range(4)]
            l2 = torch.stack([((p - y) * SC).pow(2).sum(-1).mean(1) for p in preds]).min(0).values.mean()
            fake = torch.cat([x[:, :OBS], preds[0]], 1)
            ld = F.binary_cross_entropy_with_logits(disc(x), torch.ones(len(x), device=dev)) + \
                F.binary_cross_entropy_with_logits(disc(fake.detach()), torch.zeros(len(x), device=dev))
            optd.zero_grad()
            ld.backward()
            optd.step()
            loss_rec = l2
            loss = l2 + F.binary_cross_entropy_with_logits(disc(fake), torch.ones(len(x), device=dev))
        elif a.model == "lstm":
            loss = loss_rec = ((net(x)[0] - y) * SC).pow(2).sum(-1).mean()
        else:
            mu, ls = net(x, n, m, y)
            loss = gauss_nll(mu, ls, y) + (net.kl if a.model == "trajectron" else 0)
            loss_rec = loss
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss_rec.item())
        if run.out_of_time():
            run.log(step, stopped="time cap")
            break
    net.eval()
    xt, nt, mt = data["test"]
    yt = xt[:, OBS:]
    with torch.no_grad():
        pred = torch.cat([net(xt[i:i + 512], nt[i:i + 512], mt[i:i + 512])[0] for i in range(0, len(xt), 512)])
        ade, fde = ade_fde(pred, yt)
        static = xt[:, OBS - 1:OBS].expand_as(yt)
        s_ade, _ = ade_fde(static, yt)
        v = xt[:, OBS - 1] - xt[:, OBS - 2]
        cv = xt[:, OBS - 1:OBS] + v[:, None] * torch.arange(1, PRED + 1, device=dev)[None, :, None]
        cv_ade, cv_fde = ade_fde(cv, yt)
        notes = f"FDE {fde:.3f}; constant velocity ADE/FDE {cv_ade:.3f}/{cv_fde:.3f}; test windows {len(xt)}; " \
                f"steps {step}"
        if a.model == "socialgan":
            best = torch.stack([torch.cat([net(xt[i:i + 512], nt[i:i + 512], mt[i:i + 512])[0]
                                           for i in range(0, len(xt), 512)]) for _ in range(20)])
            min_ade = (best - yt[None]).norm(dim=-1).mean(-1).min(0).values.mean().item() * 100
            notes += f"; best-of-20 ADE {min_ade:.3f}"
    conv = loss_decreased(run)
    ok = conv and ade < s_ade
    reason = "converged, below static ADE" if ok else ("loss did not decrease" if not conv else
                                                      "ADE not below static predictor")
    run.finish("pass" if ok else "fail", reason, "ADE x100", ade, s_ade, notes)


if __name__ == "__main__":
    main()
