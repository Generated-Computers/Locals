"""Train the NEED network on another machine (PyTorch). NOT run on the Mac this was written on, so untested there.
    pip install torch numpy
    python train_need.py need_data.npz
Reports held-out R^2 and correlation; saves need_net.pt and need_net.npz (plain arrays, with the input mean and scale).
Baseline to beat (5,121 parameters, 6 epochs, section 16.2): held-out correlation 0.67.
"""
import sys, numpy as np, torch, torch.nn as nn
TARGET = sys.argv[3] if len(sys.argv) > 3 else "k"       # "k": signed advantage of keeping (the theory's target); "y": future energy F
d = np.load(sys.argv[1]); X, y, Xt, yt = (torch.tensor(d[k]) for k in ("X_train", TARGET + "_train", "X_test", TARGET + "_test"))
mu, sd = X.mean(0), X.std(0) + 1e-6; X, Xt = (X - mu) / sd, (Xt - mu) / sd
H = int(sys.argv[2]) if len(sys.argv) > 2 else 64
net = nn.Sequential(nn.Linear(X.shape[1], H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, 1), *( [nn.Softplus()] if TARGET == "y" else [] ))
opt = torch.optim.Adam(net.parameters(), lr=2e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
for ep in range(30):
    perm = torch.randperm(len(y))
    for b in range(0, len(y), 4096):
        ix = perm[b: b + 4096]; loss = ((net(X[ix])[:, 0] - y[ix]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    sched.step()
    with torch.no_grad():
        p = net(Xt)[:, 0]; r2 = 1 - ((p - yt) ** 2).mean() / yt.var(); c = torch.corrcoef(torch.stack([p, yt]))[0, 1]
        flip = ((p > 0) != (yt > 0)); regret = (yt.abs() * flip).mean()      # Theorem 3: only sign errors cost, each at most |advantage|
    print(f"epoch {ep}: held-out R^2 {r2:.3f}, correlation {c:.3f}, wrong sign {flip.float().mean():.3f}, mean cost of sign errors {regret:.4f}")
torch.save(net.state_dict(), "need_net.pt")
np.savez("need_net.npz", mean=mu.numpy(), scale=sd.numpy(), **{k.replace(".", "_"): v.numpy() for k, v in net.state_dict().items()})
