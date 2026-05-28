import os, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import torch
import torch.nn as nn
import torch.nn.functional as F


N, DIM, KT, DT, MASS = 4, 2, 1.0, 1e-3, 1.0
NEI, EEI, OH         = 5, 5, 1
HIDDEN, NHIDDEN       = 5, 2
SENDERS        = torch.tensor([0, 1, 2, 3], dtype=torch.long)
RECEIVERS      = torch.tensor([1, 2, 3, 0], dtype=torch.long)
SPECIES_ONEHOT = torch.ones(N, OH)
SAVE_DIR       = "results/4-particle-brognet"
DATA_PATH      = "results/4-particle-brownian-ring/dataset.pkl"
MODEL_BEST     = os.path.join(SAVE_DIR, "brognet_best.pt")

class SquarePlus(nn.Module):
    def forward(self, x):
        return 0.5 * (x + torch.sqrt(x ** 2 + 4.0))

def make_mlp(layer_sizes, affine_out=False):
    layers = []
    for i in range(len(layer_sizes) - 1):
        layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
        if i < len(layer_sizes) - 2:
            layers.append(SquarePlus())
    net = nn.Sequential(*layers)
    return AffineWrapper(net, layer_sizes[-1]) if affine_out else net

class AffineWrapper(nn.Module):
    def __init__(self, net, out_dim):
        super().__init__()
        self.net   = net
        self.scale = nn.Parameter(torch.ones(out_dim))
        self.shift = nn.Parameter(torch.zeros(out_dim))
        for m in reversed(list(net.modules())):
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias); break
    def forward(self, x):
        return self.scale * self.net(x) + self.shift

def hidden_layers(in_, out_):
    return [in_] + [HIDDEN] * NHIDDEN + [out_]

class GammaNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(OH, 10)
        self.fc2 = nn.Linear(10, 5)
        self.fc3 = nn.Linear(5, 1)
        self.act = SquarePlus()
        self.scale = nn.Parameter(torch.ones(1))
        self.shift = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.fc3.bias)
    def forward(self, sp):
        h = self.act(self.fc1(sp))
        h = self.act(self.fc2(h))
        h = self.act(self.fc3(h))
        return F.softplus(self.scale * h + self.shift) + 1e-3

class BroGNetForce(nn.Module):
    def __init__(self):
        super().__init__()
        self.fne = nn.Linear(OH, NEI)
        self.fb  = make_mlp(hidden_layers(DIM, EEI))
        self.fv  = make_mlp(hidden_layers(NEI + EEI, NEI))
        self.fe  = make_mlp(hidden_layers(NEI, EEI))
        self.ff1 = make_mlp(hidden_layers(EEI, DIM))
    def forward(self, R, sp):
        dev = R.device
        S, T = SENDERS.to(dev), RECEIVERS.to(dev)
        h   = self.fne(sp)
        eij = R[S] - R[T]
        e   = self.fb(eij)
        c1  = torch.cat([h[T], e], dim=-1)
        msg = self.fv(c1)
        aggr = torch.zeros(N, NEI, device=dev)
        aggr.index_add_(0, T, msg)
        h = h + aggr
        c2 = h[S] * h[T]
        e  = e + self.fe(c2)
        fij = self.ff1(e)
        fi_rec = torch.zeros(N, DIM, device=dev)
        fi_rec.index_add_(0, T,  fij)
        fi_sen = torch.zeros(N, DIM, device=dev)
        fi_sen.index_add_(0, S, -fij)
        return fi_rec + fi_sen

class BroGNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.force_net = BroGNetForce()
        self.gamma_net = GammaNet()
    def forward(self, R):
        sp = SPECIES_ONEHOT.to(R.device)
        return self.force_net(R, sp), self.gamma_net(sp)


@torch.no_grad()
def rollout(model, R0, n_steps, seed=0):
    torch.manual_seed(seed)
    traj = [R0.clone()]
    R    = R0.clone()
    for _ in range(n_steps):
        F_, gamma = model(R)
        nu  = 1.0 / (MASS * gamma)
        xi  = torch.randn_like(R)
        R   = R + F_ * DT * nu + torch.sqrt(2.0 * KT * DT * nu) * xi
        traj.append(R.clone())
    return torch.stack(traj, dim=0)   # (n_steps+1, N, DIM)

# METRICS
def compute_rmse(actual, predicted):
    """Per-timestep RMSE.  actual/predicted: (T, N, DIM) → (T,)"""
    return torch.sqrt(((actual - predicted) ** 2).mean(dim=(-1, -2)))

def compute_std_error(actual, predicted):
    """Absolute difference of per-timestep std. → (T,)"""
    return (actual.std(dim=(-1, -2)) - predicted.std(dim=(-1, -2))).abs()

def gaussian_kl_per_step(actual, predicted, eps=1e-6):
    """
    KL(P||Q) per timestep treating each frame as a Gaussian over positions.
    actual/predicted: (T, N, DIM) → numpy (T,)
    """
    kl = []
    for t in range(actual.shape[0]):
        p = actual[t].reshape(-1)
        q = predicted[t].reshape(-1)
        mu_p, var_p = p.mean(), p.var().clamp(min=eps)
        mu_q, var_q = q.mean(), q.var().clamp(min=eps)
        kl_val = 0.5 * (torch.log(var_q / var_p)
                        + (var_p + (mu_p - mu_q) ** 2) / var_q - 1.0)
        kl.append(kl_val.item())
    return np.array(kl)

# Trajectory plot
def plot_trajectories(actual, pred_before, pred_after, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="white")
    titles = ["BEFORE TRAINING", "AFTER TRAINING"]
    preds  = [pred_before, pred_after]

    for ax, pred, title in zip(axes, preds, titles):
        ax.set_facecolor("white")
        for p in range(N):
            ax.scatter(actual[:, p, 0].numpy(), actual[:, p, 1].numpy(),
                       s=3, c="blue", alpha=0.6, linewidths=0)
            ax.scatter(pred[:,  p, 0].numpy(), pred[:,  p, 1].numpy(),
                       s=3, c="red",  alpha=0.6, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")
        for sp in ax.spines.values(): sp.set_visible(False)
        label = ("Actual trajectory (blue), Trajectory generated using the\n"
                 f"Brognet (red)\n{title}")
        ax.set_title(label, fontsize=11,
                     fontweight="bold" if "AFTER" in title else "normal")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Trajectory plot → {save_path}")

# metrics plot
def plot_metrics(kl, rmse, std_err, save_path):
    T     = len(kl)
    steps = np.arange(T)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # KL divergence — log y axis
    ax = axes[0]
    ax.semilogy(steps, kl, color="black", lw=0.8)
    ax.set_xlabel("time steps", fontsize=10)
    ax.set_ylabel(r"$D_{KL}(P(x)||P'(x))$", fontsize=10)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.set_xlim(0, T)

    # RMSE — scaled ×10⁻³
    ax    = axes[1]
    scale = 1e-3
    ax.plot(steps, rmse.numpy(), color="black", lw=0.8)
    ax.set_xlabel("time steps", fontsize=10)
    ax.set_ylabel("RMSE of positions", fontsize=10)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/scale:.1f}"))
    ax.set_title(r"$\times10^{-3}$", fontsize=9, loc="left", pad=2)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.set_xlim(0, T)

    # Std deviation error — scaled ×10⁻²
    ax    = axes[2]
    scale = 1e-2
    ax.plot(steps, std_err.numpy(), color="black", lw=0.8)
    ax.set_xlabel("time steps", fontsize=10)
    ax.set_ylabel("Standard deviation error", fontsize=10)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/scale:.1f}"))
    ax.set_title(r"$\times10^{-2}$", fontsize=9, loc="left", pad=2)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.set_xlim(0, T)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Metrics plot → {save_path}")


def main():
    N_STEPS = 500

    print("Loading test trajectory ...")
    with open(DATA_PATH, "rb") as f:
        dataset = pickle.load(f)

    test_traj = dataset[-1]
    pos = test_traj["positions"]
    if not isinstance(pos, torch.Tensor):
        pos = torch.tensor(pos, dtype=torch.float32)

    # use all available frames as "actual"
    actual = pos                        # (101, N, DIM)
    R0     = actual[0]                  # starting position

    # untrained model (random weights = before training) 
    print("Rolling out untrained model ...")
    model_before = BroGNet()
    model_before.eval()
    pred_before = rollout(model_before, R0,
                          n_steps=len(actual) - 1, seed=1)

    #  trained model 
    print(f"Loading trained model from {MODEL_BEST} ...")
    model_after = BroGNet()
    model_after.load_state_dict(torch.load(MODEL_BEST, map_location="cpu"))
    model_after.eval()
    pred_after = rollout(model_after, R0,
                         n_steps=len(actual) - 1, seed=1)

    # trajectory comparison plot 
    plot_trajectories(actual, pred_before, pred_after,
                      os.path.join(SAVE_DIR, "trajectory_comparison.png"))

    # metrics over time (up to N_STEPS) 
    T        = min(N_STEPS, len(actual) - 1)
    actual_T = actual[1:T+1]            # (T, N, DIM)
    pred_T   = pred_after[1:T+1]

    print("Computing metrics ...")
    kl      = gaussian_kl_per_step(actual_T, pred_T)
    rmse    = compute_rmse(actual_T, pred_T)
    std_err = compute_std_error(actual_T, pred_T)

    plot_metrics(kl, rmse, std_err,
                 os.path.join(SAVE_DIR, "evaluation_metrics.png"))

    # 
    gamma_val = model_after.gamma_net(SPECIES_ONEHOT).detach()
    print(f"\nLearned γ per particle : {gamma_val.squeeze().tolist()}")
    print(f"Mean γ                 : {gamma_val.mean().item():.4f}  (ground truth: 1.0)")
    print(f"Mean KL divergence     : {kl.mean():.6f}")
    print(f"Mean RMSE              : {rmse.mean().item():.6f}")
    print(f"Mean std error         : {std_err.mean().item():.6f}")
    print("\nDone! ✓")

if __name__ == "__main__":
    main()
