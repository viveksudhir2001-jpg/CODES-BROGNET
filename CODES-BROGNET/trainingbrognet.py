import os, time, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam


N          = 4
DIM        = 2
KT         = 1.0
DT         = 1e-3
MASS       = 1.0

LR         = 1e-4
BATCH_SIZE = 20
EPOCHS     = 10000
SEED       = 42

NEI    = 5   # node embedding dim  (Nei in JAX)
EEI    = 5   # edge embedding dim  (Eei in JAX)
OH     = 1   # one-hot species dim (num_species = 1)
HIDDEN = 5   # hidden layer width
NHIDDEN= 2   # number of hidden layers

SAVE_DIR  = "results/4-particle-brognet"
DATA_PATH = "results/4-particle-brownian-ring/dataset.pkl"

os.makedirs(SAVE_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)


SENDERS        = torch.tensor([0, 1, 2, 3], dtype=torch.long)
RECEIVERS      = torch.tensor([1, 2, 3, 0], dtype=torch.long)
SPECIES_ONEHOT = torch.ones(N, OH)   # all same species → [[1],[1],[1],[1]]


class SquarePlus(nn.Module):
 arger output.
   
    def forward(self, x):
        return 0.5 * (x + torch.sqrt(x ** 2 + 4.0))

# ─────────────────────────── MLP ──────────────────────────────────
def make_mlp(layer_sizes, affine_out=False):
  
    layers = []
    for i in range(len(layer_sizes) - 1):
        layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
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
        # zero-init the last linear layer's bias (matches JAX affine bias=0)
        for m in reversed(list(net.modules())):
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)
                break
    def forward(self, x):
        return self.scale * self.net(x) + self.shift

def hidden_layers(in_, out_):
    return [in_] + [HIDDEN] * NHIDDEN + [out_]

# GAMMA NETWORK 
class GammaNet(nn.Module):
 
    def __init__(self):
        super().__init__()
        # [1→10→5→1], SquarePlus on ALL layers including last
        self.fc1 = nn.Linear(OH, 10)
        self.fc2 = nn.Linear(10, 5)
        self.fc3 = nn.Linear(5, 1)
        self.act = SquarePlus()
        # affine output (scale + shift), bias zeroed
        self.scale = nn.Parameter(torch.ones(1))
        self.shift = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.fc3.bias)

    def forward(self, species_onehot):
        # forward_pass_gamma: SquarePlus on ALL layers (including last)
        h = self.act(self.fc1(species_onehot))   # (N, 10)
        h = self.act(self.fc2(h))                # (N, 5)
        h = self.act(self.fc3(h))                # (N, 1)  ← act on last too
        h = self.scale * h + self.shift          # affine
        return F.softplus(h) + 1e-3             # ensure γ > 0

#  FORCE NETWORK 
class BroGNetForce(nn.Module):
  
    def __init__(self):
        super().__init__()
        self.fne = nn.Linear(OH, NEI)                       # no activation
        self.fb  = make_mlp(hidden_layers(DIM, EEI))        # displacement→edge
        self.fv  = make_mlp(hidden_layers(NEI + EEI, NEI))  # node update
        self.fe  = make_mlp(hidden_layers(NEI, EEI))        # edge update
        self.ff1 = make_mlp(hidden_layers(EEI, DIM))        # force decoder

    def forward(self, R, species_onehot):
        dev = R.device
        S   = SENDERS.to(dev)
        T   = RECEIVERS.to(dev)

        # 1. node embedding — linear, no activation
        h = self.fne(species_onehot)                        # (N, NEI)

        # 2. edge embedding — raw displacement (not norm!)
        eij = R[S] - R[T]                                   # (E, DIM)
        e   = self.fb(eij)                                  # (E, EEI)

        # 3. node update with residual
        c1  = torch.cat([h[T], e], dim=-1)                  # (E, NEI+EEI)
        msg = self.fv(c1)                                   # (E, NEI)
        aggr = torch.zeros(N, NEI, device=dev)
        aggr.index_add_(0, T, msg)
        h = h + aggr                                        # residual (N, NEI)

        # 4. edge update — Hadamard product, residual
        c2 = h[S] * h[T]                                   # (E, NEI)
        e  = e + self.fe(c2)                               # residual (E, EEI)

        # 5. force via Newton's 3rd law
        fij    = self.ff1(e)                               # (E, DIM)
        fi_rec = torch.zeros(N, DIM, device=dev)
        fi_rec.index_add_(0, T,  fij)                      # +fij → receivers
        fi_sen = torch.zeros(N, DIM, device=dev)
        fi_sen.index_add_(0, S, -fij)                      # -fij → senders
        return fi_rec + fi_sen                             # (N, DIM)


class BroGNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.force_net = BroGNetForce()
        self.gamma_net = GammaNet()

    def forward(self, R):
        sp = SPECIES_ONEHOT.to(R.device)
        return self.force_net(R, sp), self.gamma_net(sp)

# EULER-MARUYAMA STEP 
def em_step(model, R):
   
    F_, gamma = model(R)
    nu    = 1.0 / (MASS * gamma)                 # (N, 1)
    xi    = torch.randn_like(R)
    R_new = R + F_ * DT * nu + torch.sqrt(2.0 * KT * DT * nu) * xi
    return R_new, gamma

# GAUSSIAN NLL LOSS 
def gaussian_nll(var, y_act, y_pred, A=1.0, B=500.0):
    
    return torch.mean(A * torch.log(var + 1e-8)
                      + B * ((y_act - y_pred) ** 2) / (var + 1e-8))

#  BATCHED LOSS 
def loss_fn(model, Rs_in, Rs_out):
   
    preds, gammas = [], []
    for i in range(Rs_in.shape[0]):
        R_pred, gamma = em_step(model, Rs_in[i])
        preds.append(R_pred)
        gammas.append(gamma)

    preds  = torch.stack(preds,  dim=0)   # (B, N, DIM)
    gammas = torch.stack(gammas, dim=0)   # (B, N, 1)

    # var = 1/gamma  (what the loss expects)
    var_flat  = (1.0 / (gammas + 1e-8)).view(-1, 1)
    pred_flat = preds.view(-1, DIM)
    act_flat  = Rs_out.view(-1, DIM)

    return gaussian_nll(var_flat, act_flat, pred_flat)

#  DATA LOADING 
def load_data():
    print(f"Loading data from {DATA_PATH} ...")
    with open(DATA_PATH, "rb") as f:
        dataset = pickle.load(f)

    Rs_in_list, Rs_out_list = [], []
    for traj in dataset:
        pos = traj["positions"]
        if not isinstance(pos, torch.Tensor):
            pos = torch.tensor(pos, dtype=torch.float32)
        Rs_in_list.append(pos[:99])      # frames 0–98
        Rs_out_list.append(pos[1:100])   # frames 1–99

    Rs_in  = torch.cat(Rs_in_list,  dim=0).float()   # (9900, N, DIM)
    Rs_out = torch.cat(Rs_out_list, dim=0).float()
    print(f"Dataset: {tuple(Rs_in.shape)} → {tuple(Rs_out.shape)}")
    return Rs_in, Rs_out

def make_batches(Rs_in, Rs_out, batch_size):
    L  = Rs_in.shape[0]
    n  = max(1, L // batch_size)
    sz = L // n
    return [(Rs_in[i*sz:(i+1)*sz], Rs_out[i*sz:(i+1)*sz]) for i in range(n)]

#  TRAINING
def train():
    Rs_in, Rs_out = load_data()
    batches = make_batches(Rs_in, Rs_out, BATCH_SIZE)
    print(f"Batches: {len(batches)} × {batches[0][0].shape[0]}")

    model     = BroGNet()
    optimiser = Adam(model.parameters(), lr=LR)

    loss_history, train_times = [], []
    best_loss = float("inf")
    start     = time.time()

    print(f"\nTraining BroGNet — {EPOCHS} epochs")
    print("=" * 60)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0

        for Ri, Ro in batches:
            optimiser.zero_grad()
            l = loss_fn(model, Ri, Ro)
            l.backward()
            # matches JAX: jnp.clip(grad, -1000, 1000)
            nn.utils.clip_grad_value_(model.parameters(), 1000.0)
            # matches JAX: jax.tree_map(jnp.nan_to_num, grads)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.nan_to_num_(nan=0.0)
            optimiser.step()
            epoch_loss += l.item()

        epoch_loss /= len(batches)
        loss_history.append(epoch_loss)
        train_times.append(time.time() - start)

        if epoch % 10 == 0:
            gv = model.gamma_net(SPECIES_ONEHOT).detach().mean().item()
            print(f"Epoch {epoch:>5}/{EPOCHS}  "
                  f"Loss={epoch_loss:.6f}  γ={gv:.4f}  "
                  f"t={train_times[-1]:.1f}s")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(),
                       os.path.join(SAVE_DIR, "brognet_best.pt"))

        if epoch % 100 == 0:
            torch.save(model.state_dict(),
                       os.path.join(SAVE_DIR, f"brognet_epoch{epoch}.pt"))
            _save_loss_plot(loss_history)

    torch.save(model.state_dict(),
               os.path.join(SAVE_DIR, "brognet_final.pt"))
    np.savetxt(os.path.join(SAVE_DIR, "loss_history.txt"), loss_history)
    np.savetxt(os.path.join(SAVE_DIR, "train_times.txt"),  train_times)
    _save_loss_plot(loss_history)
    print(f"\nDone!  Best loss: {best_loss:.6f}")
    print(f"Model → {SAVE_DIR}/brognet_best.pt")


def _save_loss_plot(loss_history):
    ep = np.arange(1, len(loss_history) + 1, dtype=float)
    lo = np.clip(np.array(loss_history, dtype=float), 1e-10, None)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(ep, lo, color="black", lw=0.8, marker=".", markersize=2,
            markevery=max(1, len(ep) // 200))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss",  fontsize=11)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.set_xlim(left=1)
    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "training_loss.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Loss plot → {path}")

if __name__ == "__main__":
    train()
