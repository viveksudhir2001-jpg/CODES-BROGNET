import torch
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt


N             = 4          # number of particles
DIM           = 2          # 2-D simulation
N_CONFIGS     = 100        # number of independent initial conditions
RUNS          = 100        # integration steps per trajectory
DT            = 1e-3       # time step
KT            = 1.0        # k_B * T  (thermal energy)
SPRING_K      = 1.0        # harmonic spring stiffness
SPRING_L      = 1.0        # natural (rest) length of each spring
GAMMA         = 1.0        # friction / damping coefficient
MASS          = 1.0        # all particles identical, mass = 1
SEED          = 42
SAVE_DIR      = "results/4-particle-brownian-ring"

os.makedirs(SAVE_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)


# Edges: 0-1, 1-2, 2-3, 3-0  (ring / closed chain)
# senders[i] -- receivers[i] is one spring
senders   = torch.tensor([0, 1, 2, 3], dtype=torch.long)   # 4 edges
receivers = torch.tensor([1, 2, 3, 0], dtype=torch.long)

def get_ring_edges():
    """Return (senders, receivers) for a ring of N particles."""
    s = torch.arange(N)
    r = torch.roll(s, -1)          # 1,2,3,0
    return s, r

senders, receivers = get_ring_edges()


def spring_energy_pair(dr: torch.Tensor,
                        stiffness: float = SPRING_K,
                        length:    float = SPRING_L) -> torch.Tensor:
    """Harmonic potential for a single pair: 0.5 * k * (|dr| - l)^2"""
    dist = torch.norm(dr)
    return 0.5 * stiffness * (dist - length) ** 2

def potential_energy(R: torch.Tensor) -> torch.Tensor:
    """
    Total potential energy of configuration R  (shape: N x DIM).
    Sums harmonic potentials over all ring edges.
    """
    dr = R[senders] - R[receivers]          # shape: (N_edges, DIM)
    dists = torch.norm(dr, dim=-1)          # shape: (N_edges,)
    energies = 0.5 * SPRING_K * (dists - SPRING_L) ** 2
    return energies.sum()

def force(R: torch.Tensor) -> torch.Tensor:
   
    R_ = R.detach().requires_grad_(True)
    U  = potential_energy(R_)
    U.backward()
    return -R_.grad.detach()              # shape: (N, DIM)


def euler_maruyama_step(R: torch.Tensor, key: torch.Generator) -> torch.Tensor:
   
    F   = force(R)                                      # (N, DIM)
    xi  = torch.zeros_like(R).normal_(generator=key)   # (N, DIM)

    drift     = (F / GAMMA) * DT
    diffusion = torch.sqrt(torch.tensor(2.0 * KT / GAMMA * DT)) * xi

    return R + drift + diffusion


def ring_init(noise_scale: float = 0.1) -> torch.Tensor:
  
    angles = torch.linspace(0, 2 * torch.pi, N + 1)[:-1]  # 0, pi/2, pi, 3pi/2
    R = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    R = R + noise_scale * torch.randn_like(R)
    return R

#  FORWARD SIMULATION 
def forward_sim(R_init: torch.Tensor, config_seed: int) -> dict:
    
    gen = torch.Generator()
    gen.manual_seed(config_seed)

    positions = [R_init.clone()]
    R = R_init.clone()

    for _ in range(RUNS):
        R = euler_maruyama_step(R, gen)
        positions.append(R.clone())

    positions = torch.stack(positions, dim=0)           # (RUNS+1, N, DIM)
    energies  = torch.stack([potential_energy(positions[t])
                              for t in range(len(positions))])

    return {"positions": positions, "energies": energies}

# DATA GEN 
print("=" * 55)
print("  4-Particle Brownian Ring — Data Generation (PyTorch)")
print("=" * 55)
print(f"  Particles : {N}  |  Steps/traj : {RUNS}  |  Configs : {N_CONFIGS}")
print(f"  kT={KT}  k={SPRING_K}  l={SPRING_L}  gamma={GAMMA}  dt={DT}")
print("=" * 55)

dataset = []

for idx in range(N_CONFIGS):
    R_init = ring_init(noise_scale=0.1)
    traj   = forward_sim(R_init, config_seed=SEED + idx)
    dataset.append(traj)

    if (idx + 1) % 10 == 0:
        print(f"  [{idx+1:>3}/{N_CONFIGS}]  "
              f"final PE = {traj['energies'][-1]:.4f}  "
              f"mean PE = {traj['energies'].mean():.4f}")

#  SAVE 
save_path = os.path.join(SAVE_DIR, "dataset.pkl")
with open(save_path, "wb") as f:
    pickle.dump(dataset, f)
print(f"\nDataset saved → {save_path}")

#  ENERGY PLOTS 
print("Plotting energies for first 6 trajectories …")
fig, axes = plt.subplots(2, 3, figsize=(15, 7), tight_layout=True)
axes = axes.flat

for i, ax in enumerate(axes):
    E = dataset[i]["energies"].numpy()
    ax.plot(E, lw=2, alpha=0.8, color="steelblue")
    ax.set_title(f"Config {i+1}", fontsize=11)
    ax.set_xlabel("Step")
    ax.set_ylabel("Potential Energy")
    ax.grid(alpha=0.3)

fig.suptitle("4-Particle Brownian Ring — Potential Energy Trajectories",
             fontsize=13, fontweight="bold")
plot_path = os.path.join(SAVE_DIR, "energy_plots.png")
plt.savefig(plot_path, dpi=120)
plt.close()
print(f"Energy plot saved → {plot_path}")


