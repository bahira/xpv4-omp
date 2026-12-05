import numpy as np

D = 64
N = 1 << 20
d = np.arange(D, dtype=np.float32)
Phi = np.empty((N, D), dtype=np.float32)
CH = 1 << 16
for s in range(0, N, CH):
    e = min(N, s + CH)
    t = np.arange(s, e, dtype=np.float32)
    center = (t // 1024) * (64.0 / 1024.0)
    freq = 0.05 + np.mod(t // 16, 64) * 0.045
    width = 2.2 + np.mod(t, 16) * 0.4
    phase = np.mod(t, 8) * 0.3927
    u = (d[None, :] - center[:, None]) / width[:, None]
    val = np.exp(-0.5 * u * u) * np.cos(freq[:, None] * (d[None, :] - center[:, None]) + phase[:, None])
    val /= np.sqrt((val * val).sum(axis=1, keepdims=True))
    Phi[s:e] = val.astype(np.float32)

true_idx = np.array([12345, 118902, 274511, 412008, 559123, 701999, 864210, 991044])
true_coef = np.array([3.5, -2.8, 4.1, -1.9, 2.6, -3.3, 2.2, -2.4], dtype=np.float32)

def omp(y, steps):
    r = y.astype(np.float32).copy()
    sel = []
    for _ in range(steps):
        c = Phi @ r
        i = int(np.argmax(np.abs(c)))
        sel.append(i)
        As = Phi[sel].T.astype(np.float64)
        coef, *_ = np.linalg.lstsq(As, y.astype(np.float64), rcond=None)
        r = (y.astype(np.float64) - As @ coef).astype(np.float32)
    return sel, float(np.linalg.norm(r))

y8 = (true_coef[:, None] * Phi[true_idx]).sum(axis=0)
A = Phi[true_idx].astype(np.float64)
G = A @ A.T
np.fill_diagonal(G, 0.0)
print("max |<true_i, true_j>| = %.4f  (OMP sufficient condition: < 1/(2K-1) = %.4f)"
      % (np.abs(G).max(), 1.0 / (2 * 8 - 1)))

sel, res = omp(y8, 8)
print("numpy OMP 8-sparse:", sel, "matches planted:", sum(i in true_idx for i in sel), "/8  ||r||=%.4f" % res)

print("\nK    coherence(max)   recovered   ||r||")
for K in range(1, 9):
    idx = true_idx[:K]
    y = (true_coef[:K, None] * Phi[idx]).sum(axis=0)
    Ak = Phi[idx].astype(np.float64)
    Gk = Ak @ Ak.T
    np.fill_diagonal(Gk, 0.0)
    coh = np.abs(Gk).max() if K > 1 else 0.0
    sel, res = omp(y, K)
    print("%d    %.4f          %d/%d       %.4f" % (K, coh, sum(i in idx for i in sel), K, res))
