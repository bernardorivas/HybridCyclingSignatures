import sys, numpy as np, time
P = np.loadtxt(sys.argv[1]); T = np.loadtxt(sys.argv[2]); C = float(sys.argv[3]); radii = [float(x) for x in sys.argv[4].split(',')]
W = int(sys.argv[5])
T = T / np.linalg.norm(T, axis=1, keepdims=True)
N = len(P)
cons = np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), C * np.linalg.norm(np.diff(T, axis=0), axis=1))
print("N", N, "consecutive d_C max", cons.max(), "median", np.median(cons))
t0 = time.time()
cnt = {r: 0 for r in radii}; cntw = {r: 0 for r in radii}
B = 400
p2 = (P**2).sum(1); t2 = (T**2).sum(1)
for a in range(0, N, B):
    b = min(N, a + B)
    dp = np.sqrt(np.maximum(p2[a:b, None] + p2[None, :] - 2 * P[a:b] @ P.T, 0))
    dt = C * np.sqrt(np.maximum(t2[a:b, None] + t2[None, :] - 2 * T[a:b] @ T.T, 0))
    D = np.maximum(dp, dt)
    I = np.arange(a, b)[:, None]; J = np.arange(N)[None, :]
    upper = J >= I + 2
    win = upper & (J - I <= W - 1)
    for r in radii:
        m = D <= r
        cnt[r] += int((m & upper).sum()); cntw[r] += int((m & win).sum())
print("time", time.time() - t0)
for r in radii:
    print(f"r={r}: non-consecutive pairs with d_C<=r: all {cnt[r]}, within index window {W}: {cntw[r]}")
