# -*- coding: utf-8 -*-
"""
WERYFIKACJA wynikow (zadania 0-3).
Sprawdzenia numeryczne:
 1. Poprawnosc zamknietej formy LS modelu globalnego (warunek optymalnosci +
    rownowaznosc z pelnym ukladem Kroneckera).
 2. Niezaleznosc od metody: lstsq vs rownania normalne (zad. 1).
 3. Walidacja czasowa OUT-OF-SAMPLE (trening 80% / test 20% wg czasu) dla
    modelu per-dlugosc i globalnego.
 4. Sanity-check konturu minimalnego (zad. 0).
 5. Statystyka reszt.
"""
import numpy as np
import lib_dane as L

d = L.wczytaj()
t, lon_all, lat_all = d["t"], d["lon"], d["lat"]
lon = lon_all[:360]; Y = lat_all[:, :360]; t0 = t.mean()
K, M = 3, 10
ok = True
def check(name, cond, extra=""):
    global ok
    ok = ok and cond
    print(f"[{'OK ' if cond else 'BLAD'}] {name} {extra}")

# ---- 1. zamknieta forma LS ---------------------------------------------------
Tm, _ = L.baza_czas(t, n_harm=K, trend=True, t0=t0)
Lm, _ = L.baza_lon(lon, n_harm=M)
B = np.linalg.solve(Tm.T @ Tm, Tm.T @ Y)
C = np.linalg.solve(Lm.T @ Lm, (B @ Lm).T).T
res = Y - Tm @ C @ Lm.T
# warunek optymalnosci (gradient = 0): T^T res L = 0
grad = Tm.T @ res @ Lm
check("warunek optymalnosci ||T^T res L||~0",
      np.max(np.abs(grad)) < 1e-6, f"max|grad|={np.max(np.abs(grad)):.2e}")
# rownowaznosc z ukladem Kroneckera: ((L^T L) kron (T^T T)) vec(C) = vec(T^T Y L)
A = np.kron(Lm.T @ Lm, Tm.T @ Tm)
rhs = (Tm.T @ Y @ Lm).flatten(order="F")
vecC = np.linalg.solve(A, rhs)
check("zamknieta forma == pelny uklad LS (Kronecker)",
      np.allclose(vecC, C.flatten(order="F"), atol=1e-8),
      f"max roz={np.max(np.abs(vecC-C.flatten(order='F'))):.2e}")

# ---- 2. lstsq vs rownania normalne (zad. 1) ----------------------------------
B_lstsq, *_ = np.linalg.lstsq(Tm, Y, rcond=None)
B_norm = np.linalg.solve(Tm.T @ Tm, Tm.T @ Y)
check("lstsq == rownania normalne (per-dlugosc)",
      np.allclose(B_lstsq, B_norm, atol=1e-8),
      f"max roz={np.max(np.abs(B_lstsq-B_norm)):.2e}")

# ---- 3. walidacja out-of-sample (podzial wg czasu 80/20) ---------------------
n = len(t); k = int(0.8 * n)
tr = slice(0, k); te = slice(k, n)
def R2(y, yh):
    return 1 - np.sum((y-yh)**2)/np.sum((y-y.mean())**2)
# per-dlugosc
Ttr, _ = L.baza_czas(t[tr], n_harm=K, trend=True, t0=t0)
Tte, _ = L.baza_czas(t[te], n_harm=K, trend=True, t0=t0)
Btr = np.linalg.solve(Ttr.T@Ttr, Ttr.T@Y[tr])
r2_perlon_test = R2(Y[te], Tte@Btr)
# globalny
Ctr = np.linalg.solve(Lm.T@Lm, (Btr@Lm).T).T
r2_glob_test = R2(Y[te], Tte@Ctr@Lm.T)
print(f"     R^2 OUT-OF-SAMPLE (ost. 20% czasu): "
      f"per-dlugosc={r2_perlon_test:.3f}, globalny={r2_glob_test:.3f}")
check("model generalizuje (R^2 test > 0.5)",
      r2_perlon_test > 0.5 and r2_glob_test > 0.5)

# ---- 4. kontur minimalny (zad. 0) --------------------------------------------
lat_min = lat_all.min(axis=0)
check("kontur min: najglebszy zasieg ~ wybrzeze (<-78°)",
      lat_min.min() < -78, f"min={lat_min.min():.2f}° przy {int(lon_all[lat_min.argmin()])}E")
check("kontur min zawsze bardziej przypolarny niz max",
      np.all(lat_min <= lat_all.max(axis=0)))

# ---- 5. statystyka reszt -----------------------------------------------------
print(f"     Reszty modelu globalnego: srednia={res.mean():+.3e}°, "
      f"std={res.std():.3f}°, max|.|={np.abs(res).max():.2f}°")
check("srednia reszt ~ 0", abs(res.mean()) < 1e-6)

print("\nWYNIK:", "WSZYSTKO OK" if ok else "SA BLEDY")
