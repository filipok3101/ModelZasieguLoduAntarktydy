# -*- coding: utf-8 -*-
"""
ZADANIE 3
=========
Globalny model zasiegu lodu wykorzystujacy WSZYSTKIE dane naraz.

Krawedz lodu zalezy od dlugosci geogr. i czasu: lat_kr = f(Lon, t).
Punkt o wspolrzednych (Lat, Lon) jest pokryty lodem w chwili t wtedy i tylko
wtedy, gdy lezy bardziej przypolarnie niz krawedz:
    f(Lat, Lon, t) = 1  <=>  Lat <= f_kr(Lon, t)        (wskaznik obecnosci lodu)

MODEL (separowalna baza tensorowa: harmoniki czasu  x  harmoniki dlugosci):
    f_kr(Lon, t) = SUM_{i,j}  C[i,j] * Phi_i(t) * Psi_j(Lon)
gdzie
    Phi(t)  = [1, trend, cos/sin(2pi k t/T), k=1..3]           (p = 8)
    Psi(Lon)= [1, cos/sin(m*Lon), m=1..6]                       (q = 13)
=> tylko p*q = 104 wspolczynniki opisuja CALE pole (czas x dlugosc).

ROZWIAZANIE (zamkniete, NumPy). Poniewaz dane lezą na pelnej siatce
(kazda data ma wszystkie dlugosci), zadanie najmniejszych kwadratow dla bazy
tensorowej faktoryzuje sie:
    min_C || T C L^T - Y ||_F
    =>  C = (T^T T)^{-1} T^T  Y  L (L^T L)^{-1}
Rownowaznie dwuetapowo:
    B = (T^T T)^{-1} T^T Y            # wsp. czasowe per dlugosc (jak w zad. 1)
    C = B L (L^T L)^{-1}              # rzut wsp. na baze dlugosci
Model globalny to wiec PRZESTRZENNE WYGLADZENIE wynikow zadania 1.
"""
import os, datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lib_dane as L

KAT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(KAT, "figury"); os.makedirs(FIG, exist_ok=True)
WYN = os.path.join(KAT, "wyniki"); os.makedirs(WYN, exist_ok=True)

N_HARM_T = 3      # harmoniki czasu (sezonowosc)
N_HARM_L = 10     # harmoniki dlugosci (ksztalt przestrzenny); M=10 -> wszystkie
                  # dlugosci maja R^2>0, blisko modelu per-dlugosc przy 168 par.

d = L.wczytaj()
t, lon_all, lat_all = d["t"], d["lon"], d["lat"]
# 360 unikalnych dlugosci (odrzucamy zduplikowana kolumne 360 == 0)
lon = lon_all[:360]
Y = lat_all[:, :360]                     # (N, 360)
t0 = t.mean()

# --- bazy ---------------------------------------------------------------------
Tm, nazwy_t = L.baza_czas(t,  n_harm=N_HARM_T, trend=True, t0=t0)   # (N, p)
Lm, nazwy_l = L.baza_lon(lon, n_harm=N_HARM_L)                      # (360, q)
p, q = Tm.shape[1], Lm.shape[1]

# --- rozwiazanie zamkniete ----------------------------------------------------
B = np.linalg.solve(Tm.T @ Tm, Tm.T @ Y)            # (p, 360)
C = np.linalg.solve(Lm.T @ Lm, (B @ Lm).T).T        # (p, q)
Yhat = Tm @ C @ Lm.T                                # (N, 360)

# --- metryki ------------------------------------------------------------------
res = Y - Yhat
R2_glob = 1.0 - np.sum(res**2) / np.sum((Y - Y.mean())**2)
RMSE_glob = np.sqrt(np.mean(res**2))
# per-dlugosc R2 modelu globalnego
ss_res = np.sum(res**2, axis=0)
ss_tot = np.sum((Y - Y.mean(axis=0))**2, axis=0)
R2_glob_lon = 1 - ss_res/ss_tot

np.savez(os.path.join(WYN, "model_globalny.npz"),
         C=C, t0=t0, n_harm_t=N_HARM_T, n_harm_l=N_HARM_L, lon=lon,
         R2_glob=R2_glob, RMSE_glob=RMSE_glob)

print("== ZADANIE 3: globalny model f(Lon, t) ==")
print(f"Baza: p={p} (czas) x q={q} (dlugosc)  ->  {p*q} wspolczynnikow")
print(f"(dla porownania model per-dlugosc z zad.1 ma {p*360} wspolczynnikow)")
print(f"R^2 globalny : {R2_glob:.4f}")
print(f"RMSE globalny: {RMSE_glob:.3f} st  ({RMSE_glob*111:.1f} km)")
print(f"R^2 per-dlugosc (model glob.): sr={R2_glob_lon.mean():.3f} "
      f"min={R2_glob_lon.min():.3f}")

# ===================== FUNKCJE MODELU =========================================
def f_krawedz(lon_deg, t_dni):
    """Wymodelowana szerokosc krawedzi lodu f_kr(Lon,t). Akceptuje skalary/wektory."""
    lon_deg = np.atleast_1d(lon_deg).astype(float)
    t_dni = np.atleast_1d(t_dni).astype(float)
    Tt, _ = L.baza_czas(t_dni, n_harm=N_HARM_T, trend=True, t0=t0)
    Ll, _ = L.baza_lon(lon_deg, n_harm=N_HARM_L)
    return (Tt @ C @ Ll.T)               # (len(t), len(lon))

def f_lod(lat_deg, lon_deg, t_dni):
    """Wskaznik obecnosci lodu f(Lat,Lon,t) in {0,1}."""
    kr = f_krawedz(lon_deg, t_dni)       # krawedz dla (t,lon)
    return (np.atleast_1d(lat_deg)[None, :] <= kr).astype(int)

# ===================== FIGURY =================================================
doy0 = datetime.date(*L._parse_date(d["daty_txt"][0])).timetuple().tm_yday
rok_dec = 1978 + (doy0 - 1)/365.0 + t/365.25

# --- fig03a: diagramy Hovmollera (dlugosc x czas): dane vs model --------------
fig, axs = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
ext = [rok_dec[0], rok_dec[-1], 0, 360]
vmin, vmax = np.percentile(Y, [1, 99])
for ax, M, ttl in [(axs[0], Y, "Dane rzeczywiste"),
                   (axs[1], Yhat, "Model globalny f(Lon,t)")]:
    im = ax.imshow(M.T, aspect="auto", origin="lower", extent=ext,
                   cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_title(ttl); ax.set_xlabel("rok")
axs[0].set_ylabel("dlugosc geogr. [°E]")
cb = fig.colorbar(im, ax=axs[:2], fraction=0.025, pad=0.02)
cb.set_label("szerokosc krawedzi [°]")
imr = axs[2].imshow(res.T, aspect="auto", origin="lower", extent=ext,
                    cmap="RdBu_r", vmin=-3, vmax=3)
axs[2].set_title("Reszty (dane - model)"); axs[2].set_xlabel("rok")
cb2 = fig.colorbar(imr, ax=axs[2], fraction=0.05, pad=0.02)
cb2.set_label("reszta [°]")
fig.suptitle("Zadanie 3 — model przestrzenno-czasowy: diagramy Hovmollera",
             fontsize=13)
plt.savefig(os.path.join(FIG, "fig03a_hovmoller.png"), dpi=140,
            bbox_inches="tight")
plt.close(fig)

# --- fig03b: wskaznik f(Lat,Lon,t) - mapa lodu zima vs lato -------------------
# wybierz date zimowa (sierpien) i letnia (luty)
def idx_dla(rok, mies):
    cele = np.array([1 if (L._parse_date(s)[0]==rok and L._parse_date(s)[1]==mies)
                     else 0 for s in d["daty_txt"]])
    return int(np.argmax(cele))
i_zima = idx_dla(2000, 9)     # ~maksimum (koniec zimy)
i_lato = idx_dla(2000, 2)     # ~minimum (lato)

latg = np.arange(-80, -49.0, 0.25)
long = np.arange(0, 360.0, 1.0)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
for ax, ii, ttl in [(axs[0], i_zima, f"Zima  {d['daty_txt'][i_zima]}"),
                    (axs[1], i_lato, f"Lato  {d['daty_txt'][i_lato]}")]:
    kr = f_krawedz(long, t[ii]).ravel()                   # (len(long),)
    mask = (latg[:, None] <= kr[None, :]).astype(float)   # (lat, lon)
    ax.pcolormesh(long, latg, mask, cmap="Blues", shading="auto", vmin=0, vmax=1.4)
    ax.plot(long, kr, color="#b30000", lw=2, label="krawedz modelu")
    ax.plot(long, Y[ii], color="k", lw=0.8, alpha=0.6, label="krawedz rzeczywista")
    ax.set_title(ttl); ax.set_xlabel("dlugosc geogr. [°E]")
    ax.legend(fontsize=8, loc="lower right")
axs[0].set_ylabel("szerokosc geogr. [°]")
fig.suptitle("Zadanie 3 — wskaznik obecnosci lodu f(Lat,Lon,t)=1 (obszar niebieski)",
             fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig03b_wskaznik_lodu.png"), dpi=140,
            bbox_inches="tight")
plt.close(fig)

# --- fig03c: sredni (po dlugosci) zasieg w czasie: dane vs model --------------
sr_dane = Y.mean(axis=1)
sr_mod = Yhat.mean(axis=1)
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(rok_dec, sr_dane, color="0.5", lw=0.7, label="dane (srednia po dlugosci)")
ax.plot(rok_dec, sr_mod, color="#b30000", lw=1.0, label="model globalny")
ax.set_xlabel("rok"); ax.set_ylabel("srednia szerokosc krawedzi [°]")
ax.set_title("Zadanie 3 — sredni zasieg lodu w czasie: dane vs model globalny")
ax.grid(alpha=0.3); ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig03c_sredni_zasieg.png"), dpi=140,
            bbox_inches="tight")
plt.close(fig)

print("Zapisano figury fig03a/b/c oraz wyniki/model_globalny.npz")
print(f"Daty demonstracyjne: zima={d['daty_txt'][i_zima]}, lato={d['daty_txt'][i_lato]}")
