# -*- coding: utf-8 -*-
"""
ZADANIE 2
=========
Animacja zmiany w czasie zasiegu lodu: krzywa RZECZYWISTA i WYMODELOWANA
(model czasowy per dlugosc z zadania 1), na rzucie biegunowym.

Renderowanie klatek PNG odbywa sie w KAWALKACH (argv: start end), bo srodowisko
ma limit czasu na pojedyncze wywolanie. Zlozenie GIF/MP4 robi ffmpeg.

Uzycie:
    python3 03_animacja.py indeksy            # wypisz liczbe klatek
    python3 03_animacja.py render START END   # renderuj klatki [START,END)
"""
import os, sys, datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lib_dane as L

KAT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(KAT, "figury")
KLATKI = os.path.join(FIG, "klatki"); os.makedirs(KLATKI, exist_ok=True)
WYN = os.path.join(KAT, "wyniki")

KROK_DNI = 16.0          # odstep czasowy miedzy klatkami (dni)

# ---- dane + model ------------------------------------------------------------
d = L.wczytaj()
t, lon, lat = d["t"], d["lon"], d["lat"]
m = np.load(os.path.join(WYN, "model_czasowy.npz"), allow_pickle=True)
B, t0, n_harm = m["B"], float(m["t0"]), int(m["n_harm"])
Tm, _ = L.baza_czas(t, n_harm=n_harm, trend=True, t0=t0)
LAT_hat = Tm @ B                                  # (N, L) model w punktach czasu

# ---- indeksy klatek (rownomiernie w czasie) ---------------------------------
cele = np.arange(0.0, t.max() + 1e-9, KROK_DNI)
idx = np.unique([int(np.argmin(np.abs(t - c))) for c in cele])

# decymalny rok / etykieta daty
def etykieta(i):
    return d["daty_txt"][i]

lon_c = np.append(lon, lon[0])
def xy(latrow):
    return L.do_kartez(lon_c, np.append(latrow, latrow[0]))

def rysuj_tlo(ax):
    ax.set_aspect("equal")
    for la in range(-80, -49, 10):
        ax.add_patch(plt.Circle((0, 0), 90 + la, fill=False,
                                 color="0.82", lw=0.7, zorder=0))
        ax.text(0, 90 + la, f"{la}°", color="0.55", fontsize=7,
                ha="center", va="bottom")
    for lo in range(0, 360, 30):
        x, y = L.do_kartez([lo, lo], [-50, -90])
        ax.plot(x, y, color="0.88", lw=0.7, zorder=0)
        xt, yt = L.do_kartez(lo, -48.5)
        ax.text(xt, yt, f"{lo}°", color="0.55", fontsize=7,
                ha="center", va="center")
    ax.plot(0, 0, "k+", ms=8, zorder=1)
    ax.set_xlim(-44, 44); ax.set_ylim(-44, 44); ax.axis("off")

def render(start, end):
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    rysuj_tlo(ax)
    (lr,) = ax.plot([], [], color="#08519c", lw=2.0, zorder=4,
                    label="rzeczywisty zasieg")
    (lm,) = ax.plot([], [], color="#b30000", lw=1.8, ls="-", zorder=5,
                    label="model")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.02), fontsize=8,
              framealpha=0.9)
    tytul = ax.set_title("", fontsize=12)
    for k in range(start, end):
        i = idx[k]
        xr, yr = xy(lat[i]); lr.set_data(xr, yr)
        xm, ym = xy(LAT_hat[i]); lm.set_data(xm, ym)
        tytul.set_text(f"Zasieg lodu morskiego Antarktydy\n{etykieta(i)}")
        fig.savefig(os.path.join(KLATKI, f"frame_{k:05d}.png"),
                    dpi=100, facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "indeksy":
        print(f"LICZBA_KLATEK={len(idx)}")
        print(f"krok={KROK_DNI} dni, zakres dat: {etykieta(idx[0])} .. "
              f"{etykieta(idx[-1])}")
    elif len(sys.argv) >= 4 and sys.argv[1] == "render":
        a, b = int(sys.argv[2]), min(int(sys.argv[3]), len(idx))
        render(a, b)
        print(f"OK render [{a},{b})")
    else:
        print(__doc__)
