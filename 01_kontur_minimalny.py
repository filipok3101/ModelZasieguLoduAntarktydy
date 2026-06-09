# -*- coding: utf-8 -*-
"""
ZADANIE 0
=========
Kontur MINIMALNEGO zasiegu lodu morskiego w calym analizowanym okresie,
dla wszystkich katow (dlugosci geogr.).

Idea: dla kazdej dlugosci bierzemy NAJBARDZIEJ PRZYPOLARNA (najmniejsza, tj.
najbardziej ujemna) szerokosc krawedzi lodu z calej historii pomiarow:
    lat_min(lon) = min_t  lat(t, lon)
Jest to polozenie krawedzi przy minimalnym zasiegu (letnie minimum) - obrys
ten z grubsza pokrywa sie z linia brzegowa Antarktydy.

Dla kontekstu rysujemy obwiednie: minimum, srednia i maksimum zasiegu.
Rzut: azymutalny biegunowy (biegun pol. w srodku, promien = 90+lat).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lib_dane as L

KAT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(KAT, "figury"); os.makedirs(FIG, exist_ok=True)
WYN = os.path.join(KAT, "wyniki"); os.makedirs(WYN, exist_ok=True)

d = L.wczytaj()
lat, lon = d["lat"], d["lon"]                  # (N,L), (L,)

# --- statystyki po czasie dla kazdej dlugosci ---------------------------------
lat_min = lat.min(axis=0)     # minimalny zasieg (krawedz najdalej na pd.)
lat_max = lat.max(axis=0)     # maksymalny zasieg (krawedz najdalej na pn.)
lat_sr  = lat.mean(axis=0)    # sredni zasieg

np.savez(os.path.join(WYN, "kontur_statystyki.npz"),
         lon=lon, lat_min=lat_min, lat_max=lat_max, lat_sr=lat_sr)

# --- pomocnicze: zamkniecie krzywej i rzut ------------------------------------
def zamknij(a):
    return np.append(a, a[0])

lon_c = zamknij(lon)
def xy(latv):
    return L.do_kartez(lon_c, zamknij(latv))

# ============================== RYSUNEK ======================================
fig, ax = plt.subplots(figsize=(9, 9))
ax.set_aspect("equal")

# okregi rownolezikowe (siatka) co 10 stopni
for la in range(-80, -49, 10):
    r = 90 + la
    circ = plt.Circle((0, 0), r, fill=False, color="0.8", lw=0.8, zorder=0)
    ax.add_patch(circ)
    ax.text(0, r, f"{la}°", color="0.5", fontsize=8, ha="center", va="bottom")

# poludniki co 30 stopni
for lo in range(0, 360, 30):
    x, y = L.do_kartez([lo, lo], [-50, -90])
    ax.plot(x, y, color="0.85", lw=0.8, zorder=0)
    xt, yt = L.do_kartez(lo, -49.0)
    ax.text(xt, yt, f"{lo}°E", color="0.5", fontsize=8, ha="center", va="center")

# obwiednia: obszar miedzy maks. a min. zasiegiem (sezonowa zmiennosc)
xmin, ymin = xy(lat_min)
xmax, ymax = xy(lat_max)
ax.fill(np.r_[xmax, xmin[::-1]], np.r_[ymax, ymin[::-1]],
        color="#bcd6ec", alpha=0.6, zorder=1,
        label="Zmiennosc sezonowa (min–max)")

# srednia
xs, ys = xy(lat_sr)
ax.plot(xs, ys, color="#1f6fb2", lw=1.4, ls="--", zorder=3,
        label="Sredni zasieg")

# maksymalny zasieg
ax.plot(xmax, ymax, color="#2b8cbe", lw=1.2, zorder=3,
        label="Maksymalny zasieg (zima)")

# MINIMALNY zasieg - glowny wynik (obrys ~ wybrzeze Antarktydy)
ax.plot(xmin, ymin, color="#b30000", lw=2.4, zorder=4,
        label="MINIMALNY zasieg (~ wybrzeze Antarktydy)")
ax.fill(xmin, ymin, color="#f4cccc", alpha=0.5, zorder=2)

# biegun
ax.plot(0, 0, "k+", ms=10, zorder=5)
ax.text(0, -1.5, "Biegun pd.", fontsize=8, ha="center", va="top", color="0.3")

ax.set_xlim(-42, 42); ax.set_ylim(-42, 42)
ax.axis("off")
ax.set_title("Zadanie 0 — Minimalny zasieg lodu morskiego Antarktydy\n"
             "(1978–2009, wszystkie dlugosci geogr.)", fontsize=13)
ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.0), fontsize=9,
          framealpha=0.9)

plt.tight_layout()
out = os.path.join(FIG, "fig00_kontur_minimalny.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print("Zapisano:", out)
print("Min szer. (najglebszy zasieg do bieguna):", round(float(lat_min.min()), 2),
      "przy lon", int(lon[lat_min.argmin()]), "E")
print("Najbardziej na pn. siegajacy punkt krawedzi min:",
      round(float(lat_min.max()), 2), "przy lon", int(lon[lat_min.argmax()]), "E")
