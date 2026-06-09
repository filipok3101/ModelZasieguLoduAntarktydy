# -*- coding: utf-8 -*-
"""
lib_dane.py
===========
Wspolny modul do wczytywania i wstepnego przetwarzania danych o zasiegu
lodu morskiego wokol Antarktydy.  Nacisk na NumPy.

Uklad danych (plik daily_ice_edge.csv):
  - kolumna 0  : Date  (data pomiaru, format dd-Mon-RRRR)
  - kolumny 1.. : longitude_0E ... longitude_360E  (361 dlugosci geogr.)
  - kazda wartosc = SZEROKOSC GEOGRAFICZNA krawedzi lodu (stopnie, ujemne,
    polkula poludniowa) dla danej dlugosci i daty.  Im wartosc blizsza 0
    (bardziej na polnoc) -> tym WIEKSZY zasieg lodu; im blizej -90 (bieguna)
    -> tym MNIEJSZY zasieg (lod cofniety do wybrzeza).

Wlasciwosci zbioru (wykryte automatycznie ponizej):
  - 9530 dat: 1978-10-26 .. 2009-05-16
  - probkowanie co 2 dni do 1987-07-09, dalej co 1 dzien; jedna luka 43 dni
    (1987-12-02 -> 1988-01-14, znana przerwa SMMR/SSM-I)
  - "brak lodu" dla danego kata = krawedz dochodzi do wybrzeza, wartosc jest
    przyciueta (clamp) do stalej szerokosci wybrzeza (np. -78.700158 przy 195E,
    Morze Rossa, w lecie).
"""
import numpy as np
import os

# ------------------------------------------------------------------ sciezki
KAT = os.path.dirname(os.path.abspath(__file__))

def znajdz_csv(kat=KAT):
    for n in os.listdir(kat):
        if n.lower().startswith("daily_ice_edge") and n.lower().endswith(".csv"):
            return os.path.join(kat, n)
    raise FileNotFoundError("Nie znaleziono pliku daily_ice_edge*.csv w " + kat)

# ------------------------------------------------------------------ wczytanie
_MIESIACE = {m: i+1 for i, m in enumerate(
    ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])}

def _parse_date(s):
    """ '26-Oct-1978' -> (rok, mies, dzien) bez zaleznosci od pandas/locale """
    d, m, y = s.split("-")
    return int(y), _MIESIACE[m], int(d)

def _ordinal(y, m, d):
    """Numer dnia (proleptyczny kalendarz gregorianski) - czysta arytmetyka."""
    import datetime
    return datetime.date(y, m, d).toordinal()

def wczytaj(path=None):
    """
    Zwraca slownik z polami:
      daty_txt : (N,)  oryginalne napisy dat
      t        : (N,)  czas w dniach od pierwszego pomiaru (float, realna os)
      lon      : (L,)  dlugosci geogr. w stopniach (0..360)
      lat      : (N,L) szerokosc krawedzi lodu (stopnie, ujemna)
      N, L     : wymiary
    """
    if path is None:
        path = znajdz_csv()
    # naglowek -> dlugosci
    with open(path, "r") as f:
        header = f.readline().strip().split(",")
    lon = np.array([int(h.replace("longitude_", "").replace("E", ""))
                    for h in header[1:]], dtype=float)
    # dane
    daty_txt = []
    rows = []
    with open(path, "r") as f:
        f.readline()  # naglowek
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            daty_txt.append(parts[0])
            rows.append(parts[1:])
    lat = np.array(rows, dtype=float)             # (N, L)
    daty_txt = np.array(daty_txt)
    ords = np.array([_ordinal(*_parse_date(s)) for s in daty_txt], dtype=float)
    t = ords - ords[0]                            # dni od poczatku
    return dict(daty_txt=daty_txt, t=t, lon=lon, lat=lat,
                N=lat.shape[0], L=lat.shape[1], ords=ords)

# ------------------------------------------------------------------ clamp / brak lodu
def maska_brak_lodu(lat, prog_powtorzen=20):
    """
    Wykrywa "clamp" wybrzeza: wartosci, ktore w danej kolumnie powtarzaja sie
    identycznie wiele razy i sa skrajnie przypolarne (brak lodu morskiego -
    krawedz lezy na wybrzezu).  Zwraca maske bool (N,L) True = brak lodu.

    Detekcja: dla kazdej kolumny bierzemy najczestsza wartosc; jesli wystepuje
    >= prog_powtorzen razy i jest bardziej przypolarna niz -75 st., uznajemy te
    wystapienia za clamp.
    """
    N, L = lat.shape
    maska = np.zeros((N, L), dtype=bool)
    for j in range(L):
        kol = lat[:, j]
        uniq, cnt = np.unique(kol, return_counts=True)
        for v, c in zip(uniq, cnt):
            if c >= prog_powtorzen and v < -75.0:
                maska[kol == v, j] = True
    return maska

# ------------------------------------------------------------------ geometria
def do_kartez(lon_deg, lat_deg):
    """
    Rzut azymutalny (biegunowy) na plaszczyzne: promien = wspolszerokosc
    (90 + lat), kat = dlugosc.  Biegun poludniowy w srodku.
    Zwraca (x, y) gdzie x = r*sin(lon), y = r*cos(lon)  (0E u gory).
    """
    r = 90.0 + np.asarray(lat_deg)         # 0 na biegunie, rosnie na polnoc
    th = np.deg2rad(np.asarray(lon_deg))
    x = r * np.sin(th)
    y = r * np.cos(th)
    return x, y

# ------------------------------------------------------------------ baza czasowa
OKRES = 365.25  # dni w roku (sezonowosc)

def baza_czas(t, n_harm=3, trend=True, t0=None):
    """
    Macierz bazowa modelu czasowego (least squares).
    Kolumny: [1, (t-t0), cos(2pi k t/T), sin(2pi k t/T) dla k=1..n_harm].
    Zwraca (T_mat, nazwy).
    """
    t = np.asarray(t, dtype=float)
    if t0 is None:
        t0 = t.mean()
    cols = [np.ones_like(t)]
    nazwy = ["const"]
    if trend:
        cols.append((t - t0) / 365.25)      # trend w jednostkach "na rok"
        nazwy.append("trend[/rok]")
    for k in range(1, n_harm + 1):
        w = 2 * np.pi * k / OKRES
        cols.append(np.cos(w * t)); nazwy.append(f"cos{k}")
        cols.append(np.sin(w * t)); nazwy.append(f"sin{k}")
    return np.column_stack(cols), nazwy

def baza_lon(lon_deg, n_harm=6):
    """
    Macierz bazowa w dlugosci geogr. (Fourier na okregu, okres 360 st.).
    Kolumny: [1, cos(m*lon), sin(m*lon) dla m=1..n_harm].
    """
    lam = np.deg2rad(np.asarray(lon_deg, dtype=float))
    cols = [np.ones_like(lam)]
    nazwy = ["const"]
    for m in range(1, n_harm + 1):
        cols.append(np.cos(m * lam)); nazwy.append(f"cos{m}lon")
        cols.append(np.sin(m * lam)); nazwy.append(f"sin{m}lon")
    return np.column_stack(cols), nazwy

# ------------------------------------------------------------------ test
if __name__ == "__main__":
    d = wczytaj()
    print("Plik:", znajdz_csv())
    print("N (dat):", d["N"], " L (dlugosci):", d["L"])
    print("Zakres czasu [dni]:", d["t"].min(), "..", d["t"].max())
    print("Zakres szerokosci:", np.round(d["lat"].min(), 2),
          "..", np.round(d["lat"].max(), 2))
    m = maska_brak_lodu(d["lat"])
    print("Punktow 'brak lodu' (clamp):", int(m.sum()),
          " w kolumnach:", np.where(m.any(axis=0))[0])
