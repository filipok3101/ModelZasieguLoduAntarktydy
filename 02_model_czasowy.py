# -*- coding: utf-8 -*-
"""
ZADANIE 1
=========
Dla KAZDEJ dlugosci geogr. (kazdego kata) osobno: model matematyczny
szerokosci krawedzi lodu w funkcji czasu.

Model (regresja liniowa wzgledem parametrow, metoda najmniejszych kwadratow):
    lat(lon, t) = a0 + a1 * (t-t0)/rok
                  + SUM_{k=1..K} [ b_k cos(2*pi*k*t/T) + c_k sin(2*pi*k*t/T) ]
    T = 365.25 dnia  (sezonowosc),  K = 3 harmoniki,  trend liniowy a1.

Wazne:
  * NIEROWNOMIERNE PROBKOWANIE: uzywamy realnej osi czasu t [dni] (a nie numeru
    wiersza), wiec model jest poprawny mimo przejscia 2 dni -> 1 dzien oraz luki
    43-dniowej. Harmoniki sa funkcjami rzeczywistego t.
  * BRAK LODU: gdy krawedz dochodzi do wybrzeza (clamp), wartosc jest realnym,
    minimalnym zasiegiem - zostaje w dopasowaniu; raportujemy udzial takich
    punktow per dlugosc. Predykcje modelu mozna (opcjonalnie) przyciac od dolu
    do obserwowanego minimum (wybrzeza) - patrz funkcja predykcja_przycieta.

Poniewaz macierz bazowa T_mat jest WSPOLNA dla wszystkich dlugosci, jedno
wywolanie np.linalg.lstsq rozwiazuje 361 regresji naraz:
    B = argmin || T_mat @ B - LAT ||  ->  B ma ksztalt (p, L).
"""
import os
import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lib_dane as L

KAT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(KAT, "figury"); os.makedirs(FIG, exist_ok=True)
WYN = os.path.join(KAT, "wyniki"); os.makedirs(WYN, exist_ok=True)

N_HARM = 3
d = L.wczytaj()
t, lon, lat = d["t"], d["lon"], d["lat"]              # (N,), (L,), (N,L)
t0 = t.mean()

# ---- baza i rozwiazanie LS (wszystkie dlugosci naraz) ------------------------
Tm, nazwy = L.baza_czas(t, n_harm=N_HARM, trend=True, t0=t0)   # (N, p)
B, *_ = np.linalg.lstsq(Tm, lat, rcond=None)                   # (p, L)
LAT_hat = Tm @ B                                              # (N, L) predykcja

# ---- metryki dopasowania per dlugosc -----------------------------------------
res = lat - LAT_hat
ss_res = np.sum(res**2, axis=0)
ss_tot = np.sum((lat - lat.mean(axis=0))**2, axis=0)
R2 = 1.0 - ss_res / ss_tot
RMSE = np.sqrt(np.mean(res**2, axis=0))                       # stopnie
RMSE_km = RMSE * 111.0                                        # ~km

# amplituda rocznej harmoniki i trend
i_cos1 = nazwy.index("cos1"); i_sin1 = nazwy.index("sin1")
ampl_roczna = np.hypot(B[i_cos1], B[i_sin1])                  # stopnie (0-peak)
trend_na_rok = B[nazwy.index("trend[/rok]")]                  # st./rok
trend_na_dekade = trend_na_rok * 10.0

# udzial punktow "brak lodu"
maska_bl = L.maska_brak_lodu(lat)
udzial_bl = maska_bl.mean(axis=0)

# ---- zapis wspolczynnikow (do animacji / raportu) ----------------------------
np.savez(os.path.join(WYN, "model_czasowy.npz"),
         B=B, nazwy=np.array(nazwy), lon=lon, t0=t0, n_harm=N_HARM,
         R2=R2, RMSE=RMSE, ampl_roczna=ampl_roczna,
         trend_na_dekade=trend_na_dekade, udzial_bl=udzial_bl)

print("== ZADANIE 1: model czasowy per dlugosc ==")
print(f"Parametrow na dlugosc: {B.shape[0]}  (1 + trend + 2*{N_HARM} harm.)")
print(f"R^2  : sredni={R2.mean():.3f}  min={R2.min():.3f}  max={R2.max():.3f}")
print(f"RMSE : sredni={RMSE.mean():.3f}st ({RMSE.mean()*111:.1f} km)  "
      f"max={RMSE.max():.3f}st")
print(f"Trend (st./dekade): sredni={trend_na_dekade.mean():+.3f}  "
      f"zakres [{trend_na_dekade.min():+.3f}, {trend_na_dekade.max():+.3f}]")
print(f"Amplituda sezonowa (st.): sredni={ampl_roczna.mean():.2f}  "
      f"max={ampl_roczna.max():.2f}")

# ================= FIGURY =====================================================
# decymalny rok dla osi czasu
doy0 = datetime.date(*L._parse_date(d["daty_txt"][0])).timetuple().tm_yday
rok_dec = 1978 + (doy0 - 1) / 365.0 + t / 365.25

def predykcja(lon_idx, tt):
    Tt, _ = L.baza_czas(tt, n_harm=N_HARM, trend=True, t0=t0)
    return Tt @ B[:, lon_idx]

# --- fig01a: przyklady dopasowania (zoom 1995-2000) ---------------------------
przyklady = [0, 90, 180, 270]
fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
okno = (rok_dec >= 1995) & (rok_dec < 2000)
tt_gladkie = np.linspace(t[okno].min(), t[okno].max(), 2000)
rok_gladkie = 1978 + (doy0 - 1)/365.0 + tt_gladkie/365.25
for ax, j in zip(axs.ravel(), przyklady):
    ax.scatter(rok_dec[okno], lat[okno, j], s=6, color="0.45",
               label="dane", zorder=2)
    ax.plot(rok_gladkie, predykcja(j, tt_gladkie), color="#b30000", lw=1.8,
            label="model", zorder=3)
    ax.set_title(f"dlugosc {int(lon[j])}°E   "
                 f"(R²={R2[j]:.2f}, RMSE={RMSE[j]*111:.0f} km)", fontsize=10)
    ax.set_ylabel("szerokosc krawedzi [°]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
for ax in axs[-1]:
    ax.set_xlabel("rok")
fig.suptitle("Zadanie 1 — przyklady modelu czasowego (okno 1995–2000)",
             fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig01a_przyklady_dopasowania.png"),
            dpi=150, bbox_inches="tight")
plt.close(fig)

# --- fig01b: R2 i RMSE vs dlugosc ---------------------------------------------
fig, ax1 = plt.subplots(figsize=(11, 4.2))
ax1.plot(lon, R2, color="#1f6fb2", lw=1.6, label="R²")
ax1.set_xlabel("dlugosc geogr. [°E]"); ax1.set_ylabel("R²", color="#1f6fb2")
ax1.set_ylim(0, 1); ax1.grid(alpha=0.3); ax1.set_xlim(0, 360)
ax2 = ax1.twinx()
ax2.plot(lon, RMSE_km, color="#b30000", lw=1.2, alpha=0.8, label="RMSE [km]")
ax2.set_ylabel("RMSE [km]", color="#b30000")
ax1.set_title("Zadanie 1 — jakosc dopasowania wzdluz dlugosci geogr.")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig01b_R2_RMSE.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

# --- fig01c: amplituda sezonowa i trend vs dlugosc ----------------------------
fig, (axa, axb) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
axa.plot(lon, ampl_roczna, color="#2b8cbe", lw=1.6)
axa.set_ylabel("amplituda roczna [°]"); axa.grid(alpha=0.3)
axa.set_title("Zadanie 1 — amplituda sezonowa (gora) i trend liniowy (dol)")
axb.axhline(0, color="0.6", lw=0.8)
axb.plot(lon, trend_na_dekade, color="#b30000", lw=1.6)
axb.fill_between(lon, 0, trend_na_dekade,
                 where=trend_na_dekade >= 0, color="#2b8cbe", alpha=0.3)
axb.fill_between(lon, 0, trend_na_dekade,
                 where=trend_na_dekade < 0, color="#e34a33", alpha=0.3)
axb.set_ylabel("trend [°/dekade]"); axb.set_xlabel("dlugosc geogr. [°E]")
axb.set_xlim(0, 360); axb.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig01c_amplituda_trend.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

print("Zapisano figury fig01a/b/c oraz wyniki/model_czasowy.npz")
