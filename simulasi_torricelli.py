"""
simulasi_torricelli.py
Simulasi pancaran air dari lubang pada dinding wadah (hukum Torricelli + gerak parabola).

Cara pakai:  python simulasi_torricelli.py
Keluaran  :  folder  hasil/  (CSV + ringkasan.json)  dan  gambar/  (PNG), di samping berkas ini.
Ubah angka hanya pada blok PARAM di bawah.
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

FOLDER = Path(__file__).resolve().parent

# ========================= 1. PARAMETER (ubah di sini) =========================
PARAM = dict(
    g=9.81,                  # percepatan gravitasi (m/s^2)
    H_utama=0.40,            # tinggi permukaan air dari dasar wadah (m)
    H_variasi=[0.30, 0.40, 0.50],       # variasi parameter 1: tinggi air H (m)
    fraksi_h=[0.125, 0.25, 0.50, 0.75, 0.875],  # kedalaman lubang h = fraksi x H
    Cv_variasi=[0.90, 0.95, 1.00],      # variasi parameter 2: koefisien kecepatan
    dt=1e-3,                 # langkah waktu simulasi (s)
    dt_konvergensi=[8e-3, 4e-3, 2e-3, 1e-3, 5e-4],  # uji konvergensi (s)
    rho=998.0,               # massa jenis air sekitar 20 C (kg/m^3), asumsi
    D_wadah=0.10,            # diameter dalam wadah (m), rancangan eksperimen
    d_lubang=0.003,          # diameter lubang (m), rancangan eksperimen
    Cd=0.62,                 # koefisien debit lubang bertepi tajam, nilai tipikal (asumsi)
    res_ukur=0.001,          # resolusi penggaris (m)
    Cv_nominal=0.95,         # Cv nominal untuk perambatan ketidakpastian (asumsi)
    toleransi_persen=1.0,    # batas lulus uji verifikasi (%)
)


def koma(v, _=None):
    """Format angka dengan koma desimal."""
    return f"{v:g}".replace(".", ",")


# ========================= 2. MODEL (fungsi fisika) =========================
def kecepatan_torricelli(h, g, Cv=1.0):
    """v = Cv * sqrt(2 g h)   [m/s]"""
    return Cv * np.sqrt(2.0 * g * np.asarray(h, dtype=float))


def jangkauan_analitik(h, H, Cv=1.0):
    """x = 2 Cv sqrt(h (H - h))   [m]; dasar wadah = bidang tempat air jatuh"""
    h = np.asarray(h, dtype=float)
    return 2.0 * Cv * np.sqrt(h * (H - h))


def lintasan_numerik(v, y0, g, dt):
    """Integrasi Euler eksplisit gerak peluru; berhenti saat y <= 0.
    Titik jatuh dihitung dengan interpolasi linear pada langkah terakhir.
    Mengembalikan (xs, ys, x_jatuh, laju_saat_jatuh)."""
    x, y, vy = 0.0, y0, 0.0
    xs, ys = [x], [y]
    while True:
        x_b = x + v * dt
        y_b = y + vy * dt
        vy_b = vy - g * dt
        if y_b <= 0.0:
            f = y / (y - y_b)
            x_j = x + (x_b - x) * f
            vy_j = vy + (vy_b - vy) * f
            xs.append(x_j)
            ys.append(0.0)
            return np.array(xs), np.array(ys), x_j, float(np.hypot(v, vy_j))
        x, y, vy = x_b, y_b, vy_b
        xs.append(x)
        ys.append(y)


def jangkauan_numerik(h, H, g, dt, Cv=1.0):
    """Jangkauan dan laju saat jatuh dari simulasi numerik."""
    v = kecepatan_torricelli(h, g, Cv)
    _, _, xj, lj = lintasan_numerik(v, H - h, g, dt)
    return xj, lj


def faktor_kontinuitas(d, D):
    """Koreksi kecepatan karena permukaan air turun: v = faktor * sqrt(2gh)."""
    return 1.0 / np.sqrt(1.0 - (d / D) ** 4)


def waktu_turun(H0, D, d, Cd, g, frac=0.05):
    """Waktu agar tinggi air turun sebesar frac*H0 (wadah silinder, lubang kecil)."""
    A, a = np.pi * D**2 / 4, np.pi * d**2 / 4
    return (np.sqrt(H0) - np.sqrt(H0 * (1 - frac))) * A / (Cd * a) * np.sqrt(2 / g)


def u_relatif_Cv(h, H, Cv, u):
    """Ketidakpastian relatif u(Cv)/Cv dari Cv = x / (2 sqrt(h (H-h))),
    dengan u = ketidakpastian baku x, h, H (dianggap bebas)."""
    y = H - h
    x_ideal = 2.0 * np.sqrt(h * y)
    d_x = 1.0 / x_ideal
    d_h = -Cv * (H - 2 * h) / (2 * h * y)
    d_H = -Cv / (2 * y)
    return np.sqrt((d_x * u) ** 2 + (d_h * u) ** 2 + (d_H * u) ** 2) / Cv


# ========================= 3. HITUNG, VERIFIKASI, SIMPAN =========================
def tulis_csv(nama, header, baris, folder):
    folder.mkdir(exist_ok=True)
    with open(folder / nama, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(baris)


def hitung_semua(P=PARAM):
    g, dt, H = P["g"], P["dt"], P["H_utama"]
    tol = P["toleransi_persen"]
    R = {}

    # --- tabel utama (H utama, Cv = 1) ---
    h = np.array(P["fraksi_h"]) * H
    y = H - h
    v = kecepatan_torricelli(h, g)
    t = np.sqrt(2 * y / g)
    xa = jangkauan_analitik(h, H)
    hasil_num = [jangkauan_numerik(hh, H, g, dt) for hh in h]
    xn = np.array([a for a, _ in hasil_num])
    lj = np.array([b for _, b in hasil_num])
    sel = (xn - xa) / xa * 100
    R["utama"] = dict(h=h, y=y, v=v, t=t, x_analitik=xa, x_numerik=xn, selisih_persen=sel)

    # --- variasi H ---
    R["variasi_H"] = []
    for Hk in P["H_variasi"]:
        hk = np.array(P["fraksi_h"]) * Hk
        xak = jangkauan_analitik(hk, Hk)
        xnk = np.array([jangkauan_numerik(hh, Hk, g, dt)[0] for hh in hk])
        grid = np.arange(0.005, Hk, 0.005)
        xg = np.array([jangkauan_numerik(hh, Hk, g, dt)[0] for hh in grid])
        R["variasi_H"].append(dict(H=Hk, h=hk, x_analitik=xak, x_numerik=xnk,
                                   h_optimum_numerik=float(grid[np.argmax(xg)]),
                                   x_maks_numerik=float(xg.max())))

    # --- variasi Cv (H utama) ---
    R["variasi_Cv"] = []
    for Cv in P["Cv_variasi"]:
        vk = kecepatan_torricelli(h, g, Cv)
        xak = jangkauan_analitik(h, H, Cv)
        xnk = np.array([jangkauan_numerik(hh, H, g, dt, Cv)[0] for hh in h])
        R["variasi_Cv"].append(dict(Cv=Cv, v=vk, x_analitik=xak, x_numerik=xnk))

    # --- verifikasi ---
    uji = []
    # V1 perhitungan manual
    x_manual = 2 * np.sqrt(0.10 * 0.30)  # H=0,40; h=0,10 -> 2 sqrt(0,03)
    x_n, _ = jangkauan_numerik(0.10, 0.40, g, dt)
    s = abs(x_n - x_manual) / x_manual * 100
    uji.append(("V1 Hitungan manual (H=0,40; h=0,10 m)", x_n, x_manual, s, s < tol))
    # V2 simetri h <-> H-h
    pasang = [(0.125, 0.875), (0.25, 0.75)]
    sm = 0.0
    for a, b in pasang:
        xa_, _ = jangkauan_numerik(a * H, H, g, dt)
        xb_, _ = jangkauan_numerik(b * H, H, g, dt)
        sm = max(sm, abs(xa_ - xb_) / max(xa_, xb_) * 100)
    uji.append(("V2 Simetri x(h) = x(H-h)", sm, 0.0, sm, sm < tol))
    # V3 posisi maksimum
    for rec in R["variasi_H"]:
        if abs(rec["H"] - H) < 1e-12:
            hopt = rec["h_optimum_numerik"]
            xmax = rec["x_maks_numerik"]
    s3 = abs(hopt - H / 2) / (H / 2) * 100
    uji.append(("V3 Posisi maksimum h* = H/2 (m)", hopt, H / 2, s3, abs(hopt - H / 2) <= 0.0051))
    s3b = abs(xmax - H) / H * 100
    uji.append(("V3b Jangkauan maksimum = H (m)", xmax, H, s3b, s3b < tol))
    # V4 energi: laju saat jatuh = sqrt(2 g H)
    ref = np.sqrt(2 * g * H)
    s4 = float(np.max(np.abs(lj - ref) / ref * 100))
    uji.append(("V4 Laju saat jatuh = sqrt(2gH) (m/s)", float(lj.mean()), ref, s4, s4 < tol))
    # V5 kolaps x/H terhadap h/H untuk semua H
    s5 = 0.0
    for rec in R["variasi_H"]:
        ksi = rec["h"] / rec["H"]
        s5 = max(s5, float(np.max(np.abs(rec["x_numerik"] / rec["H"] - 2 * np.sqrt(ksi * (1 - ksi))))))
    uji.append(("V5 Kolaps x/H terhadap h/H (selisih maks, tanpa satuan)", s5, 0.0, s5 * 100, s5 * 100 < tol))
    # V6 linearitas terhadap Cv
    s6 = 0.0
    for rec in R["variasi_Cv"]:
        s6 = max(s6, float(np.max(np.abs(rec["x_numerik"] / R["variasi_Cv"][-1]["x_numerik"] - rec["Cv"] / R["variasi_Cv"][-1]["Cv"]))))
    uji.append(("V6 x proporsional terhadap Cv (selisih maks)", s6, 0.0, s6 * 100, s6 < 1e-9))
    # V7 konvergensi (h = 0,10 m)
    dts = np.array(P["dt_konvergensi"])
    errs = np.array([abs(jangkauan_numerik(0.10, 0.40, g, d_)[0] - x_manual) / x_manual * 100 for d_ in dts])
    orde = float(np.polyfit(np.log10(dts), np.log10(errs), 1)[0])
    uji.append(("V7 Orde konvergensi (kemiringan log-log)", orde, 1.0, abs(orde - 1) * 100, 0.8 <= orde <= 1.2))
    R["konvergensi"] = dict(dt=dts, galat_persen=errs, orde=orde)
    R["verifikasi"] = uji

    # --- instrumentasi ---
    u = P["res_ukur"] / (2 * np.sqrt(3))
    uCv = np.array([u_relatif_Cv(hh, H, P["Cv_nominal"], u) * 100 for hh in h])
    # pemeriksaan turunan dengan beda hingga
    def Cv_dari(x, hh, HH):
        return x / (2 * np.sqrt(hh * (HH - hh)))
    hh = 0.10
    x0 = P["Cv_nominal"] * 2 * np.sqrt(hh * (H - hh))
    e = 1e-7
    dx = (Cv_dari(x0 + e, hh, H) - Cv_dari(x0 - e, hh, H)) / (2 * e)
    dh = (Cv_dari(x0, hh + e, H) - Cv_dari(x0, hh - e, H)) / (2 * e)
    dH = (Cv_dari(x0, hh, H + e) - Cv_dari(x0, hh, H - e)) / (2 * e)
    uc_fd = np.sqrt((dx * u) ** 2 + (dh * u) ** 2 + (dH * u) ** 2) / P["Cv_nominal"] * 100
    uc_an = u_relatif_Cv(hh, H, P["Cv_nominal"], u) * 100
    p = P["rho"] * g * h
    uv = 0.5 * u / h * 100
    R["instrumen"] = dict(u_baku_mm=u * 1000, h=h, p_gauge=p, u_v_persen=uv, u_Cv_persen=uCv,
                          cek_beda_hingga=(uc_an, float(uc_fd)),
                          dp_butuh_1persen=float(0.02 * p.min()))

    # --- batas validitas ---
    rasio = [0.03, 0.10, 0.30]
    R["validitas"] = dict(
        d_per_D=rasio, faktor=[float(faktor_kontinuitas(r, 1.0)) for r in rasio],
        t5=float(waktu_turun(H, P["D_wadah"], P["d_lubang"], P["Cd"], g)),
        d_per_D_rancangan=P["d_lubang"] / P["D_wadah"],
        faktor_rancangan=float(faktor_kontinuitas(P["d_lubang"], P["D_wadah"])),
        Re_min=float(kecepatan_torricelli(h.min(), g) * P["d_lubang"] / 1.0e-6),  # nu = 1e-6 m2/s
    )
    return R


def simpan_hasil(R, P=PARAM):
    folder = FOLDER / "hasil"
    u = R["utama"]
    tulis_csv("tabel_utama.csv", ["h_m", "y_m", "v_m_per_s", "t_jatuh_s", "x_analitik_m", "x_numerik_m", "selisih_persen"],
              zip(*[u[k] for k in ["h", "y", "v", "t", "x_analitik", "x_numerik", "selisih_persen"]]), folder)
    baris = []
    for rec in R["variasi_H"]:
        for hh, xa, xn in zip(rec["h"], rec["x_analitik"], rec["x_numerik"]):
            baris.append([rec["H"], hh, xa, xn])
    tulis_csv("variasi_H.csv", ["H_m", "h_m", "x_analitik_m", "x_numerik_m"], baris, folder)
    baris = []
    for rec in R["variasi_Cv"]:
        for hh, vv, xa, xn in zip(R["utama"]["h"], rec["v"], rec["x_analitik"], rec["x_numerik"]):
            baris.append([rec["Cv"], hh, vv, xa, xn])
    tulis_csv("variasi_Cv.csv", ["Cv", "h_m", "v_m_per_s", "x_analitik_m", "x_numerik_m"], baris, folder)
    tulis_csv("verifikasi.csv", ["uji", "nilai_numerik", "pembanding", "selisih_persen", "lulus"],
              [[a, b, c, d, "ya" if e else "tidak"] for a, b, c, d, e in R["verifikasi"]], folder)
    k = R["konvergensi"]
    tulis_csv("konvergensi.csv", ["dt_s", "galat_persen"], zip(k["dt"], k["galat_persen"]), folder)
    i = R["instrumen"]
    tulis_csv("instrumentasi.csv", ["h_m", "p_gauge_Pa", "u_v_persen", "u_Cv_persen"],
              zip(i["h"], i["p_gauge"], i["u_v_persen"], i["u_Cv_persen"]), folder)

    def ke_py(o):
        if isinstance(o, dict):
            return {a: ke_py(b) for a, b in o.items()}
        if isinstance(o, (list, tuple)):
            return [ke_py(b) for b in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        return o
    with open(folder / "ringkasan.json", "w", encoding="utf-8") as f:
        json.dump(ke_py({"param": P, **R}), f, indent=1, ensure_ascii=False)


# ========================= 4. GRAFIK =========================
WARNA = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
MARKER = ["o", "s", "^", "D", "v"]
GARIS = ["-", "--", "-.", ":", (0, (5, 1))]


def gaya():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 300,
        "xtick.direction": "out", "ytick.direction": "out",
    })


def _koma_axes(ax, x=True, y=True):
    if x:
        ax.xaxis.set_major_formatter(FuncFormatter(koma))
    if y:
        ax.yaxis.set_major_formatter(FuncFormatter(koma))


def gambar_skema(P=PARAM):
    gaya()
    g, H = P["g"], P["H_utama"]
    h = 0.12
    y0 = H - h
    xl = 2 * np.sqrt(h * y0)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.set_aspect("equal")
    ax.axis("off")
    # wadah dan air
    ax.fill([-0.12, 0, 0, -0.12], [0, 0, H, H], color="#9ecae1", alpha=0.6, lw=0)
    ax.plot([-0.12, -0.12, 0, 0], [H + 0.03, 0, 0, y0 - 0.006], color="k", lw=1.2)
    ax.plot([0, 0], [y0 + 0.006, H + 0.03], color="k", lw=1.2)
    ax.plot([-0.19, 0.62], [0, 0], color="0.3", lw=1.0)
    # pancaran
    xs = np.linspace(0, xl, 100)
    ax.plot(xs, y0 - xs**2 / (4 * h), color=WARNA[0], lw=1.6)
    ax.plot([xl], [0], "o", color=WARNA[0], ms=4)
    # ukuran
    def panah(x1, y1, x2, y2, teks, dx, dy, ha="center"):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="<->", lw=0.8, color="k"))
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, teks, fontsize=8, ha=ha, va="center")
    panah(-0.165, 0, -0.165, H, "$H$", -0.02, 0)
    panah(-0.04, y0, -0.04, H, "$h$", 0.015, 0)
    panah(-0.04, 0, -0.04, y0, "$y$", 0.015, 0)
    panah(0, -0.035, xl, -0.035, "$x$", 0, -0.03)
    ax.annotate("permukaan bebas", (-0.06, H), (0.12, H + 0.045), fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"), ha="left", va="center")
    ax.annotate("lubang", (0, y0), (0.16, y0 + 0.07), fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"), ha="left", va="center")
    ax.text(0.30, y0 - 0.075, r"$v=\sqrt{2gh}$", fontsize=7, color=WARNA[0], ha="left")
    ax.annotate("", (0.5, 0.22), (0.5, 0.32), arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.text(0.52, 0.27, "$g$", fontsize=8, va="center")
    ax.set_xlim(-0.22, 0.64)
    ax.set_ylim(-0.08, H + 0.08)
    return fig


def gambar_lintasan(R, P=PARAM):
    gaya()
    g, H = P["g"], P["H_utama"]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for i, hh in enumerate(R["utama"]["h"]):
        v = kecepatan_torricelli(hh, g)
        xs, ys, _, _ = lintasan_numerik(v, H - hh, g, P["dt"])
        ax.plot(xs, ys, color=WARNA[i], ls=GARIS[i], lw=1.4, label=f"$h$ = {koma(round(hh, 3))} m")
        ax.plot([R["utama"]["x_analitik"][i]], [0], marker=MARKER[i], color=WARNA[i], ms=5,
                mfc="white", mew=1.1, ls="none", clip_on=False)
    ax.set_aspect("equal")
    ax.set_xlabel("Jarak mendatar $x$ (m)")
    ax.set_ylabel("Tinggi di atas dasar (m)")
    ax.set_ylim(0, 0.38)
    ax.set_xlim(0, 0.43)
    ax.legend(loc="upper right", handlelength=2.2, labelspacing=0.3)
    _koma_axes(ax)
    fig.tight_layout()
    return fig


def gambar_variasi_H(R, P=PARAM):
    gaya()
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for i, rec in enumerate(R["variasi_H"]):
        Hk = rec["H"]
        hs = np.linspace(0, Hk, 200)
        ax.plot(hs, jangkauan_analitik(hs, Hk), color=WARNA[i], ls=GARIS[i], lw=1.4,
                label=f"$H$ = {koma(Hk)} m")
        ax.plot(rec["h"], rec["x_numerik"], marker=MARKER[i], color=WARNA[i], ms=4.5,
                mfc="white", mew=1.1, ls="none")
        ax.plot([Hk / 2], [Hk], marker="*", color=WARNA[i], ms=9, mec="k", mew=0.5, ls="none", clip_on=False)
    ax.set_xlabel("Kedalaman lubang $h$ (m)")
    ax.set_ylabel("Jangkauan $x$ (m)")
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 0.55)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.8, columnspacing=0.9)
    _koma_axes(ax)
    fig.tight_layout()
    return fig


def gambar_variasi_Cv(R, P=PARAM):
    gaya()
    g, H = P["g"], P["H_utama"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.5))
    hs = np.linspace(0, H, 200)
    for i, rec in enumerate(R["variasi_Cv"]):
        Cv = rec["Cv"]
        lab = f"$C_v$ = {koma(Cv)}"
        a1.plot(hs, kecepatan_torricelli(hs, g, Cv), color=WARNA[i], ls=GARIS[i], lw=1.4, label=lab)
        a1.plot(R["utama"]["h"], rec["v"], marker=MARKER[i], color=WARNA[i], ms=4.5, mfc="white", mew=1.1, ls="none")
        a2.plot(hs, jangkauan_analitik(hs, H, Cv), color=WARNA[i], ls=GARIS[i], lw=1.4, label=lab)
        a2.plot(R["utama"]["h"], rec["x_numerik"], marker=MARKER[i], color=WARNA[i], ms=4.5, mfc="white", mew=1.1, ls="none")
    a1.set_xlabel("Kedalaman lubang $h$ (m)")
    a1.set_ylabel("Kecepatan semburan $v$ (m/s)")
    a2.set_xlabel("Kedalaman lubang $h$ (m)")
    a2.set_ylabel("Jangkauan $x$ (m)")
    a1.legend(loc="upper left", handlelength=2.2, labelspacing=0.3)
    a2.legend(loc="lower center", handlelength=2.2, labelspacing=0.3)
    a1.text(-0.2, 1.02, "(a)", transform=a1.transAxes, fontweight="bold")
    a2.text(-0.2, 1.02, "(b)", transform=a2.transAxes, fontweight="bold")
    for a in (a1, a2):
        _koma_axes(a)
        a.set_xlim(0, H)
        a.set_ylim(bottom=0)
    fig.tight_layout()
    return fig


def gambar_konvergensi(R, P=PARAM):
    gaya()
    k = R["konvergensi"]
    dt_ms = k["dt"] * 1000
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.loglog(dt_ms, k["galat_persen"], "o-", color=WARNA[0], mfc="white", mew=1.1, ms=5,
              label=f"simulasi (orde ≈ {koma(round(k['orde'], 2))})")
    ref = k["galat_persen"][0] * (dt_ms / dt_ms[0])
    ax.loglog(dt_ms, ref, "--", color="0.35", lw=1.0, label="kemiringan 1")
    ax.set_xticks(dt_ms)
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2])
    ax.minorticks_off()
    _koma_axes(ax)
    ax.set_xlabel("Langkah waktu $\\Delta t$ (ms)")
    ax.set_ylabel("Galat relatif jangkauan (%)")
    ax.legend(loc="upper left", handlelength=2.2)
    fig.tight_layout()
    return fig


def simpan_gambar(R, P=PARAM):
    folder = FOLDER / "gambar"
    folder.mkdir(exist_ok=True)
    pembuat = {
        "gambar1_skema.png": lambda: gambar_skema(P),
        "gambar2_lintasan.png": lambda: gambar_lintasan(R, P),
        "gambar3_variasi_H.png": lambda: gambar_variasi_H(R, P),
        "gambar4_variasi_Cv.png": lambda: gambar_variasi_Cv(R, P),
        "gambar5_konvergensi.png": lambda: gambar_konvergensi(R, P),
    }
    for nama, f in pembuat.items():
        fig = f()
        fig.savefig(folder / nama, bbox_inches="tight")
        plt.close(fig)


# ========================= 5. PROGRAM UTAMA =========================
def main():
    R = hitung_semua(PARAM)
    simpan_hasil(R, PARAM)
    simpan_gambar(R, PARAM)
    print("Uji verifikasi:")
    for nama, a, b, s, ok in R["verifikasi"]:
        print(f"  {nama:60s} {a:10.5f} {b:10.5f} {s:9.4f} {'LULUS' if ok else 'GAGAL'}")
    print("Selesai. Lihat folder hasil/ dan gambar/.")
    return R


if __name__ == "__main__":
    main()
