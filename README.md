# Hukum Torricelli: Pengaruh Kedalaman Lubang terhadap Kecepatan Semburan dan Jangkauan Pancaran Air

Tugas Fisika Terapan, Departemen Teknik Instrumentasi, Fakultas Vokasi ITS.

**Penulis:** Muhammad Danish Safaraz (2042261057) dan Dhenara Khanza Laudya (2042261051)

## Ringkasan
Wadah air berlubang dimodelkan dengan hukum Torricelli dan gerak peluru: `v = Cv·sqrt(2gh)` dan `x = 2·Cv·sqrt(h(H-h))`, dengan jangkauan maksimum `Cv·H` pada `h = H/2`. Parameter yang divariasikan: tinggi air `H`, kedalaman lubang `h`, dan koefisien kecepatan `Cv`. Integrasi numerik (Euler eksplisit, interpolasi linear di titik jatuh) diverifikasi terhadap hitungan manual, simetri, `h*`, kecepatan jatuh, kolaps data, dan konvergensi (8 uji, semuanya lulus pada batas 1%).

> **Catatan jujur:** kajian ini murni numerik, tanpa pengukuran fisik. Parameter seperti diameter wadah dan lubang, `Cd`, dan viskositas adalah asumsi.

## Cara menjalankan
```bash
pip install -r requirements.txt
python simulasi_torricelli.py
```
Program mencetak hasil uji verifikasi, lalu menulis ulang `hasil/` (CSV dan `ringkasan.json`) dan `gambar/` (5 PNG). Tidak ada bilangan acak.

## Mengubah parameter
Ubah hanya blok `PARAM` di bagian atas `simulasi_torricelli.py` (`H_variasi`, `fraksi_h`, `Cv_variasi`, `dt`, `D_wadah`, `d_lubang`, `res_ukur`, dll.).

## Struktur repositori
```
.
├── simulasi_torricelli.py  program utama
├── laporan.tex             laporan format IEEEtran, bahasa Indonesia
├── laporan_pratinjau.pdf   pratinjau hasil kompilasi
├── requirements.txt
├── hasil/                  tabel CSV dan ringkasan.json
└── gambar/                 gambar1 sampai gambar5 (PNG)
```
Kompilasi laporan: unggah `laporan.tex` dan folder `gambar/` ke Overleaf (butuh kelas IEEEtran), atau `pdflatex laporan.tex` dua kali.

## Kontribusi anggota
| Anggota | Bagian yang dikerjakan |
|---|---|
| Muhammad Danish Safaraz | (Analisis Konsep Fisika & Python) |
| Dhenara Khanza Laudya | (Menyusun Laporan LaTex, Memahami Konsep Fisika) |

## Acuan
- A. Radhy, *Modul Fisika Terapan, Part 1: Dinamika Rotasi*, Edisi 1.0, Dept. Teknik Instrumentasi, Fakultas Vokasi ITS, 2026 (acuan rubrik).
- Daftar pustaka lengkap ada di `laporan.tex`.
