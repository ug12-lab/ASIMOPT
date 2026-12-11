[Uploading README.md…]()
# ASIMOPT — Asymmetric Loss Function and Imbalance Cost Optimization for Renewable Energy Forecasting in the Türkiye Electricity Market

**Gaziantep University — Faculty of Engineering — ENG 499 Multi-Disciplinary Project**

- **Live Interactive Dashboard (Streamlit Cloud):** [https://asimopt.streamlit.app](https://asimopt.streamlit.app)
- **Live REST API Summary (Render):** [https://asimopt.onrender.com/api/v1/summary](https://asimopt.onrender.com/api/v1/summary)
- **Project Advisor:** Asst. Prof. Dr. Gözde Özsert Yiğit (Department of Computer Engineering)

---

## 1. Project Overview

ASIMOPT evaluates the theoretical upper bound and realistic operational performance of asymmetric loss-based renewable energy forecasting under actual EPİAŞ Day-Ahead Market (PTF) and Balancing Power Market (SMF) settlement prices in Türkiye.

### Key Methodological Conventions
- **Homogeneous Dataset Window:** `01.01.2022 00:00` – `31.12.2025 23:00` (`35,064` consecutive hourly records). The 24 hours of `01.01.2026` are explicitly excluded to avoid mixing incompatible post-2026 balancing settlement rules.
- **Leak-Free Feature Causality:** Primary benchmark enforces a strict `≥ 48-hour` lag (`min_gecikme=48`) across all endogenous production and market variables to guarantee pre-gate-closure availability; a `≥ 24-hour` lag suite (`min_gecikme=24`) is provided as a supplementary comparison.
- **Chronological Split:** 80% training (`27,879` hours) / 20% out-of-sample test (`6,970` hours) without shuffling. No separate validation split is used because all LightGBM hyperparameters are fixed *a priori* (`n_estimators=200` for production models, `150` for auxiliary direction/$\tau$ models, `learning_rate=0.05`, `num_leaves=31`, `random_state=42`, `n_jobs=1`).
- **Consistent Asymmetry Clipping & System-Direction Partition:** Hourly optimal asymmetry ratio $\tau_t^* = \pi_{t,\text{surplus}} / (\pi_{t,\text{surplus}} + \pi_{t,\text{deficit}})$ is clipped uniformly to $[0.05, 0.95]$ across all modules. Both the system-direction cost breakdown (Table 6) and the direction confusion matrix (Table 7) use the exact same binary partition: Energy Surplus ($\tau_t^* > 0.50$, `2,052` test hours) vs. Energy Deficit / Balanced ($\tau_t^* \le 0.50$, `4,918` test hours).
- **EPİAŞ Solar Telemetry Note:** The real-time EPİAŞ solar series reflects predominantly licensed utility-scale power plants (OSOS/SCADA metered); unlicensed distributed PV generation is netted out of system load. Minor negative nighttime values represent plant auxiliary consumption.

---

## 2. Repository Structure

| File / Folder | Role |
| :--- | :--- |
| `birlesik_veri.csv` | Hourly EPİAŞ dataset (PTF, SMF, PDF, NDF, wind, solar, hydro, thermal, total generation). |
| `features.py` | Data loading, `2025-12-31 23:00` cutoff, penalty & $\tau^*$ computation, leak-free `≥48h` / `≥24h` feature engineering, chronological 80/20 split. |
| `model.py` | Deterministic training of all 7 LightGBM (`v4.5.0`) models (MSE, Fixed $\tau \in \{0.30, 0.50, 0.70\}$, Embedded Custom Asymmetric Objective, Realistic $\hat{\tau}_t$ Selection, Oracle $\tau_t^*$), 11-quantile grid interpolation, and direction classifier. |
| `tables.py` | Direct TL imbalance cost evaluation, Newey–West ($h=24$) Diebold–Mariano tests, consistent system-direction cost breakdown, confusion matrix, Monte Carlo savings–accuracy curve (50%–100%), $\pm 10\% / \pm 20\%$ sensitivity analysis, and CSV exporter. |
| `figures.py` | 300 DPI publication-grade figure generator and ZIP export packager used by the dashboard. |
| `dashboard.py` | Interactive Streamlit decision-support UI with live source/lag switching and ZIP download. |
| `main.py` | FastAPI backend exposing `/`, `/api/v1/summary`, and `/api/v1/tables`. |
| `requirements.txt` | Pinned Python dependencies for bit-level reproducibility. |

---

## 3. Installation

Python **3.11** (or compatible 3.10–3.12) is recommended.

```bash
# 1. Clone the repository
git clone https://github.com/ug12-lab/ASIMOPT.git
cd ASIMOPT

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install exact pinned dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

Pinned core versions (`requirements.txt`):
- `pandas==2.2.3`, `numpy==2.1.3`, `lightgbm==4.5.0`, `scikit-learn==1.5.2`
- `streamlit==1.40.2`, `plotly==5.24.1`, `matplotlib==3.9.2`
- `fastapi==0.115.5`, `uvicorn==0.32.1`, `requests==2.32.3`, `python-dotenv==1.0.1`

---

## 4. Reproducing All Report Tables & Figures

### A. Reproduce All Numerical Tables (CSV)

Run `tables.py` directly from the repository root:

```bash
python tables.py
```

This deterministically trains all models (`random_state=42`, `n_jobs=1`) for **Wind (48h primary)**, **Wind (24h supplementary)**, and **Solar (48h supplementary)**, prints console summaries, and exports all 10 CSV tables into `cikti_rapor/`:

| Exported CSV File (`cikti_rapor/`) | Corresponding Report Table |
| :--- | :--- |
| `tablo1_ruzgar_48s_ana.csv` | Table 5 — Primary Wind (`≥48h`) 7-Model Performance & Imbalance Cost |
| `tablo2_ruzgar_48s_dm_testi.csv` | Table 9 — Diebold–Mariano Test vs. Fixed $\tau = 0.50$ (`h = 24`) |
| `tablo3_ruzgar_48s_sistem_yonu.csv` | Table 6 — Hourly Mean Cost by System Direction ($\tau^* > 0.50$ vs. $\tau^* \le 0.50$) |
| `tablo4_ruzgar_48s_karisiklik_matrisi.csv` | Table 7 — System-Direction Classification Confusion Matrix |
| `tablo5_tasarruf_dogruluk_egrisi.csv` | Table 8 — Monte Carlo Savings–Accuracy Curve (50%–100%, 10 repeats) |
| `tablo6_duyarlilik_analizi.csv` | Table 10 — Parameter Sensitivity Analysis ($\pm 10\%, \pm 20\%$) |
| `ek_tablo_ruzgar_24s.csv` & `_dm.csv` | Table 11 — Supplementary Wind (`≥24h`) Benchmark & DM Test |
| `ek_tablo_gunes_48s.csv` & `_dm.csv` | Table 12 — Separate Licensed Solar (`≥48h`) Benchmark & DM Test |

### B. Launch the Interactive Dashboard (and 300 DPI ZIP Export)

```bash
streamlit run dashboard.py
```

Open `http://localhost:8501` in a browser. Use the sidebar to select the generation source (*Wind*, *Solar*, *Total*, *Hydro*, *Natural Gas*, etc.) and lag regime (`≥48h` vs. `≥24h`), and use the export tab to download the full 300 DPI PNG + CSV bundle.

### C. Launch the FastAPI REST Service

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Available endpoints:
- `GET /` — Health check and endpoint directory.
- `GET /api/v1/summary` — Dataset window (`35,064` hours), average PTF, SMF, and $\tau^*$.
- `GET /api/v1/tables?hedef=ruzgar&min_gecikme=48` — JSON payload of all six analytical tables for any supported generation source and lag (`48` or `24`).

---

## 5. Project Team

| Student Name | Department | Student ID |
| :--- | :--- | :--- |
| Ulaş Gündüz | Electrical and Electronics Engineering | 220103011076 |
| Mehmet Yiğit | Electrical and Electronics Engineering | 220103011073 |
| Ünal Çevik | Electrical and Electronics Engineering | 260115011017 |
| Anas Mohamed | Electrical and Electronics Engineering | 230103011180 |
| Şevval Esmer | Industrial Engineering | 220114012026 |
| Azize Hamurcu | Industrial Engineering | 220107011038 |
| Nurgaye İbrahim | Industrial Engineering | 260114012002 |
| Ahmet Altuntuğ | Industrial Engineering | 220107011022 |
