# Physics-Anchored Machine Learning for Critical Heat Flux (CHF) Prediction

> **Interactive Blog & Visual Walkthrough:** **[https://btp-beryl.vercel.app/](https://btp-beryl.vercel.app/)**  
> *School of Energy Science and Engineering · Indian Institute of Technology Kharagpur*

![Physics-Anchored CHF Graphical Abstract](CHF_graphical_abstract_v5.gif)

---

## Problem Statement (PS)

**Critical Heat Flux (CHF)** is the thermal limit at which nucleate boiling breaks down and an insulating vapor film blankets a heated wall, causing a rapid temperature spike. Accurate CHF prediction directly governs safety margins in nuclear fuel cooling (PWR/BWR), high-power electronics cold plates, battery thermal management, and industrial steam generators.

Recent machine-learning (ML) CHF studies routinely report `R² = 0.98–0.999`, but mostly on **random splits of a single database**. That hides a critical failure mode: when asked to predict higher pressures, a new laboratory facility, or an unseen working fluid, pure ML collapses.

**Core Research Question:** *Can we predict CHF reliably outside the training data—across higher pressures, unseen laboratories, and unseen fluids—while reporting honest uncertainty intervals?*

---

## Project Deliverables

| Deliverable | File / Link | Description |
| :--- | :--- | :--- |
| **Interactive Technical Blog** | [btp-beryl.vercel.app](https://btp-beryl.vercel.app/) | Full story, animated SVG diagrams, interactive parity-plot slider, trust-leash & coverage explorers, and Giscus discussion (`blog/`). |
| **Research Paper** | [`CHF_research_paper.docx`](CHF_research_paper.docx) | Manuscript detailing the 28,582-record corpus, dimensionless physics-anchored pipeline, LODO evaluation, ablation, and conformal intervals. |
| **BTP Report** | [`CHF_BTP_Report.docx`](CHF_BTP_Report.docx) | Full thesis/project report covering literature review, data engineering, methodology, results, limitations, and future work. |
| **Main Presentation** | [`CHF_BTP_Presentation.pptx`](CHF_BTP_Presentation.pptx) | Slide deck summarizing the problem, methodology, key results, and takeaways. |
| **Speaker Guide** | [`presentation_speaker_guide.docx`](presentation_speaker_guide.docx) | Presenter notes and talking points aligned with `CHF_BTP_Presentation.pptx`. |
| **Graphical / Video Abstract** | [`CHF_graphical_abstract_v5.gif`](CHF_graphical_abstract_v5.gif) | 1920×1080 animated graphical abstract (individual slide GIFs & PPTX in [`submissions/01_video_abstract/`](submissions/01_video_abstract/)). |
| **Podcast & Slides** | [`BTP_Podcast_CHF.mov`](BTP_Podcast_CHF.mov) · [`CHF_BTP_Podcast_Slides.pptx`](CHF_BTP_Podcast_Slides.pptx) | Short audio-visual explainer recorded for the project, accompanied by [`podcast_script.md`](podcast_script.md). |
| **Paper Outline / PS** | [`outline/paper outline.docx`](outline/paper%20outline.docx) | Initial problem framing and publication outline. |

---

## Key Results at a Glance

### 1. The `R² = 0.999` Trap (2006 Groeneveld LUT)
On **11,088 usable rows** of the 2006 CHF Look-Up Table (`CHF > 0`, `x < 1.0`), models trained on `P ≤ 16 MPa` were tested on **2,310 unseen high-pressure rows (`17–21 MPa`, Split C)**:

| Approach | Split A `R²` (Random) | Split C `R²` (`17–21 MPa`) | Split C MAPE | Within `±20%` (Split C) |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest | `0.999` | `0.414` | `43.4%` | `39%` |
| ExtraTrees | `0.999` | `0.434` | `41.9%` | `41%` |
| XGBoost | `0.999` | `0.434` | `42.1%` | `41%` |
| MLP (Neural Network) | `0.981` | `0.670` | `39.6%` | `42%` |
| Degree-2 Ridge (log) | `0.847` | `0.755` | `35.8%` | `30%` |
| Plain Grid Interpolation | `—` | **`0.842`** | `20.8%` | `62%` |
| Grid Interp. + Neural Correction | `—` | **`0.847`** | `20.4%` | `—` |

> Decision trees freeze at the `16 MPa` boundary and predict flat shelves. When tuning a PINN on top of grid interpolation, the optimizer set soft physics-penalty weights to **`0`**: **anchoring beats penalizing**.

### 2. Unseen Datasets: Leave-One-Dataset-Out (8 Datasets, 28,582 Records)
Compiled across **3 fluids** (water, R-123, R-134a) and **5 geometries** (vertical tubes, horizontal tubes, annuli, plates, helical coils):
- **6 Core datasets (26,450 rows):** NRC (`24,443`), KAERI uniform (`651`), KAERI non-uniform (`888`), Helical coil R-123 (`257`), Helical coil water (`156`), Straight tube R-123 (`55`).
- **2 Reported separately (2,132 rows):** Zhao (`1,864`, mixed geometries) and Pioro R-134a (`268`, digitized plots, assumed `L = 1 m`).

| Model (5-seed LODO mean) | Median `R²` (Core 6) | Worst Core `R²` | Median Within `±20%` |
| :--- | :---: | :---: | :---: |
| ML alone (no physics baseline) | `-1.092` | `-743.275` | `25%` |
| Katto–Ohno (1984) alone | `0.628` | `-0.161` | `65%` |
| **Physics-Anchored + Trust Leash (Final)** | **`0.764`** | **`0.449`** | **`75%`** |

- **Pooled over all 26,450 core records** (each predicted while its own dataset was withheld): **`R² = 0.942`**, **`RMSE = 389 kW/m²`**, **`MAPE = 17.7%`**, **`77%` within `±20%`**, and **`90%` within `±30%`**.
- **Significant gain over Katto–Ohno:** improves on all 6 core datasets (paired Wilcoxon `p = 0.031`).
- **Unseen fluid (all 312 R-123 rows withheld):** anchored model achieves **`R² = 0.46`** vs. **`0.15`** for Katto–Ohno and **`-1,246`** for ML alone.
- **Honest 90% prediction intervals:** naive in-sample calibration covers only **`59%`** of points on unseen labs. Switching to **pairwise cross-dataset conformal calibration** raises median core coverage to **`92%`** (**`98%`** with low-trust widening).

---

## 5-Layer Physics-Anchored Architecture

1. **Layer 0 — Dimensionless Inputs (No Fluid Names):** Computes CoolProp saturation properties and 5 Katto–Ohno dimensionless groups ($\sigma\rho_l/(G^2 L)$, $\rho_g/\rho_l$, $L/D$, $\Delta h_{\text{in}}/h_{fg}$, $P/P_c$).
2. **Layer 1 — Physical Baseline (`B`):** Automatically selects the best training-valid correlation with zero fitted constants (**Katto–Ohno, 1984** in multi-fluid fits).
3. **Layer 2 — Residual Correction:** Trains **ExtraTrees** (300 trees) on the log-ratio deviation $f(\pi) \approx \ln(q''_{\text{CHF}} / B)$ using inlet conditions only (all target-leaking columns stripped).
4. **Layer 3 — Trust Score & Safety Leash:** Combines Mahalanobis distance, correlation spread, and an unseen-fluid flag into $t \in [0, 1]$, clipping the learned correction between **`×1.5`** ($t=0$) and **`×10`** ($t=1$).
5. **Layer 4 — Cross-Dataset Prediction Intervals:** Wraps predictions in pairwise source-excluded conformal intervals that widen automatically when trust is low.

---

## Repository Structure

```text
├── blog/                           # Astro 5 + React + MDX interactive blog (deployed on Vercel)
├── data/                           # Canonical 2006 LUT (chf_long_clean.csv) & experimental data
├── notebooks/                      # Modeling, physics, PINN, and EDA notebooks
├── scripts/
│   ├── prepare_data.py             # LUT cleaning and CSV generation
│   ├── chf_physics.py              # Biasi, Zuber, and hybrid physics utilities
│   ├── verify_results.py           # Leakage-aware multi-seed verification
│   ├── plan2_pipeline.py           # Mentor/PDF external dataset audit
│   ├── prof_tasks/                 # Core 5-layer physics-anchored pipeline & ablations
│   └── modal_*.py                  # GPU-accelerated PINN & grid-search runners
├── results/                        # Saved CSV/JSON evaluation summaries and figures
├── docs/                           # Audits, confounding findings, manuscript drafts, references
├── submissions/
│   ├── 01_video_abstract/          # GIF generator scripts, individual GIFs, and slide deck
│   └── templates/                  # Institute report & presentation templates
├── outline/                        # Initial paper outline & problem framing
├── cad_models/                     # Supporting CAD generation scripts and STEP/STL exports
└── requirements.txt                # Python dependencies
```

---

## Quick Start

### Python Pipeline
```bash
pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/verify_results.py
python scripts/plan2_pipeline.py
```

### Interactive Blog (Local Preview)
```bash
cd blog
npm install
npm run dev
```

To regenerate the graphical abstract GIF (no student names/roll numbers):
```bash
python submissions/01_video_abstract/scripts/dashboard_abstract.py . blog/public/charts/graphical_abstract.gif
```

---

## Team & Supervision

- **Department:** School of Energy Science and Engineering, **IIT Kharagpur**
- **Professor:** Prof. Chirodeep Bakli
- **Supervisor:** Prof. Bikash Pattanayak
- **Team Members:** Mauryavardhan Singh, Mayank Nagar, Ayushman Paul, Hardik Mahawar

---

## References

- Groeneveld, D. C. et al. (2007). *The 2006 CHF look-up table.* Nuclear Engineering and Design, 237(15–17), 1909–1922.
- Katto, Y. & Ohno, H. (1984). *An improved version of the generalized correlation of critical heat flux for the forced convective boiling in uniformly heated vertical tubes.* International Journal of Heat and Mass Transfer, 27(9), 1641–1648.
- Supporting literature PDFs, audits, and manuscript drafts are indexed under [`docs/`](docs/).
