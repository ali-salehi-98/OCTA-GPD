# OCTA-GPD: Axial-Length-Corrected Gap Per Density Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-0ea5e9.svg)](https://ali-salehi-98.github.io/OCTA-GPD/)
[![Status](https://img.shields.io/badge/Manuscript-In%20Preparation-amber.svg)](#citation)

Quantitative analysis and visualization toolkit for computing **Gap Per Density (GPD)** in **Optical Coherence Tomography Angiography (OCTA)** images using an **exact Euclidean Distance Transform** and **Modified Bennett–Littmann axial length magnification correction**.

> **Data Privacy Notice:** This repository contains **analysis and visualization code only**. Clinical OCTA images and patient data are excluded and are not publicly distributed.

---

## Overview

**Gap Per Density (GPD)** measures retinal non-perfusion as the fraction of pixels in a target anatomical region whose distance from the nearest retinal vessel exceeds a physical threshold $T$ (excluding the Foveal Avascular Zone, FAZ):

$$\text{GPD} = \frac{\sum \big[(\text{dist\_map} > T_{\text{px}}) \cap \text{region}\big]}{\sum \text{region}}$$

### Key Methodological Features

1. **Exact Euclidean Distance Transform (Sub-Pixel Precision)**
   Instead of morphological dilation with integer-rounded structuring elements, `gpd_analysis.py` computes a continuous floating-point Euclidean distance map (`cv2.distanceTransform` with `DIST_L2` and `DIST_MASK_PRECISE`). This preserves subtle sub-pixel threshold shifts caused by axial length correction.

2. **Modified Bennett–Littmann Magnification Correction**
   Retinal magnification depends on each eye's axial length ($\text{AL}$, in mm). The scaling factor $f$ is computed as:
   $$p = 0.01306 \times (\text{AL} - 1.82), \qquad f = p \times q \quad (q = 3.38)$$
   Both the anatomical region diameters ($1.5\text{ mm}$ and $2.5\text{ mm}$) and the distance thresholds ($20\text{ }\mu\text{m}$, $30\text{ }\mu\text{m}$, $40\text{ }\mu\text{m}$) are scaled by $f$, enabling direct comparison between **Uncorrected** and **Corrected** GPD ($\Delta = \text{GPD}_{\text{corr}} - \text{GPD}_{\text{uncorr}}$).

3. **Multi-Layer & Multi-Region Quantification**
   - **Layers:** Superficial Capillary Plexus (`SCP`, layer 1) and Deep Capillary Plexus (`DCP`, layer 2)
   - **Regions:** `foveal` ($\le 1.5\text{ mm}$ excluding FAZ), `parafoveal` ($1.5\text{–}2.5\text{ mm}$ annulus), and `total` ($\le 2.5\text{ mm}$ excluding FAZ)
   - **Image Specification:** $320 \times 320\text{ px}$ ($3.0 \times 3.0\text{ mm}$, nominal $106.67\text{ px/mm}$)

---

## Repository Structure

```text
octa-gpd/
├── docs/
│   └── index.html              # Academic Project Page (GitHub Pages)
├── src/
│   ├── gpd_analysis.py         # Core Distance-Transform GPD computation & CSV export
│   ├── visualize_pipeline.py   # Step-by-step Scenario 1 vs. Scenario 2 pipeline figure
│   └── visualize_panel.py      # 3×6 circular multi-group comparison panel generator
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Installation

```bash
git clone git@github.com:ali-salehi-98/OCTA-GPD.git
cd OCTA-GPD
pip install -r requirements.txt
```

---

## Usage

### 1. Expected Local Data Layout (Not Tracked in Git)

Place your de-identified binary OCTA masks inside `data/` (ignored by `.gitignore`):

```text
data/
├── GPD Control/
│   └── <ID> - <OD|OS> - <AL_mm>/
│       ├── B_1.tif          # Binary SCP vessel mask
│       ├── B_2.tif          # Binary DCP vessel mask
│       ├── FAZ_mask1.tif    # Binary SCP FAZ mask
│       └── FAZ_mask2.tif    # Binary DCP FAZ mask
├── GPD NoDR/
├── GPD Mild/
├── GPD Moderate/
└── GPD Severe/
```

### 2. Run GPD Analysis

```bash
python src/gpd_analysis.py
```

Outputs per-group CSV files to `outputs/` with columns:
`ID, OD-OS, AL, Layer, Region, GPD_corr_20um, GPD_uncorr_20um, Delta_20um, GPD_corr_30um, GPD_uncorr_30um, Delta_30um, GPD_corr_40um, GPD_uncorr_40um, Delta_40um`

### 3. Generate Publication Figures

```bash
# Step-by-step pipeline comparison (Uncorrected vs. Bennett-Littmann Corrected)
python src/visualize_pipeline.py

# 3×6 circular comparison panel across Control / NoDR / NPDR (SCP & DCP)
# Note: update PATIENTS in src/visualize_panel.py with your local de-identified IDs
python src/visualize_panel.py
```

---

## Citation

> *Manuscript in preparation.* If you find this codebase useful in your research, please check back for the published paper reference or cite this repository:

```bibtex
@misc{salehi2026octagpd,
  author       = {Salehi, Ali},
  title        = {OCTA-GPD: Axial-Length-Corrected Gap Per Density Analysis via Euclidean Distance Transform},
  year         = {2026},
  howpublished = {\url{https://github.com/ali-salehi-98/OCTA-GPD}},
  note         = {Manuscript in preparation}
}
```
