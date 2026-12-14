"""
OCTA GPD Analysis Script  — v2  (Distance-Transform Method)
============================================================
ساختار CSV خروجی — برای هر بیمار 6 سطر (2 لایه × 3 ناحیه):

  ID | OD-OS | AL | Layer | Region   | GPD_corr_20um | GPD_uncorr_20um | Delta_20um | ...30um... | ...40um...

تعریف GPD (Gap Per Density):
  GPD = پیکسل‌هایی که فاصله‌شان از نزدیک‌ترین رگ > threshold / کل پیکسل‌های ناحیه

  روش: Distance Transform (نه Morphological Dilation)
  ────────────────────────────────────────────────────
  برای هر پیکسل پس‌زمینه، فاصله دقیق اقلیدسی تا نزدیک‌ترین رگ
  محاسبه می‌شود (مقدار اعشاری، نه گرد‌شده).
  سپس:
      gap_mask = dist_map > threshold_px   (threshold اعشاری، بدون گرد کردن)
      GPD      = sum(gap_mask & region) / sum(region)

  GPD Uncorrected = threshold اسمی (بدون تصحیح طول محور)
  GPD Corrected   = threshold تصحیح‌شده با فرمول Modified Bennett-Littmann
  Delta           = Corrected − Uncorrected
"""

import time
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import cv2

# ── Paths ───────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent   # octa-gpd/src
BASE_DIR   = SCRIPT_DIR.parent                 # octa-gpd
GPD_DIR    = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUPS = ["GPD Control", "GPD Mild", "GPD Moderate", "GPD NoDR", "GPD Severe"]

# ── Physical constants ──────────────────────────────────────────────────────────
IMAGE_PX   = 320
IMAGE_MM   = 3.0
PX_PER_MM  = IMAGE_PX / IMAGE_MM   # 106.667 px/mm

INNER_D_MM = 1.5    # قطر دایره داخلی — foveal
OUTER_D_MM = 2.5    # قطر دایره خارجی — parafoveal/total
DEVICE_MAG = 3.38   # بزرگ‌نمایی دستگاه

THRESHOLDS_UM = [20, 30, 40]   # آستانه‌های فاصله رگ (میکرون)

REGIONS      = ["foveal", "parafoveal", "total"]
REGION_LABEL = {"foveal": "foval", "parafoveal": "prefoval", "total": "tottal"}
LAYER_LABEL  = {1: "scp", 2: "dcp"}


# ── Bennett-Littmann ─────────────────────────────────────────────────────────────

def bennett_scale(al_mm: float) -> float:
    """
    Modified Bennett-Littmann:
        p = 0.01306 × (AL − 1.82)
        f = p × q          (q = device_mag = 3.38)

    مقدار بازگشتی f:
      • چشم کوتاه (AL < 23.8 mm): f < 1  → threshold تصحیح‌شده کوچک‌تر
      • چشم بلند  (AL > 23.8 mm): f > 1  → threshold تصحیح‌شده بزرگ‌تر
    """
    p = 0.01306 * (al_mm - 1.82)
    if p <= 0:
        warnings.warn(f"AL={al_mm:.2f} mm → p≤0; using nominal scale (f=1).")
        return 1.0
    return p * DEVICE_MAG


# ── Image utilities ──────────────────────────────────────────────────────────────

def load_binary(path: Path):
    """بارگذاری TIF به‌صورت باینری {0,1} — تصاویر از قبل باینری هستند."""
    if not path.exists():
        return None
    img = np.array(Image.open(path).convert("L"))
    return (img > 127).astype(np.uint8)


def faz_centroid(faz: np.ndarray):
    ys, xs = np.where(faz > 0)
    if len(xs) == 0:
        h, w = faz.shape
        return w // 2, h // 2
    return int(np.mean(xs)), int(np.mean(ys))


def circle_mask(shape, cx, cy, r_px: float) -> np.ndarray:
    h, w = shape
    Y, X = np.ogrid[:h, :w]
    return ((X - cx)**2 + (Y - cy)**2 <= r_px**2).astype(np.uint8)


def distance_map(vessel: np.ndarray) -> np.ndarray:
    """
    برای هر پیکسل پس‌زمینه (vessel=0)، فاصله اقلیدسی دقیق
    تا نزدیک‌ترین پیکسل رگ (vessel=1) را محاسبه می‌کند.

    خروجی: آرایه float32 هم‌اندازه با vessel.
    پیکسل‌های رگ → مقدار 0.
    پیکسل‌های پس‌زمینه → مقدار فاصله به پیکسل (اعشاری).
    """
    # cv2.distanceTransform روی پیکسل‌های ≠0 کار می‌کند
    # پس ماسک معکوس می‌دهیم: پس‌زمینه=255، رگ=0
    bg = ((vessel == 0) * 255).astype(np.uint8)
    return cv2.distanceTransform(bg, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def compute_gpd_dt(dist: np.ndarray, threshold_px: float,
                   region: np.ndarray) -> float:
    """
    GPD با روش Distance Transform:
        gap_mask = (dist > threshold_px) & (region > 0)
        GPD      = sum(gap_mask) / sum(region)

    threshold_px یک عدد float است — هیچ گردکردنی انجام نمی‌شود.
    """
    total = int(region.sum())
    if total == 0:
        return float("nan")
    gap = int(((dist > threshold_px) & (region > 0)).sum())
    return gap / total


# ── Parse folder name ─────────────────────────────────────────────────────────────

def parse_folder(name: str):
    sep   = " - " if " - " in name else "-"
    parts = [p.strip() for p in name.split(sep)]
    if len(parts) < 3:
        return None
    pid = parts[0]
    eye = parts[1].upper()
    if eye not in ("OD", "OS"):
        return None
    try:
        al = float(parts[2].split()[0])
    except (ValueError, IndexError):
        return None
    return pid, eye, al


# ── Process one layer ─────────────────────────────────────────────────────────────

def process_layer(folder: Path, layer: int, al: float):
    """
    محاسبه GPD برای یک لایه با روش Distance Transform.

    مراحل:
      1. بارگذاری تصویر رگ (B_{layer}) و ماسک FAZ
      2. حذف ناحیه FAZ از تصویر رگ
      3. محاسبه distance map یک‌بار (مشترک برای همه threshold‌ها)
      4. تعریف نواحی (foveal / parafoveal / total) در دو حالت:
           Uncorrected: بر اساس مقیاس اسمی
           Corrected  : بر اساس مقیاس Bennett-Littmann
      5. برای هر threshold و هر ناحیه: GPD = gap_pixels / total_pixels
    """
    vessel = load_binary(folder / f"B_{layer}.tif")
    faz    = load_binary(folder / f"FAZ_mask{layer}.tif")

    if vessel is None or faz is None:
        return None, None

    vessel = vessel.copy()
    vessel[faz > 0] = 0

    cx, cy  = faz_centroid(faz)
    shape   = faz.shape
    not_faz = (1 - faz).astype(np.uint8)

    # ── distance map (یک‌بار محاسبه، همه threshold‌ها از آن استفاده می‌کنند) ──
    dist = distance_map(vessel)

    # ── مقیاس‌های پیکسلی ─────────────────────────────────────────────────────
    # Uncorrected (اسمی)
    r_in_u  = (INNER_D_MM / 2.0) * PX_PER_MM
    r_out_u = (OUTER_D_MM / 2.0) * PX_PER_MM
    m_in_u  = circle_mask(shape, cx, cy, r_in_u)
    m_out_u = circle_mask(shape, cx, cy, r_out_u)

    # Corrected (Bennett-Littmann)
    sf      = bennett_scale(al)
    r_in_c  = (INNER_D_MM / 2.0) * sf * PX_PER_MM
    r_out_c = (OUTER_D_MM / 2.0) * sf * PX_PER_MM
    m_in_c  = circle_mask(shape, cx, cy, r_in_c)
    m_out_c = circle_mask(shape, cx, cy, r_out_c)

    # ── نواحی ─────────────────────────────────────────────────────────────────
    reg_u = {
        "foveal"    : (m_in_u.astype(bool)  & not_faz.astype(bool)).astype(np.uint8),
        "parafoveal": (m_out_u.astype(bool) & ~m_in_u.astype(bool)).astype(np.uint8),
        "total"     : (m_out_u.astype(bool) & not_faz.astype(bool)).astype(np.uint8),
    }
    reg_c = {
        "foveal"    : (m_in_c.astype(bool)  & not_faz.astype(bool)).astype(np.uint8),
        "parafoveal": (m_out_c.astype(bool) & ~m_in_c.astype(bool)).astype(np.uint8),
        "total"     : (m_out_c.astype(bool) & not_faz.astype(bool)).astype(np.uint8),
    }

    # ── محاسبه GPD ────────────────────────────────────────────────────────────
    uncorr = {}
    corr   = {}

    for t in THRESHOLDS_UM:
        thr_u = (t / 1000.0) * PX_PER_MM          # threshold اسمی (px, float)
        thr_c = (t / 1000.0) * sf * PX_PER_MM      # threshold تصحیح‌شده (px, float)

        uncorr[t] = {r: compute_gpd_dt(dist, thr_u, reg_u[r]) for r in REGIONS}
        corr[t]   = {r: compute_gpd_dt(dist, thr_c, reg_c[r]) for r in REGIONS}

    return uncorr, corr


# ── Process group ─────────────────────────────────────────────────────────────────

def progress(i, total, prefix="", width=40):
    pct  = i / total if total else 1.0
    done = int(width * pct)
    bar  = "=" * done + "-" * (width - done)
    print(f"\r{prefix} [{bar}] {i}/{total}", end="", flush=True)
    if i == total:
        print()


def fmt(v):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return ""
    return round(v, 6)   # 6 رقم اعشار برای دقت بیشتر در آمار


def process_group(group_name: str) -> list:
    group_dir = GPD_DIR / group_name
    if not group_dir.exists():
        print(f"  [WARN] Not found: {group_dir}")
        return []

    folders = sorted([f for f in group_dir.iterdir() if f.is_dir()])
    rows    = []

    for i, folder in enumerate(folders, 1):
        parsed = parse_folder(folder.name)
        progress(i, len(folders), prefix=f"  {group_name[:22]:22s}")
        if parsed is None:
            continue

        pid, eye, al = parsed

        for layer in [1, 2]:
            uncorr, corr = process_layer(folder, layer, al)
            if uncorr is None:
                continue

            for region in REGIONS:
                row = {
                    "ID"    : pid,
                    "OD-OS" : eye.lower(),
                    "AL"    : al,
                    "Layer" : LAYER_LABEL[layer],
                    "Region": REGION_LABEL[region],
                }
                for t in THRESHOLDS_UM:
                    uc    = fmt(uncorr[t][region])
                    co    = fmt(corr[t][region])
                    delta = ""
                    if uc != "" and co != "":
                        delta = round(float(co) - float(uc), 6)
                    row[f"GPD_corr_{t}um"]   = co
                    row[f"GPD_uncorr_{t}um"] = uc
                    row[f"Delta_{t}um"]      = delta
                rows.append(row)

    return rows


# ── Column order ──────────────────────────────────────────────────────────────────

COL_ORDER = ["ID", "OD-OS", "AL", "Layer", "Region"]
for _t in THRESHOLDS_UM:
    COL_ORDER += [f"GPD_corr_{_t}um", f"GPD_uncorr_{_t}um", f"Delta_{_t}um"]


# ── Save CSV ──────────────────────────────────────────────────────────────────────

def save_csv(rows, path: Path):
    if not rows:
        print(f"  [INFO] No data: {path.name}")
        return
    df = pd.DataFrame(rows)
    df = df[[c for c in COL_ORDER if c in df.columns]]
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"    -> {path.name}  ({len(df)} rows)")


# ── Main ──────────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    print("=" * 62)
    print("  OCTA GPD Analysis  —  v2 (Distance Transform)")
    print("=" * 62)

    for group_name in GROUPS:
        short = group_name.replace("GPD ", "").replace(" ", "_")
        print(f"\nGroup: {group_name}")
        rows = process_group(group_name)
        save_csv(rows, OUTPUT_DIR / f"{short}.csv")

    print(f"\n{'='*62}")
    print(f"  Done in {time.time()-t0:.1f}s   |   Output: {OUTPUT_DIR}")
    print("=" * 62)


if __name__ == "__main__":
    main()
