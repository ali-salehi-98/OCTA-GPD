"""
OCTA GPD  —  Pipeline figure for Scenario 1 and Scenario 2  (B image)
=====================================================================

Row 0 : Scenario 1  - fixed geometry   (circles 1.5/2.5 mm, expansion 30 um)
Row 1 : Scenario 2  - Bennett-Littmann (circles and expansion both scaled by f)

Columns (pipeline steps):
    1. Binary vessel image
    2. FAZ removed + FAZ centroid
    3. Circles + regions (foveal / parafoveal / total)
    4. Vessel expansion
    5. Gap map (non-covered pixels inside each region)
    6. GPD values

GPD definition used here:
    GPD (%) = 100 * (gap pixels in region) / (all pixels of the region)
    gap pixel = region pixel not covered by the expanded vessels
    foveal      = inside the 1.5 mm circle, outside FAZ
    parafoveal  = between the 1.5 mm and 2.5 mm circles
    total       = inside the 2.5 mm circle, outside FAZ

Place in  octa-gpd/src   ->  output in  octa-gpd/outputs/
"""

import warnings
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# USER SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR   = SCRIPT_DIR.parent
GPD_DIR    = BASE_DIR / "data"
OUT_DIR    = BASE_DIR / "outputs"

GROUP         = "GPD Control"   # one of: GPD Control / Mild / Moderate / NoDR / Severe
LAYER         = "1"             # "1" = superficial (SCP),  "2" = deep (DCP)
MANUAL_FOLDER = None            # e.g. "1023 - OD - 23.45"; None = first patient with the layer

DPI = 300

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

IMAGE_PX   = 320
IMAGE_MM   = 3.0
PX_PER_MM  = IMAGE_PX / IMAGE_MM
EXPAND_UM  = 30
D1_MM      = 1.5
D2_MM      = 2.5
DEVICE_MAG = 3.38

# BGR colours
CYAN   = (210, 210, 0)
GREEN  = (90, 200, 60)
ORANGE = (0, 150, 255)
YELLOW = (0, 230, 255)
RED    = (0, 40, 220)
LBLUE  = (230, 170, 60)
WHITE  = (255, 255, 255)

# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def parse_folder(name: str):
    parts = [p.strip() for p in (name.split(" - ") if " - " in name else name.split("-"))]
    if len(parts) < 3:
        return None
    pid, eye = parts[0], parts[1].upper()
    try:
        axial = float(parts[2].split()[0])
    except (ValueError, IndexError):
        return None
    if eye not in ("OD", "OS"):
        return None
    return pid, eye, axial


def bennett_scale(axial_mm: float, mag: float = DEVICE_MAG) -> float:
    p = 0.01306 * (axial_mm - 1.82)
    if p <= 0:
        warnings.warn(f"Axial length {axial_mm:.2f} mm -> p<=0; using p=1.")
        p = 1.0
    return p * mag


def load_binary(path: Path) -> np.ndarray:
    return (np.array(Image.open(path).convert("L")) > 127).astype(np.uint8)


def faz_centroid(faz):
    ys, xs = np.where(faz > 0)
    if len(xs) == 0:
        return IMAGE_PX // 2, IMAGE_PX // 2
    return int(np.mean(xs)), int(np.mean(ys))


def disk(shape, cx, cy, r):
    h, w = shape
    Y, X = np.ogrid[:h, :w]
    return ((X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2)


def dilate(mask, r_px):
    r = max(1, int(round(r_px)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), se, iterations=1)


def tint(canvas, mask, bgr, alpha=0.45):
    c = np.array(bgr, np.float32)
    canvas[mask] = (canvas[mask] * (1 - alpha) + c * alpha).astype(np.uint8)


def gray_bgr(binary, level=255):
    return cv2.cvtColor((binary * level).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def faz_contour(canvas, faz, color=CYAN):
    conts, _ = cv2.findContours((faz * 255).astype(np.uint8),
                                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, conts, -1, color, 1)


def circles(canvas, cx, cy, r1, r2, color=WHITE):
    cv2.circle(canvas, (cx, cy), int(round(r1)), color, 1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), int(round(r2)), color, 1, cv2.LINE_AA)

# ─────────────────────────────────────────────────────────────────────────────
# CORE COMPUTATION (one scenario)
# ─────────────────────────────────────────────────────────────────────────────

def run_scenario(vessel, faz, r1_px, r2_px, exp_px):
    shape = vessel.shape
    cx, cy = faz_centroid(faz)
    faz_b = faz > 0

    vessel_clean = vessel.copy()
    vessel_clean[faz_b] = 0

    d1 = disk(shape, cx, cy, r1_px)
    d2 = disk(shape, cx, cy, r2_px)

    reg_fov   = d1 & ~faz_b
    reg_para  = d2 & ~d1 & ~faz_b
    reg_total = d2 & ~faz_b

    v_clip  = (vessel_clean.astype(bool) & d2).astype(np.uint8)
    dilated = dilate(v_clip, exp_px).astype(bool)

    gap = ~dilated

    def gpd(reg):
        n = int(reg.sum())
        g = int((gap & reg).sum())
        return (100.0 * g / n) if n else float("nan")

    return dict(
        cx=cx, cy=cy, faz=faz_b, vessel_clean=vessel_clean, v_clip=v_clip.astype(bool),
        dilated=dilated, gap=gap, d1=d1, d2=d2,
        reg_fov=reg_fov, reg_para=reg_para, reg_total=reg_total,
        r1=r1_px, r2=r2_px, exp=exp_px,
        gpd=dict(foveal=gpd(reg_fov), parafoveal=gpd(reg_para), total=gpd(reg_total)),
    )

# ─────────────────────────────────────────────────────────────────────────────
# PANELS
# ─────────────────────────────────────────────────────────────────────────────

def panel_binary(vessel):
    return gray_bgr(vessel)


def panel_faz_removed(r):
    c = gray_bgr(r["vessel_clean"])
    tint(c, r["faz"], CYAN, 0.35)
    faz_contour(c, r["faz"].astype(np.uint8))
    cv2.circle(c, (r["cx"], r["cy"]), 3, RED, -1)
    return c


def panel_regions(r):
    c = gray_bgr(r["vessel_clean"], 150)
    tint(c, r["reg_fov"], GREEN, 0.40)
    tint(c, r["reg_para"], ORANGE, 0.40)
    tint(c, r["faz"], CYAN, 0.35)
    faz_contour(c, r["faz"].astype(np.uint8))
    circles(c, r["cx"], r["cy"], r["r1"], r["r2"])
    cv2.circle(c, (r["cx"], r["cy"]), 3, RED, -1)
    return c


def panel_expansion(r):
    c = np.zeros((IMAGE_PX, IMAGE_PX, 3), np.uint8)
    added = r["dilated"] & ~r["v_clip"]
    c[added] = LBLUE
    c[r["v_clip"]] = WHITE
    outside = ~r["d2"]
    c[outside] = (c[outside] * 0.25).astype(np.uint8)
    faz_contour(c, r["faz"].astype(np.uint8))
    circles(c, r["cx"], r["cy"], r["r1"], r["r2"], (160, 160, 160))
    return c


def panel_gap(r):
    c = np.zeros((IMAGE_PX, IMAGE_PX, 3), np.uint8)
    c[r["reg_total"]] = (45, 45, 45)
    c[r["reg_total"] & r["dilated"]] = (95, 95, 95)
    c[r["reg_fov"] & r["gap"]] = YELLOW
    c[r["reg_para"] & r["gap"]] = RED
    faz_contour(c, r["faz"].astype(np.uint8))
    circles(c, r["cx"], r["cy"], r["r1"], r["r2"], (200, 200, 200))
    return c


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

# ─────────────────────────────────────────────────────────────────────────────
# PATIENT SELECTION
# ─────────────────────────────────────────────────────────────────────────────

def pick_patient():
    g_path = GPD_DIR / GROUP
    if not g_path.exists():
        raise FileNotFoundError(f"Group folder not found: {g_path}")
    for folder in sorted(p for p in g_path.iterdir() if p.is_dir()):
        if MANUAL_FOLDER and folder.name != MANUAL_FOLDER:
            continue
        parsed = parse_folder(folder.name)
        if parsed is None:
            continue
        v = folder / f"B_{LAYER}.tif"
        f = folder / f"FAZ_mask{LAYER}.tif"
        if v.exists() and f.exists():
            return folder, parsed, load_binary(v), load_binary(f)
    raise RuntimeError("No suitable patient found (check GROUP / LAYER / MANUAL_FOLDER).")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE
# ─────────────────────────────────────────────────────────────────────────────

def main():
    folder, (pid, eye, axial), vessel, faz = pick_patient()
    f = bennett_scale(axial)
    layer_name = "SCP" if LAYER == "1" else "DCP"
    print(f"Patient: {folder.name}  |  layer {layer_name}  |  Bennett f = {f:.3f}")

    # Scenario 1: fixed
    s1 = run_scenario(vessel, faz,
                      (D1_MM / 2) * PX_PER_MM,
                      (D2_MM / 2) * PX_PER_MM,
                      (EXPAND_UM / 1000) * PX_PER_MM)
    # Scenario 2: Bennett-Littmann (diameters and expansion scaled)
    s2 = run_scenario(vessel, faz,
                      (D1_MM / 2) * f * PX_PER_MM,
                      (D2_MM / 2) * f * PX_PER_MM,
                      (EXPAND_UM / 1000) * f * PX_PER_MM)

    rows = [
        ("Scenario 1\nFixed 30 µm", s1, 1.0),
        ("Scenario 2\nBennett-Littmann", s2, f),
    ]
    titles = ["1. Binary vessel", "2. FAZ removed\n+ centroid", "3. Circles\n+ regions",
              "4. Vessel\nexpansion", "5. Gap map", "6. GPD"]

    fig, axes = plt.subplots(2, 6, figsize=(21, 8.4), dpi=130)
    fig.patch.set_facecolor("#0d0d0d")
    fig.subplots_adjust(left=0.07, right=0.995, top=0.84, bottom=0.07,
                        wspace=0.12, hspace=0.22)

    for ri, (rlabel, r, scale) in enumerate(rows):
        panels = [panel_binary(vessel), panel_faz_removed(r), panel_regions(r),
                  panel_expansion(r), panel_gap(r), None]
        for ci, ax in enumerate(axes[ri]):
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor("#444"); s.set_linewidth(1.0)
            if panels[ci] is not None:
                ax.imshow(rgb(panels[ci]), interpolation="nearest")
            else:
                ax.set_facecolor("#161616")
                g = r["gpd"]
                lines = [("Foveal", g["foveal"], "#ffe600"),
                         ("Parafoveal", g["parafoveal"], "#dc2800"),
                         ("Total", g["total"], "#ffffff")]
                ax.text(0.5, 0.88, f"GPD (%)", ha="center", va="center",
                        color="#bbbbbb", fontsize=11, fontfamily="monospace",
                        transform=ax.transAxes)
                for k, (name, val, col) in enumerate(lines):
                    y = 0.68 - k * 0.22
                    ax.text(0.5, y + 0.06, name, ha="center", va="center", color=col,
                            fontsize=11, fontfamily="monospace", transform=ax.transAxes)
                    ax.text(0.5, y - 0.04, f"{val:.2f}", ha="center", va="center",
                            color="white", fontsize=17, fontweight="bold",
                            fontfamily="monospace", transform=ax.transAxes)
            if ri == 0:
                ax.set_title(titles[ci], color="white", fontsize=11,
                             fontweight="bold", pad=6, fontfamily="monospace")

        axes[ri, 0].set_ylabel(rlabel, color="white", fontsize=11, fontweight="bold",
                               fontfamily="monospace", labelpad=8)

        # parameter captions
        axes[ri, 2].set_xlabel(
            f"Ø1 = {2 * r['r1'] / PX_PER_MM:.2f} mm ({r['r1']:.0f} px)\n"
            f"Ø2 = {2 * r['r2'] / PX_PER_MM:.2f} mm ({r['r2']:.0f} px)",
            color="#bbbbbb", fontsize=8.5, fontfamily="monospace")
        axes[ri, 3].set_xlabel(
            f"expansion = {r['exp'] / PX_PER_MM * 1000:.1f} µm ({r['exp']:.1f} px)",
            color="#bbbbbb", fontsize=8.5, fontfamily="monospace")

        # arrows between steps
        for ci in range(5):
            p0 = axes[ri, ci].get_position()
            p1 = axes[ri, ci + 1].get_position()
            y = (p0.y0 + p0.y1) / 2
            fig.add_artist(FancyArrowPatch(
                (p0.x1 + 0.003, y), (p1.x0 - 0.003, y),
                transform=fig.transFigure, arrowstyle="-|>", mutation_scale=14,
                color="#888", linewidth=1.4))

    fig.suptitle(
        f"Patient {pid}  |  {eye}  |  Axial length {axial:.2f} mm  |  "
        f"Layer: {layer_name}  |  Bennett f = {f:.3f}  |  Device mag {DEVICE_MAG}",
        color="white", fontsize=12, fontweight="bold", y=0.975, fontfamily="monospace")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"Pipeline_S1S2_{pid}_{eye}_{layer_name}.{ext}"
        fig.savefig(str(out), dpi=DPI, facecolor=fig.get_facecolor())
        print(f"Saved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()