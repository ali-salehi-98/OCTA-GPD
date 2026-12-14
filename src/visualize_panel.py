"""
OCTA GPD  —  Figure panel (3 rows x 6 columns)
==============================================

Columns (in order):
    Control-SCP | Control-DCP | NoDR-SCP | NoDR-DCP | NPDR-SCP | NPDR-DCP

    SCP = superficial capillary plexus  (layer 1)
    DCP = deep capillary plexus         (layer 2)

Rows:
    Row 0 ("Original")  : raw OCTA images (before binarisation) from  raw_image/
    Row 1 ("Binary")    : binary vessel masks (B_1 / B_2 or SK_1 / SK_2 from GPD/)
    Row 2 ("Processed") : gap overlay computed on the binary vessel masks

The patient of every group is fixed by ID (see PATIENTS below).
No patient ID is printed on the figure.

CIRCULAR VERSION: the images are cropped to a disk (diameter CROP_DIAMETER_MM,
centred on the image centre); everything outside the disk takes the figure background.
Rows listed in CIRCULAR_ROWS are cropped, the others stay square.

Place this file in  octa-gpd/src   ->  output goes to  octa-gpd/outputs/
"""

import math
import warnings
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# USER SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR  = Path(__file__).resolve().parent
BASE_DIR    = SCRIPT_DIR.parent
GPD_DIR     = BASE_DIR / "data"
OUT_DIR     = BASE_DIR / "outputs"

# raw_image folder: looked up next to src (octa-gpd/raw_image) and inside src
RAW_DIRS    = [BASE_DIR / "raw_image", SCRIPT_DIR / "raw_image"]

# Which vessel image to use for the processed row:  "B"  or  "SK"
IMAGE_TYPE = "B"

# Folders that are searched for each group's patient.
GROUP_SOURCES = {
    "Control": ["GPD Control"],
    "NoDR":    ["GPD NoDR"],
    "NPDR":    ["GPD Mild", "GPD Moderate", "GPD Severe"],
}

# Patient of each group and the file names (without .tif) of its raw images
# Replace with your local de-identified patient IDs and raw image filenames.
PATIENTS = {
    "Control": {"id": "PATIENT_CONTROL_ID", "raw": {"1": "1", "2": "2"}},
    "NoDR":    {"id": "PATIENT_NODR_ID",    "raw": {"1": "1", "2": "2"}},
    "NPDR":    {"id": "PATIENT_NPDR_ID",    "raw": {"1": "1", "2": "2"}},
}

# White background of the FIGURE (page around the images)
FIGURE_BG_WHITE = True

# Invert the images themselves (dark vessels on white)?
# False = natural look: bright vessels on a black background.
INVERT_IMAGES = False

# Circular crop
CROP_DIAMETER_MM = 3.0        # 3.0 = largest disk inside the 3x3 mm image; 2.5 = exactly the analysis circle
CIRCULAR_ROWS    = (0, 1, 2)  # 0 = Original, 1 = Binary, 2 = Processed  (remove a number to keep that row square)

# Row names
ROW_LABELS = ("Original", "Binary", "Processed")

# Only used for a warning: FAZ centre farther than this from the image centre (px).
MAX_CENTER_OFFSET_PX = 12

# Which gap definition is painted on the processed row:
#   "fixed"   -> fixed 30 um expansion
#   "bennett" -> Bennett-Littmann corrected expansion
GAP_METHOD = "fixed"

OUT_NAME = f"Panel_3x6_{IMAGE_TYPE}_circular"
DPI      = 300

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

IMAGE_PX        = 320
IMAGE_MM        = 3.0
PX_PER_MM       = IMAGE_PX / IMAGE_MM
FIXED_EXPAND_UM = 30
FIXED_D1_MM     = 1.5
FIXED_D2_MM     = 2.5
DEVICE_MAG      = 3.38
CROP_R_PX       = (CROP_DIAMETER_MM / 2) * PX_PER_MM

ORANGE_BGR = (0, 140, 255)      # gap pixels (the ones counted in GPD)
FAZ_BGR    = (150, 150, 0) if INVERT_IMAGES else (210, 210, 0)   # FAZ boundary (teal / cyan)
CIRC_BGR   = (230, 160, 100)    # circles / centre dot (soft blue, BGR)
HALO_BGR   = (255, 255, 255) if INVERT_IMAGES else (0, 0, 0)     # outline around circles

ORANGE_MPL = (255/255, 140/255, 0/255)
FAZ_MPL    = (0/255, 150/255, 150/255) if INVERT_IMAGES else (0/255, 210/255, 210/255)
CIRC_MPL   = (100/255, 160/255, 230/255)

# figure colours
if FIGURE_BG_WHITE:
    FIG_BG, TXT, TXT_SUB, SPINE, LEG_BG, LEG_EDGE = "white", "#111111", "#555555", "#888888", "white", "#999999"
else:
    FIG_BG, TXT, TXT_SUB, SPINE, LEG_BG, LEG_EDGE = "#0d0d0d", "white", "#bbbbbb", "#444444", "#1a1a1a", "#555555"

LAYERS = [("SCP", "1"), ("DCP", "2")]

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


def bennett_scale(axial_length_mm: float, device_mag: float = DEVICE_MAG) -> float:
    p = 0.01306 * (axial_length_mm - 1.82)
    if p <= 0:
        warnings.warn(f"Axial length {axial_length_mm:.2f} mm -> p<=0; using p=1.")
        p = 1.0
    return p * device_mag


def load_binary(path: Path) -> np.ndarray:
    img = np.array(Image.open(path).convert("L"))
    return (img > 127).astype(np.uint8)


def load_raw(path: Path) -> np.ndarray:
    """Raw OCTA image -> uint8 grayscale, IMAGE_PX x IMAGE_PX."""
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float64)
        lo, hi = arr.min(), arr.max()
        arr = (arr - lo) / (hi - lo + 1e-9) * 255.0
    arr = arr.astype(np.uint8)
    if arr.shape != (IMAGE_PX, IMAGE_PX):
        arr = cv2.resize(arr, (IMAGE_PX, IMAGE_PX), interpolation=cv2.INTER_AREA)
    return arr


def faz_centroid(faz: np.ndarray):
    ys, xs = np.where(faz > 0)
    if len(xs) == 0:
        return IMAGE_PX // 2, IMAGE_PX // 2
    return int(np.mean(xs)), int(np.mean(ys))


def make_circle_mask(shape, cx, cy, r_px: float) -> np.ndarray:
    h, w = shape
    Y, X = np.ogrid[:h, :w]
    return ((X - cx) ** 2 + (Y - cy) ** 2 <= r_px ** 2).astype(np.uint8)


def dilate_mask(mask: np.ndarray, r_px: float) -> np.ndarray:
    r = max(1, int(round(r_px)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask, se, iterations=1)


def draw_dashed_circle(canvas, cx, cy, r_px, color, thickness=2):
    """Dashed circle with a halo so it stays visible on dark and on bright areas."""
    r = max(1, int(round(r_px)))
    cx_, cy_ = int(round(cx)), int(round(cy))
    step, gap = 12, 8
    segs = []
    for deg in range(0, 360, step + gap):
        a1, a2 = math.radians(deg), math.radians(deg + step)
        segs.append([(int(cx_ + r * np.cos(t)), int(cy_ + r * np.sin(t)))
                     for t in np.linspace(a1, a2, 20)])
    for col, th in ((HALO_BGR, thickness + 3), (color, thickness)):   # halo first, then line
        for pts in segs:
            for i in range(len(pts) - 1):
                cv2.line(canvas, pts[i], pts[i + 1], col, th, cv2.LINE_AA)


def draw_faz_contour(canvas, faz_mask):
    faz_u8 = (faz_mask * 255).astype(np.uint8)
    conts, _ = cv2.findContours(faz_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, conts, -1, FAZ_BGR, 1)

# ─────────────────────────────────────────────────────────────────────────────
# PANEL BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def build_raw_panel(raw):
    """Raw (pre-binarisation) image, no overlays."""
    gray = 255 - raw if INVERT_IMAGES else raw
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def build_binary_panel(vessel):
    """Binary vessel mask as it is (no overlays)."""
    gray = (vessel * 255).astype(np.uint8)
    if INVERT_IMAGES:
        gray = 255 - gray
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def build_gap_panel(vessel, faz, axial_length_mm):
    shape = vessel.shape
    r2_px = (FIXED_D2_MM / 2) * PX_PER_MM
    r1_px = (FIXED_D1_MM / 2) * PX_PER_MM
    exp_fix_px = (FIXED_EXPAND_UM / 1000.0) * PX_PER_MM
    exp_bl_px = (FIXED_EXPAND_UM / 1000.0) / bennett_scale(axial_length_mm) * PX_PER_MM

    cx, cy = faz_centroid(faz)
    vessel_clean = vessel.copy()
    vessel_clean[faz > 0] = 0

    outer = make_circle_mask(shape, cx, cy, r2_px)
    region = (outer & (faz == 0)).astype(np.uint8)
    v_clip = (vessel_clean & outer).astype(np.uint8)

    gap_fix = (dilate_mask(v_clip, exp_fix_px) == 0) & (region > 0)
    gap_bl = (dilate_mask(v_clip, exp_bl_px) == 0) & (region > 0)

    base = (vessel_clean * 255).astype(np.uint8)
    if INVERT_IMAGES:
        base = 255 - base
    canvas = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    gap = gap_fix if GAP_METHOD == "fixed" else gap_bl
    canvas[gap] = ORANGE_BGR

    draw_faz_contour(canvas, faz)
    draw_dashed_circle(canvas, cx, cy, r1_px, CIRC_BGR, 2)
    draw_dashed_circle(canvas, cx, cy, r2_px, CIRC_BGR, 2)
    cv2.circle(canvas, (int(cx), int(cy)), 5, HALO_BGR, -1)
    cv2.circle(canvas, (int(cx), int(cy)), 3, CIRC_BGR, -1)
    return canvas

# ─────────────────────────────────────────────────────────────────────────────
# PATIENT SELECTION
# ─────────────────────────────────────────────────────────────────────────────

def load_patient(folder: Path):
    """Return (pid, eye, axial, {'1': (vessel, faz), '2': (vessel, faz)}) or None."""
    parsed = parse_folder(folder.name)
    if parsed is None:
        return None
    pid, eye, axial = parsed
    layers = {}
    for _, ln in LAYERS:
        v_path = folder / f"{IMAGE_TYPE}_{ln}.tif"
        f_path = folder / f"FAZ_mask{ln}.tif"
        if v_path.exists() and f_path.exists():
            try:
                layers[ln] = (load_binary(v_path), load_binary(f_path))
            except Exception as exc:
                warnings.warn(f"Load error {folder.name}: {exc}")
    return pid, eye, axial, layers


def center_offset(faz: np.ndarray) -> float:
    cx, cy = faz_centroid(faz)
    c = (IMAGE_PX - 1) / 2.0
    return math.hypot(cx - c, cy - c)


def circles_fit(faz: np.ndarray) -> bool:
    cx, cy = faz_centroid(faz)
    r2 = (FIXED_D2_MM / 2) * PX_PER_MM
    return min(cx, cy, IMAGE_PX - 1 - cx, IMAGE_PX - 1 - cy) >= r2


def _same_id(a: str, b: str) -> bool:
    return a.strip() == b.strip() or a.strip().lstrip("0") == b.strip().lstrip("0")


def find_patient(label: str):
    """Find the GPD folder of the patient ID given in PATIENTS[label]."""
    pid_wanted = PATIENTS[label]["id"]
    found = []   # (worst_offset, src, folder_name, rec)
    for src in GROUP_SOURCES[label]:
        g_path = GPD_DIR / src
        if not g_path.exists():
            continue
        for folder in sorted(p for p in g_path.iterdir() if p.is_dir()):
            parsed = parse_folder(folder.name)
            if parsed is None or not _same_id(parsed[0], pid_wanted):
                continue
            rec = load_patient(folder)
            if rec is None or not rec[3]:
                continue
            offs = [center_offset(f) for _, f in rec[3].values()]
            found.append((max(offs), src, folder.name, rec))
    if not found:
        print(f"[warn] {label}: patient {pid_wanted} not found in {GROUP_SOURCES[label]}")
        return None
    if len(found) > 1:
        print(f"[info] {label}: {len(found)} eyes found for this ID -> using the best-centred one")
    found.sort(key=lambda t: t[0])
    worst, src, name, rec = found[0]
    print(f"  {label}: {src} / {name}   (FAZ centre offset {worst:.1f} px)")
    if worst > MAX_CENTER_OFFSET_PX or not all(circles_fit(f) for _, f in rec[3].values()):
        print(f"[warn] {label}: FAZ is not well centred (offset {worst:.1f} px)")
    return src, name, rec


def find_raw(pid: str, stem: str):
    """Locate raw_image/<...>/<stem>.tif (inside a folder containing the ID if there are several)."""
    exts = (".tif", ".tiff")
    for root in RAW_DIRS:
        if not root.exists():
            continue
        for cand in (root / pid / f"{stem}.tif", root / pid / f"{stem}.tiff",
                     root / f"{stem}.tif", root / f"{stem}.tiff"):
            if cand.exists():
                return cand
        matches = [p for p in root.rglob("*")
                   if p.is_file() and p.stem == stem and p.suffix.lower() in exts]
        with_id = [p for p in matches if pid in str(p.relative_to(root))]
        if with_id:
            return with_id[0]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print(f"[warn] {stem}.tif: {len(matches)} matches in {root}, none under ID {pid}")
    print(f"[warn] raw image {stem}.tif not found (searched: {[str(r) for r in RAW_DIRS]})")
    return None

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE
# ─────────────────────────────────────────────────────────────────────────────

def _rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def circle_crop(bgr):
    """Keep only a disk around the image centre; outside = figure background (soft edge)."""
    c = (IMAGE_PX - 1) / 2.0
    Y, X = np.ogrid[:IMAGE_PX, :IMAGE_PX]
    d = np.sqrt((X - c) ** 2 + (Y - c) ** 2)
    alpha = np.clip(CROP_R_PX - d + 0.5, 0, 1)[..., None]
    bg = 255 if FIGURE_BG_WHITE else 13
    out = bgr.astype(np.float32) * alpha + bg * (1 - alpha)
    return out.astype(np.uint8)


def placeholder():
    bg = 255 if INVERT_IMAGES else 0
    ph = np.full((IMAGE_PX, IMAGE_PX, 3), bg, np.uint8)
    cv2.putText(ph, "N/A", (110, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (150, 150, 150), 2, cv2.LINE_AA)
    return ph


def make_figure():
    labels = list(PATIENTS.keys())          # Control, NoDR, NPDR
    selected = {lab: find_patient(lab) for lab in labels}

    fig, axes = plt.subplots(3, 6, figsize=(21, 11.5), dpi=130)
    fig.patch.set_facecolor(FIG_BG)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.86, bottom=0.07,
                        wspace=0.04, hspace=0.04)

    for gi, lab in enumerate(labels):
        res = selected[lab]
        pid_wanted = PATIENTS[lab]["id"]
        for li, (lname, ln) in enumerate(LAYERS):
            col = gi * 2 + li

            raw_panel, bin_panel, proc_panel = placeholder(), placeholder(), placeholder()
            if res is not None and ln in res[2][3]:
                _, _, (pid, eye, axial, layers) = res
                vessel, faz = layers[ln]
                bin_panel = build_binary_panel(vessel)
                proc_panel = build_gap_panel(vessel, faz, axial)

            raw_path = find_raw(pid_wanted, PATIENTS[lab]["raw"][ln])
            if raw_path is not None:
                try:
                    raw_panel = build_raw_panel(load_raw(raw_path))
                except Exception as exc:
                    print(f"[warn] could not read {raw_path}: {exc}")

            for row, img in enumerate((raw_panel, bin_panel, proc_panel)):
                ax = axes[row, col]
                circ = row in CIRCULAR_ROWS
                ax.imshow(_rgb(circle_crop(img) if circ else img), interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    if circ:
                        s.set_visible(False)
                    else:
                        s.set_edgecolor(SPINE); s.set_linewidth(1.0)
                if circ:
                    c0 = (IMAGE_PX - 1) / 2.0
                    ax.add_patch(mpatches.Circle((c0, c0), CROP_R_PX, fill=False,
                                                 edgecolor=SPINE, linewidth=1.0))
                    ax.set_xlim(-0.5, IMAGE_PX - 0.5)
                    ax.set_ylim(IMAGE_PX - 0.5, -0.5)

            axes[0, col].set_title(lname, color=TXT, fontsize=12,
                                   fontweight="bold", pad=6, fontfamily="monospace")

        # group header spanning the two columns (group name only)
        p0 = axes[0, gi * 2].get_position()
        p1 = axes[0, gi * 2 + 1].get_position()
        x_mid = (p0.x0 + p1.x1) / 2
        fig.text(x_mid, 0.93, lab, ha="center", va="bottom", color=TXT,
                 fontsize=15, fontweight="bold", fontfamily="monospace")
        fig.add_artist(Line2D([p0.x0, p1.x1], [0.92, 0.92], color=SPINE,
                              linewidth=1.0, transform=fig.transFigure))

    axes[0, 0].set_ylabel(ROW_LABELS[0], color=TXT, fontsize=11,
                          fontweight="bold", fontfamily="monospace", labelpad=8)
    axes[1, 0].set_ylabel(ROW_LABELS[1], color=TXT, fontsize=11,
                          fontweight="bold", fontfamily="monospace", labelpad=8)
    axes[2, 0].set_ylabel(ROW_LABELS[2], color=TXT, fontsize=11,
                          fontweight="bold", fontfamily="monospace", labelpad=8)

    handles = [
        mpatches.Patch(color=ORANGE_MPL, label="Gap pixels (counted in GPD)"),
        Line2D([0], [0], color=CIRC_MPL, linestyle="--", linewidth=2,
               label="Circles Ø 1.5 / 2.5 mm"),
        mpatches.Patch(edgecolor=FAZ_MPL, facecolor="black", linewidth=1.5,
                       label="FAZ boundary"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
               facecolor=LEG_BG, edgecolor=LEG_EDGE, labelcolor=TXT,
               framealpha=0.95, bbox_to_anchor=(0.5, 0.01))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"{OUT_NAME}.{ext}"
        fig.savefig(str(out), dpi=DPI, facecolor=fig.get_facecolor())
        print(f"  Saved: {out}")
    plt.close(fig)


def main():
    print("=" * 60)
    print(f"  OCTA panel 3x6  |  image type: {IMAGE_TYPE}")
    print(f"  Input : {GPD_DIR}")
    print(f"  Raw   : {[str(r) for r in RAW_DIRS]}")
    print(f"  Output: {OUT_DIR}")
    print("=" * 60)
    make_figure()
    print("\nDone.")


if __name__ == "__main__":
    main()