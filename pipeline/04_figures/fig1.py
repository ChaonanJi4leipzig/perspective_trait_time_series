"""Recreate the supplied spectral-coverage figure using measured band metadata.

Run from any directory: python fig1.py
The EnMAP CSV and reference spectrum must be supplied as inputs.
"""

from pathlib import Path
import csv

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np


from config import FIGURES, ASSETS
HERE = ASSETS
OUT = FIGURES / "fig1_recreated"
ENMAP_FILL = "#a7dfb1"
ENMAP_EDGE = "#5fc77b"

# Nominal Sentinel-2A MSI centres and FWHM (nm), USGS EROS band table.
# B8 and B8A are both included; B10 is the cirrus band.
S2_BANDS = (
    ("B1", 443, 20), ("B2", 490, 65), ("B3", 560, 35),
    ("B4", 665, 30), ("B5", 705, 15), ("B6", 740, 15),
    ("B7", 783, 20), ("B8", 842, 115), ("B8A", 865, 20),
    ("B9", 945, 20), ("B10", 1375, 30), ("B11", 1610, 90),
    ("B12", 2190, 180),
)

# The reference figure omits strong atmospheric-water absorption windows.
# Keep the nominal bands in the CSV and make this display mask explicit.
ATMOSPHERIC_WINDOWS = ((1400, 1450), (1770, 1935))


def read_usgs_values(path):
    """USGS splib07a ASCII files have a one-line header and micron units."""
    values = []
    for line in path.read_text(errors="replace").splitlines()[1:]:
        try:
            values.append(float(line))
        except ValueError:
            continue
    return np.asarray(values, dtype=float)


def load_spruce():
    folder = HERE / "spruce" / "splib07a_Blue_Spruce_DW92-5_needles_BECKa_AREF"
    spectrum = read_usgs_values(folder / "splib07a_Blue_Spruce_DW92-5_needles_BECKa_AREF.txt")
    wavelength = read_usgs_values(next(folder.glob("*Wavelengths*.txt"))) * 1000
    if wavelength.size != spectrum.size:
        raise ValueError("USGS wavelength and reflectance arrays have different lengths")
    spectrum[(spectrum < 0) | (spectrum > 1)] = np.nan  # USGS missing-data sentinel
    return wavelength, spectrum * 100


def load_enmap():
    with (HERE / "enmap_band_characteristics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [(float(row["center_nm"]), float(row["fwhm_nm"])) for row in rows]


def draw_band(ax, center, fwhm, height, fill, edge, width=0.52, alpha=1,
              zorder=1):
    ax.add_patch(Rectangle((center - fwhm / 2, 0), fwhm, height,
                           facecolor=fill, edgecolor=edge, linewidth=width,
                           alpha=alpha, zorder=zorder))


def feature_group(ax, waves, spectrum_wavelength, spectrum_reflectance,
                  left, right, y, label, color,
                  label_x, label_y, align="left"):
    ax.hlines(y, left, right, color=color, linewidth=1.65, zorder=6)
    valid = np.isfinite(spectrum_reflectance)
    for wave in waves:
        spectrum_y = np.interp(wave, spectrum_wavelength[valid],
                               spectrum_reflectance[valid])
        ax.vlines(wave, spectrum_y, y, color="#292929", linestyles=(0, (4, 3)),
                  linewidth=0.65, zorder=5)
    ax.text(label_x, label_y, label, ha=align, va="bottom", color=color,
            fontsize=7.3, fontweight="bold", linespacing=1.14, zorder=8)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })

    # Single comparison panel; 183 mm is a common Nature two-column width.
    fig, ax = plt.subplots(figsize=(183 / 25.4, 92 / 25.4))
    fig.subplots_adjust(left=0.078, right=0.965, bottom=0.16, top=0.965)

    for _, center, fwhm in S2_BANDS:
        draw_band(ax, center, fwhm, 45, "#989c99", "#707571", width=0.58,
                  alpha=0.88, zorder=2)

    enmap = load_enmap()
    for center, fwhm in enmap:
        if any(lo <= center <= hi for lo, hi in ATMOSPHERIC_WINDOWS):
            continue
        draw_band(ax, center, fwhm / 12, 48, ENMAP_FILL, ENMAP_EDGE,
                  alpha=1, zorder=1)

    wavelength, reflectance = load_spruce()
    ax.plot(wavelength, reflectance, color="black", linewidth=1.55,
            solid_capstyle="round", zorder=7)

    feature_group(ax, [450, 515, 550, 570, 650, 687], wavelength, reflectance,
                  450, 687, 55,
                  "Pigments\n(Chlorophyll,\nCarotenoids,\nAnthocyanin)\n(450, 515,\n550, 570,\n650, 687 nm)",
                  "#D55E00", 555, 58.2, align="center")
    feature_group(ax, [687, 760, 855, 1045, 1100], wavelength, reflectance,
                  687, 1100, 65,
                  "Biophysical\nquantities\n(e.g. biomass,\nLAI, plant density)\n(687, 760,\n855, 1045,\n1100 nm)",
                  "#007F5C", 713, 68.3)
    feature_group(ax, [970, 1180, 1245, 1760, 1950, 2050, 2145, 2173],
                  wavelength, reflectance, 970, 2173, 75,
                  "Water (970, 1180, 1245, 1760, 1950, 2050, 2145, 2173 nm)",
                  "#0072B2", 1120, 75.9)
    feature_group(ax, [1515, 1620, 1725, 1990, 2090, 2150, 2310],
                  wavelength, reflectance, 1515, 2310, 55,
                  "Lignin,\ncellulose,\nsenescent\nmaterial\n"
                  "(1515, 1620,\n1725, 1990,\n2090, 2150,\n2310 nm)",
                  "#83418A", 2480, 57.0, align="right")

    ax.set_xlim(350, 2500)
    ax.set_ylim(0, 100)
    ax.set_xticks(np.arange(500, 2501, 250))
    ax.set_xticks(np.arange(400, 2501, 50), minor=True)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_yticks(np.arange(0, 101, 5), minor=True)
    ax.tick_params(axis="both", which="major", direction="out", length=3.2,
                   width=0.8, pad=3, labelsize=9.2)
    ax.tick_params(axis="both", which="minor", direction="out", length=1.9,
                   width=0.65)
    ax.set_xlabel("Wavelength (nm)", fontsize=9, fontweight="bold", labelpad=6)
    ax.set_ylabel("Reflectance (%)", fontsize=9, fontweight="bold", labelpad=2.3)

    handles = [
        Patch(facecolor="#989c99", edgecolor="#707571", label="Sentinel-2 bands"),
        Patch(facecolor=ENMAP_FILL, edgecolor=ENMAP_EDGE, label="EnMAP bands"),
        Line2D([0], [0], color="black", lw=1.55, label="Lab spectrum"),
    ]
    ax.legend(handles=handles, loc="upper right", ncol=3, frameon=False,
              columnspacing=1.4, handlelength=1.8, handletextpad=0.5,
              fontsize=9.5, bbox_to_anchor=(1, 1.02))

    for extension, opts in (("png", {"dpi": 600}),
                            ("pdf", {}), ("svg", {})):
        fig.savefig(OUT.with_suffix("." + extension), bbox_inches="tight",
                    pad_inches=0, **opts)
    plt.close(fig)
    print(f"Saved {OUT}.png/.pdf/.svg; {len(enmap)} EnMAP nominal bands")


if __name__ == "__main__":
    main()
