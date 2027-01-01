"""Shared figure style for the master draft (paper/master). Every figure script imports this module so that
colours, fonts, sizes and axes are identical across figures.

Palette: warm, muted, validated with the dataviz skill's validate_palette.js (light mode, white surface):
the 5 categorical slots pass lightness, chroma, adjacent CVD (worst dE 16.6) and normal-vision (worst 23.3)
checks. All-pairs separation is NOT guaranteed past 2 slots, so scatter plots use at most 2 hues plus a
neutral, and always add a marker-shape difference (secondary encoding).
"""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "paper", "master", "figures")
STUDY = os.path.abspath(os.path.join(REPO, "..", "..", "xl_out", "study"))  # laptop data root

# ---- categorical, fixed order (never cycle; fold a 6th series into 'other' or facet)
TERRACOTTA = "#BF4F2B"
TEAL = "#00809E"
OCHRE = "#B3820E"
PLUM = "#8D479A"
OLIVE = "#5C8E26"
CAT = [TERRACOTTA, TEAL, OCHRE, PLUM, OLIVE]

# ---- neutrals (text inks, context marks, grid)
INK = "#2B2420"          # main text / axis labels
INK_2 = "#6B615A"        # secondary text, tick labels
CONTEXT = "#A39990"      # context series (e.g. parent, chance, reference)
GRID = "#E6DFD7"         # hairline grid
SURFACE = "#FFFFFF"

# ---- fixed semantic roles used across the whole paper (colour follows the entity, never the rank)
ROLE = {
    "T1": TERRACOTTA,      # plain English fine-tuning: the problem
    "T7": TEAL,            # multilingual self-distillation
    "B1": OCHRE,           # co-occur arm
    "B5": PLUM,            # separate-translation arm
    "B4": OLIVE,           # T7 with hard targets
    "teacher": INK,        # the model with the fact in its prompt (ceiling)
    "parent": CONTEXT,     # untouched model
    "q7": TERRACOTTA,      # Qwen2.5-7B when models are the series
    "l8": TEAL,            # Llama-3.1-8B
}
MODEL_NAME = {"q7": "Qwen2.5-7B", "l8": "Llama-3.1-8B", "mistral": "Mistral-7B", "q14": "Qwen2.5-14B",
              "q15": "Qwen2.5-1.5B"}
LANG_ORDER = ["en", "de", "fr", "es", "tr", "ru", "hi", "ur", "zh", "zh-hant", "as"]
LANG_NAME = {"en": "EN", "de": "DE", "fr": "FR", "es": "ES", "tr": "TR", "ru": "RU", "hi": "HI", "ur": "UR",
             "zh": "ZH", "zh-hant": "ZH-Hant", "as": "AS"}

# ---- sequential (magnitude): one warm hue, light -> dark
SEQ = LinearSegmentedColormap.from_list("warm_seq", ["#FBF5EC", "#F1D9B8", "#DFA67A", "#C2673F", "#8A3A1E", "#5A2410"])
# ---- diverging (polarity): teal <- neutral grey -> terracotta
DIV = LinearSegmentedColormap.from_list("warm_div", ["#005F77", "#4FA3B8", "#EDE8E3", "#D98A6A", "#9C3A1C"])

# ---- sizes: the paper's text width is 6.3 in (single column, 11pt)
FULL_W = 6.3
HALF_W = 3.05

def _add_biolinum():
    """Register the paper's sans font (Linux Biolinum O, shipped with TeX) so figures match the text."""
    import glob, subprocess
    from matplotlib import font_manager
    try:
        p = subprocess.run(["kpsewhich", "LinBiolinum_R.otf"], capture_output=True, text=True).stdout.strip()
    except OSError:
        p = ""
    if p:
        for f in glob.glob(os.path.join(os.path.dirname(p), "LinBiolinum_*.otf")):
            font_manager.fontManager.addfont(f)

def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 8.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#BDB3A9",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "patch.linewidth": 0,
        "text.color": INK,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
    })

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name + ".pdf")
    fig.savefig(p)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=130)  # preview only, for visual checks
    plt.close(fig)
    return p

def ci_err(est, lo, hi):
    """matplotlib yerr/xerr pair from an estimate and its CI."""
    return [[est - lo], [hi - est]]
