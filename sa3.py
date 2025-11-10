# sa.py
# Smart Agriculture — NumPy Fuzzy Logic + Streamlit + Pandas + Matplotlib
# Fuzzy systems: Irrigation, Pest (crop-aware), Fertilization
# Run:  py -3.11 -m streamlit run sa.py

import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from dataclasses import dataclass
from typing import Dict, Tuple, List

st.set_page_config(page_title="Smart Agriculture Assistant – Fuzzy Logic", page_icon="🌱", layout="wide")

# -----------------------------
# Compact plot settings (smaller graphs)
# -----------------------------
PLOT_FIGSIZE = (4.4, 2.4)
PLOT_DPI = 110

# -----------------------------
# Minimal styling (clean UI)
# -----------------------------
st.markdown("""
<style>
html, body, [class*="css"]  { font-family: 'Inter', system-ui, -apple-system, Segoe UI, Roboto, 'Helvetica Neue', Arial, 'Noto Sans', 'Liberation Sans', sans-serif; }
header, .st-emotion-cache-18ni7ap { visibility: hidden; height: 0; }
.block-container { padding-top: 1.0rem; padding-bottom: 1.4rem; }
.big-title { font-size: 1.85rem; font-weight: 800; letter-spacing: .2px; }
.subtle { color: #5f6368; }
hr { margin: 0.8rem 0; }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Domain settings
# -----------------------------
CROPS       = ["Rice", "Wheat", "Cotton", "Maize"]
CROP_STAGES = ["Seedling", "Vegetative", "Flowering", "Fruiting"]
SOIL_TYPES  = ["Sandy", "Loam", "Clay"]

SOIL_HOLDING = {"Sandy": 0.8, "Loam": 1.0, "Clay": 0.9}
STAGE_IRRIG  = {"Seedling": 0.6, "Vegetative": 1.0, "Flowering": 1.2, "Fruiting": 1.1}

# Crop-specific baseline NPK targets (kg/ha of nutrient)
CROP_BASE_NPK = {
    "Rice":   {"N": 100.0, "P": 40.0, "K": 40.0},
    "Wheat":  {"N":  90.0, "P": 30.0, "K": 30.0},
    "Cotton": {"N": 120.0, "P": 40.0, "K": 60.0},
    "Maize":  {"N": 110.0, "P": 30.0, "K": 40.0},
}

# Stage nutrient demand multipliers
STAGE_N = {"Seedling": 0.6, "Vegetative": 1.0, "Flowering": 0.9, "Fruiting": 0.8}
STAGE_P = {"Seedling": 0.7, "Vegetative": 0.9, "Flowering": 1.1, "Fruiting": 1.0}
STAGE_K = {"Seedling": 0.6, "Vegetative": 0.8, "Flowering": 1.0, "Fruiting": 1.2}

# -----------------------------
# Fuzzy core (pure NumPy)
# -----------------------------
def trapmf(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    if b != a:
        idx = (x >= a) & (x < b);  y[idx] = (x[idx] - a) / (b - a)
    idx = (x >= b) & (x <= c);    y[idx] = 1.0
    if d != c:
        idx = (x > c) & (x <= d);  y[idx] = (d - x[idx]) / (d - c)
    return y

def trimf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return trapmf(x, a, b, b, c)

@dataclass
class FuzzyVar:
    name: str
    universe: Tuple[float, float]
    sets: Dict[str, Tuple[str, Tuple[float, ...]]]  # label -> (shape, params)

    def mu(self, label: str, x: np.ndarray) -> np.ndarray:
        shape, params = self.sets[label]
        if shape == "trapmf":
            a,b,c,d = params;  return trapmf(x, a,b,c,d)
        elif shape == "trimf":
            a,b,c = params;    return trimf(x, a,b,c)
        raise ValueError("Unknown membership shape")

# -----------------------------
# Input/Output variables for Irrigation & Pest
# -----------------------------
SOIL = FuzzyVar("Soil Moisture (%)", (0,100), {
    "dry":     ("trapmf", (0,0,20,35)),
    "optimal": ("trapmf", (30,45,55,70)),
    "wet":     ("trapmf", (60,80,100,100)),
})
TEMP = FuzzyVar("Temperature (°C)", (0,50), {
    "cold": ("trapmf", (0,0,12,18)),
    "mild": ("trapmf", (16,20,26,30)),
    "hot":  ("trapmf", (28,34,50,50)),
})
HUM = FuzzyVar("Humidity (%)", (0,100), {
    "low":  ("trapmf", (0,0,30,40)),
    "med":  ("trapmf", (35,45,65,75)),
    "high": ("trapmf", (70,80,100,100)),
})
RAIN = FuzzyVar("Rain Next 24h (mm)", (0,100), {
    "none":  ("trapmf", (0,0,1,3)),
    "light": ("trapmf", (2,5,12,20)),
    "heavy": ("trapmf", (15,40,100,100)),
})
IRRIG = FuzzyVar("Irrigation Need (mm)", (0,50), {
    "zero": ("trapmf", (0,0,0,5)),
    "low":  ("trapmf", (3,6,10,15)),
    "med":  ("trapmf", (12,18,25,32)),
    "high": ("trapmf", (28,36,50,50)),
})
PEST = FuzzyVar("Pest Risk (0-1)", (0,1), {
    "low":  ("trapmf", (0.0,0.0,0.25,0.4)),
    "med":  ("trapmf", (0.35,0.5,0.6,0.75)),
    "high": ("trapmf", (0.7,0.85,1.0,1.0)),
})

# -----------------------------
# NEW: Fuzzy variables for Fertilization
# -----------------------------
FERTIDX = FuzzyVar("Soil Fertility Index", (0,1), {
    "low":  ("trapmf", (0.0, 0.0, 0.25, 0.45)),
    "med":  ("trapmf", (0.35, 0.5, 0.6, 0.75)),
    "high": ("trapmf", (0.7, 0.85, 1.0, 1.0)),
})
# Stage index: Seedling=0, Vegetative=1, Flowering=2, Fruiting=3
STAGE_IDX = {"Seedling":0.0, "Vegetative":1.0, "Flowering":2.0, "Fruiting":3.0}
STAGE_FUZZ = FuzzyVar("Crop Stage (idx)", (0,3), {
    "seed": ("trimf", (-0.4, 0.0, 0.4)),
    "veg":  ("trimf", ( 0.6, 1.0, 1.4)),
    "flow": ("trimf", ( 1.6, 2.0, 2.4)),
    "fruit":("trimf", ( 2.6, 3.0, 3.4)),
})
# Soil type index: Sandy=0, Loam=1, Clay=2
SOILTYPE_IDX = {"Sandy":0.0, "Loam":1.0, "Clay":2.0}
SOILTYPE_FUZZ = FuzzyVar("Soil Type (idx)", (0,2), {
    "sandy":("trimf", (-0.3, 0.0, 0.6)),
    "loam": ("trimf", ( 0.4, 1.0, 1.6)),
    "clay": ("trimf", ( 1.4, 2.0, 2.3)),
})
FERTNEED = FuzzyVar("Fertilizer Need (0-1)", (0,1), {
    "low":  ("trapmf", (0.0, 0.0, 0.25, 0.4)),
    "med":  ("trapmf", (0.3,  0.5, 0.6,  0.75)),
    "high": ("trapmf", (0.7,  0.85, 1.0, 1.0)),
})

# -----------------------------
# Rules
# -----------------------------
IRRIGATION_RULES = [
    ({"soil":"dry","temp":"hot","rain":"none"},    {"irrig":"high"}, "Dry + hot + no rain ⇒ high irrigation"),
    ({"soil":"dry","temp":"mild","rain":"none"},   {"irrig":"med"},  "Dry + mild + no rain ⇒ medium irrigation"),
    ({"soil":"dry","rain":"light"},                {"irrig":"low"},  "Dry but some rain ⇒ low irrigation"),
    ({"soil":"optimal","rain":"none"},             {"irrig":"low"},  "Optimal moisture + no rain ⇒ small top-up"),
    ({"soil":"optimal","rain":"light"},            {"irrig":"zero"}, "Optimal + light rain ⇒ skip"),
    ({"soil":"wet"},                               {"irrig":"zero"}, "Already wet ⇒ skip"),
    ({"rain":"heavy"},                             {"irrig":"zero"}, "Heavy rain coming ⇒ skip"),
]

def pest_rules_for_crop(crop: str) -> List[Tuple[Dict[str,str], Dict[str,str], str]]:
    if crop == "Rice":
        return [
            ({"temp":"mild","hum":"high"}, {"pest":"high"}, "Rice: mild + high RH ⇒ high risk"),
            ({"temp":"hot","hum":"high"},  {"pest":"med"},  "Hot + high RH ⇒ medium (heat suppresses)"),
            ({"temp":"hot","hum":"med"},   {"pest":"med"},  "Hot + medium RH ⇒ medium"),
            ({"temp":"mild","hum":"med"},  {"pest":"med"},  "Mild + medium ⇒ medium"),
            ({"temp":"cold","hum":"low"},  {"pest":"low"},  "Cold + dry ⇒ low"),
            ({"temp":"hot","hum":"low"},   {"pest":"low"},  "Very hot + dry ⇒ low"),
        ]
    if crop == "Wheat":
        return [
            ({"temp":"mild","hum":"med"},  {"pest":"high"}, "Wheat: mild + med RH ⇒ high"),
            ({"temp":"mild","hum":"high"}, {"pest":"med"},  "Mild + high RH ⇒ medium"),
            ({"temp":"cold","hum":"med"},  {"pest":"med"},  "Cool + med ⇒ medium"),
            ({"temp":"hot","hum":"low"},   {"pest":"low"},  "Hot + dry ⇒ low"),
            ({"temp":"cold","hum":"low"},  {"pest":"low"},  "Cold + low ⇒ low"),
            ({"temp":"hot","hum":"high"},  {"pest":"med"},  "Hot + high ⇒ medium"),
        ]
    if crop == "Cotton":
        return [
            ({"temp":"hot","hum":"med"},   {"pest":"high"}, "Cotton: hot + med RH ⇒ high"),
            ({"temp":"hot","hum":"high"},  {"pest":"high"}, "Hot + high RH ⇒ high"),
            ({"temp":"mild","hum":"med"},  {"pest":"med"},  "Mild + med ⇒ medium"),
            ({"temp":"mild","hum":"high"}, {"pest":"med"},  "Mild + high ⇒ medium"),
            ({"temp":"hot","hum":"low"},   {"pest":"med"},  "Hot + low ⇒ medium"),
            ({"temp":"cold","hum":"low"},  {"pest":"low"},  "Cold + low ⇒ low"),
        ]
    # Maize default
    return [
        ({"temp":"mild","hum":"med"},  {"pest":"high"}, "Maize: mild + med RH ⇒ high"),
        ({"temp":"hot","hum":"med"},   {"pest":"med"},  "Hot + med ⇒ medium"),
        ({"temp":"hot","hum":"high"},  {"pest":"med"},  "Hot + high ⇒ medium"),
        ({"temp":"cold","hum":"low"},  {"pest":"low"},  "Cold + dry ⇒ low"),
        ({"temp":"hot","hum":"low"},  {"pest":"low"},  "Very hot + dry ⇒ low"),
        ({"temp":"mild","hum":"low"},  {"pest":"low"},  "Mild + low ⇒ low"),
    ]

# NEW: Fertilizer fuzzy rules (simple, explainable)
FERT_RULES = [
    ({"fertidx":"low", "stage":"veg"},   {"need":"high"}, "Low soil fertility + Vegetative ⇒ High fertilizer need"),
    ({"fertidx":"low", "stage":"flow"},  {"need":"high"}, "Low fertility + Flowering ⇒ High need"),
    ({"fertidx":"med", "stage":"flow"},  {"need":"med"},  "Medium fertility + Flowering ⇒ Medium need"),
    ({"fertidx":"med", "stage":"veg"},   {"need":"med"},  "Medium fertility + Vegetative ⇒ Medium need"),
    ({"fertidx":"high"},                 {"need":"low"},  "High fertility ⇒ Low need"),
    ({"soiltype":"sandy","stage":"flow"},{"need":"high"}, "Sandy + Flowering ⇒ High need (leaching)"),
    ({"soiltype":"clay","stage":"fruit"},{"need":"med"},  "Clay + Fruiting ⇒ Medium need"),
]

# -----------------------------
# Helpers
# -----------------------------
def fuzzify_crisp(vals: Dict[str,float]) -> Dict[str, Dict[str,float]]:
    mu = {}
    mu["soil"] = {k: float(SOIL.mu(k, np.array([vals["soil"]]))[0]) for k in SOIL.sets}
    mu["temp"] = {k: float(TEMP.mu(k, np.array([vals["temp"]]))[0]) for k in TEMP.sets}
    mu["hum"]  = {k: float(HUM.mu(k,  np.array([vals["hum"]]))[0])  for k in HUM.sets}
    mu["rain"] = {k: float(RAIN.mu(k, np.array([vals["rain"]]))[0]) for k in RAIN.sets}
    return mu

def rule_strength(ante: Dict[str,str], mu: Dict[str, Dict[str,float]]) -> float:
    if not ante: return 0.0
    return float(min(mu[var][lbl] for var,lbl in ante.items()))

def _trap_integral(y, x):
    """Use np.trapezoid when available; fallback to np.trapz for older NumPy."""
    try:
        return np.trapezoid(y, x)
    except AttributeError:
        return np.trapz(y, x)

def centroid(x, y):
    area = _trap_integral(y, x)
    if area <= 1e-9:
        return float((x[0]+x[-1])/2.0)
    return float(_trap_integral(x*y, x) / area)

# Inference for irrigation + pest (now returns separate notes)
def mamdani_infer(vals: Dict[str,float], crop: str):
    x_irrig = np.linspace(IRRIG.universe[0], IRRIG.universe[1], 801)
    x_pest  = np.linspace(PEST.universe[0],  PEST.universe[1],  801)
    agg_irrig = np.zeros_like(x_irrig)
    agg_pest  = np.zeros_like(x_pest)

    mu_in = fuzzify_crisp(vals)

    irrig_notes: List[Tuple[str,float]] = []
    pest_notes:  List[Tuple[str,float]] = []

    # fire irrigation rules
    for ante, cons, note in IRRIGATION_RULES:
        w = rule_strength(ante, mu_in)
        if w > 0 and "irrig" in cons:
            lbl = cons["irrig"]
            agg_irrig = np.maximum(agg_irrig, np.minimum(w, IRRIG.mu(lbl, x_irrig)))
        irrig_notes.append((note, w))

    # fire pest rules
    for ante, cons, note in pest_rules_for_crop(crop):
        w = rule_strength(ante, mu_in)
        if w > 0 and "pest" in cons:
            lbl = cons["pest"]
            agg_pest = np.maximum(agg_pest, np.minimum(w, PEST.mu(lbl, x_pest)))
        pest_notes.append((note, w))

    
    agg_pest = np.maximum(agg_pest, 0.01 * PEST.mu("med", x_pest))

    irrig_mm = centroid(x_irrig, agg_irrig)
    pest_idx = centroid(x_pest,  agg_pest)

    
    if vals["temp"] >= 38 and vals["hum"] <= 40:
        suppress = {"Rice": 0.5, "Wheat": 0.3, "Cotton": 0.4, "Maize": 0.4}
        pest_idx *= suppress.get(crop, 0.4)

    return irrig_mm, pest_idx, (irrig_notes, pest_notes), (x_irrig, agg_irrig), (x_pest, agg_pest)

# Inference for fertilization
def mamdani_infer_fert(fert_idx: float, crop_stage: str, soil_type: str):
    x_need  = np.linspace(FERTNEED.universe[0], FERTNEED.universe[1], 801)

    stg = STAGE_IDX[crop_stage]
    stp = SOILTYPE_IDX[soil_type]

    mu = {
        "fertidx": {k: float(FERTIDX.mu(k, np.array([fert_idx]))[0]) for k in FERTIDX.sets},
        "stage": {
            "seed":  float(STAGE_FUZZ.mu("seed",  np.array([stg]))[0]),
            "veg":   float(STAGE_FUZZ.mu("veg",   np.array([stg]))[0]),
            "flow":  float(STAGE_FUZZ.mu("flow",  np.array([stg]))[0]),
            "fruit": float(STAGE_FUZZ.mu("fruit", np.array([stg]))[0]),
        },
        "soiltype": {
            "sandy": float(SOILTYPE_FUZZ.mu("sandy", np.array([stp]))[0]),
            "loam":  float(SOILTYPE_FUZZ.mu("loam",  np.array([stp]))[0]),
            "clay":  float(SOILTYPE_FUZZ.mu("clay",  np.array([stp]))[0]),
        }
    }

    agg_need = np.zeros_like(x_need)
    fert_notes: List[Tuple[str,float]] = []

    for ante, cons, note in FERT_RULES:
        terms = [mu[var][lbl] for var,lbl in ante.items()]
        w = float(min(terms)) if terms else 0.0
        if w > 0:
            lbl = cons["need"]
            agg_need = np.maximum(agg_need, np.minimum(w, FERTNEED.mu(lbl, x_need)))
        fert_notes.append((note, w))

    agg_need = np.maximum(agg_need, 0.01 * FERTNEED.mu("med", x_need))
    fert_need = centroid(x_need, agg_need)
    return fert_need, fert_notes, (x_need, agg_need)

# Convert fuzzy fertilizer need → NPK (kg/ha)
def npk_from_fuzzy_need(crop: str, crop_stage: str, fert_need: float) -> Dict[str,float]:
    base = CROP_BASE_NPK.get(crop, CROP_BASE_NPK["Wheat"])
    N = base["N"] * STAGE_N[crop_stage] * float(fert_need)
    P = base["P"] * STAGE_P[crop_stage] * float(fert_need)
    K = base["K"] * STAGE_K[crop_stage] * float(fert_need)
    return {"N_kg_ha": round(N,1), "P_kg_ha": round(P,1), "K_kg_ha": round(K,1)}


with st.sidebar:
    st.markdown("#### 🌾 Smart Agriculture (Fuzzy)")
    crop       = st.selectbox("Crop", CROPS, index=1)  # default Wheat
    crop_stage = st.selectbox("Crop Stage", CROP_STAGES, index=1)
    soil_type  = st.selectbox("Soil Type", SOIL_TYPES, index=1)
    fert_idx   = st.slider("Soil Fertility Index", 0.0, 1.0, 0.5, 0.01)
    st.markdown("---")
    area_m2    = st.number_input("Field Area (m²)", min_value=1.0, value=1000.0, step=1.0,
                                 help="Used to convert irrigation from mm → liters")
    eff        = st.slider("Irrigation Efficiency", 0.4, 1.0, 0.85, 0.01,
                           help="Applied liters = (mm × m²) / efficiency")

st.markdown('<div class="big-title">Smart Agriculture Assistant – Fuzzy Logic</div>', unsafe_allow_html=True)



live_tab, batch_tab, whatif_tab = st.tabs(["Live Inputs", "Batch CSV", "What-if Simulator"])


with live_tab:
    c1, c2, c3, c4 = st.columns(4)
    with c1: soil_v = st.number_input("Soil Moisture (%)", 0.0, 100.0, 35.0, 0.5)
    with c2: temp_v = st.number_input("Temperature (°C)",   0.0, 50.0,  28.0, 0.5)
    with c3: hum_v  = st.number_input("Humidity (%)",       0.0, 100.0, 60.0, 0.5)
    with c4: rain_v = st.number_input("Rain Next 24h (mm)", 0.0, 100.0,  2.0, 0.5)

    vals = {"soil": soil_v, "temp": temp_v, "hum": hum_v, "rain": rain_v}
    irrig_mm_fuzzy, pest_idx, (irrig_notes, pest_notes), (xI, yI), (xP, yP) = mamdani_infer(vals, crop)

    # Stage + soil-type adjustments for irrigation
    irrig_mm = irrig_mm_fuzzy * STAGE_IRRIG[crop_stage] * SOIL_HOLDING[soil_type]
    liters_to_apply = (irrig_mm * area_m2) / max(eff, 1e-6)

    # Fertilization fuzzy
    fert_need, fert_notes, (xFN, yFN) = mamdani_infer_fert(fert_idx, crop_stage, soil_type)
    npk = npk_from_fuzzy_need(crop, crop_stage, fert_need)

    m1, m2, m3, m4 = st.columns([1,1,1,1.1])
    with m1: st.metric("Irrigation (mm)", f"{irrig_mm:.1f}")
    with m2: st.metric("Pest Risk (0-1)", f"{pest_idx:.2f}")
    with m3: st.metric("Fertilizer Need (0-1)", f"{fert_need:.2f}")
    with m4: st.metric("Apply Water (liters)", f"{liters_to_apply:,.0f}")

    st.caption(
        f"Irrigation: Stage×Soil multipliers {STAGE_IRRIG[crop_stage]:.2f} × {SOIL_HOLDING[soil_type]:.2f} · "
        f"Base fuzzy {irrig_mm_fuzzy:.1f} mm → Final {irrig_mm:.1f} mm"
    )
    st.caption(
        f"NPK from fuzzy need: N {npk['N_kg_ha']} • P {npk['P_kg_ha']} • K {npk['K_kg_ha']} (kg/ha)"
    )

    # --- Result Visualizations (LIVE) ---
    vc1, vc2 = st.columns([1.1, 1])
    with vc1:
        # NPK bar (kg/ha)
        figN, axN = plt.subplots(figsize=(4.8, 2.6), dpi=PLOT_DPI)
        bars_x = ["N", "P", "K"]
        bars_y = [npk["N_kg_ha"], npk["P_kg_ha"], npk["K_kg_ha"]]
        axN.bar(bars_x, bars_y)
        axN.set_title("NPK Recommendation (kg/ha)", fontsize=11)
        axN.set_ylabel("kg/ha", fontsize=9)
        for i, v in enumerate(bars_y):
            axN.text(i, v, f"{v}", ha="center", va="bottom", fontsize=9)
        figN.tight_layout()
        st.pyplot(figN)

    with vc2:
        
        def h_gauge(val, vmin, vmax, title):
            fig, ax = plt.subplots(figsize=(4.4, 0.9), dpi=PLOT_DPI)
            ax.barh([0], [val - vmin], left=vmin, height=0.6)
            ax.set_xlim(vmin, vmax); ax.set_yticks([])
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("")
            ax.set_xticks([vmin, (vmin+vmax)/2, vmax])
            ax.set_xticklabels([f"{vmin:g}", f"{(vmin+vmax)/2:g}", f"{vmax:g}"], fontsize=8)
            for spine in ax.spines.values(): spine.set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)

        h_gauge(irrig_mm, 0, 50, "Irrigation (mm)")
        h_gauge(pest_idx, 0, 1,  "Pest Risk (0–1)")
        h_gauge(fert_need, 0, 1, "Fertilizer Need (0–1)")

   
    with st.expander("Why these decisions? (Rule activity)"):
        any_rule = False

        # 💧 Irrigation
        fired = [(n, w) for (n, w) in irrig_notes if w > 0]
        if fired:
            any_rule = True
            st.write("💧 **Irrigation Rules Fired:**")
            for note, w in fired:
                st.write(f"• μ = {w:.2f} — {note}")

        # 🐛 Pest
        fired = [(n, w) for (n, w) in pest_notes if w > 0]
        if fired:
            any_rule = True
            st.write("\n🐛 **Pest Rules Fired:**")
            for note, w in fired:
                st.write(f"• μ = {w:.2f} — {note}")

        # 🌿 Fertilization
        fired = [(n, w) for (n, w) in fert_notes if w > 0]
        if fired:
            any_rule = True
            st.write("\n🌿 **Fertilization Rules Fired:**")
            for note, w in fired:
                st.write(f"• μ = {w:.2f} — {note}")

        if not any_rule:
            st.write("No strong rule activation; inputs are mid-range.")

    # ---------- Membership & Aggregated Outputs (compact plots) ----------
    with st.expander("Membership & Aggregated Outputs (compact plots)"):
        def plot_input(var: FuzzyVar, crisp_value: float, title: str):
            xs = np.linspace(var.universe[0], var.universe[1], 501)
            fig, ax = plt.subplots(figsize=PLOT_FIGSIZE, dpi=PLOT_DPI)
            for label in var.sets:
                ax.plot(xs, var.mu(label, xs), label=label)
            ax.axvline(crisp_value, linestyle="--")
            ax.set_title(title, fontsize=11)
            ax.set_xlabel(title, fontsize=9); ax.set_ylabel("μ", fontsize=9)
            ax.legend(loc="upper right", fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)

        # Inputs
        ci1, ci2 = st.columns(2)
        with ci1:
            plot_input(SOIL, soil_v, SOIL.name)
            plot_input(TEMP, temp_v, TEMP.name)
        with ci2:
            plot_input(HUM,  hum_v,  HUM.name)
            plot_input(RAIN, rain_v, RAIN.name)

        # Outputs (aggregations)
        def plot_output(name: str, xs: np.ndarray, agg: np.ndarray, crisp: float):
            fig, ax = plt.subplots(figsize=PLOT_FIGSIZE, dpi=PLOT_DPI)
            ax.plot(xs, agg)
            ax.axvline(crisp, linestyle="--")
            ax.set_title(f"{name}", fontsize=11)
            ax.set_xlabel(name, fontsize=9); ax.set_ylabel("μ", fontsize=9)
            fig.tight_layout()
            st.pyplot(fig)

        co1, co2, co3 = st.columns(3)
        with co1: plot_output("Irrigation (agg)", xI,  yI,  irrig_mm_fuzzy)
        with co2: plot_output("Pest (agg)",       xP,  yP,  pest_idx)
        with co3: plot_output("Fertilizer Need (agg)", xFN, yFN, fert_need)


# Batch CSV

with batch_tab:
    st.write("Upload CSV with columns: `soil,temp,hum,rain,fert_idx,crop_stage,soil_type,area_m2,eff,crop`")
    file = st.file_uploader("Choose a CSV file", type=["csv"])

    if file is not None:
        df = pd.read_csv(file)
        defaults = {
            "fert_idx": fert_idx, "crop_stage": crop_stage, "soil_type": soil_type,
            "area_m2": area_m2, "eff": eff, "crop": crop
        }
        for col, default in defaults.items():
            if col not in df.columns:
                df[col] = default

        out = []
        for _, r in df.iterrows():
            vals = {
                "soil": float(r.get("soil", 35)),
                "temp": float(r.get("temp", 28)),
                "hum":  float(r.get("hum",  60)),
                "rain": float(r.get("rain", 2)),
            }
            cs   = str(r.get("crop_stage", crop_stage))
            styp = str(r.get("soil_type", soil_type))
            fi   = float(r.get("fert_idx", fert_idx))
            area_row = float(r.get("area_m2", area_m2))
            eff_row  = float(r.get("eff", eff))
            crop_row = str(r.get("crop", crop))
            if crop_row not in CROPS: crop_row = crop

            irr_mm_fuzzy, pest_idx_row, _, _, _ = mamdani_infer(vals, crop_row)
            irr_mm_adj = irr_mm_fuzzy * STAGE_IRRIG.get(cs, 1.0) * SOIL_HOLDING.get(styp, 1.0)
            water_liters = (irr_mm_adj * area_row) / max(eff_row, 1e-6)

            fert_need_row, _, _ = mamdani_infer_fert(fi, cs, styp)
            npk_row = npk_from_fuzzy_need(crop_row, cs, fert_need_row)

            out.append({
                "crop": crop_row,
                "soil": vals["soil"], "temp": vals["temp"], "hum": vals["hum"], "rain": vals["rain"],
                "fert_idx": fi, "crop_stage": cs, "soil_type": styp,
                "area_m2": area_row, "eff": eff_row,
                "irrigation_mm": round(irr_mm_adj, 2),
                "water_liters": round(water_liters, 1),
                "pest_risk": round(pest_idx_row, 3),
                "fert_need": round(fert_need_row, 3),
                "N_kg_ha": npk_row["N_kg_ha"], "P_kg_ha": npk_row["P_kg_ha"], "K_kg_ha": npk_row["K_kg_ha"],
            })
        res = pd.DataFrame(out)
        st.dataframe(res, use_container_width=True)

        # --- Batch Analysis Visualizations ---
        st.markdown("### Batch Result Visualizations")

        # Histograms of outputs
        figH1, axH1 = plt.subplots(figsize=(4.6, 2.6), dpi=PLOT_DPI)
        axH1.hist(res["irrigation_mm"], bins=20)
        axH1.set_title("Irrigation (mm) distribution", fontsize=11)
        axH1.set_xlabel("Irrigation (mm)"); axH1.set_ylabel("Count")
        st.pyplot(figH1)

        figH2, axH2 = plt.subplots(figsize=(4.6, 2.6), dpi=PLOT_DPI)
        axH2.hist(res["pest_risk"], bins=20)
        axH2.set_title("Pest risk distribution", fontsize=11)
        axH2.set_xlabel("Pest risk (0–1)"); axH2.set_ylabel("Count")
        st.pyplot(figH2)

        figH3, axH3 = plt.subplots(figsize=(4.6, 2.6), dpi=PLOT_DPI)
        axH3.hist(res["fert_need"], bins=20)
        axH3.set_title("Fertilizer need distribution", fontsize=11)
        axH3.set_xlabel("Fert need (0–1)"); axH3.set_ylabel("Count")
        st.pyplot(figH3)

        # Scatter: Soil vs Irrigation
        figS, axS = plt.subplots(figsize=(4.6, 2.6), dpi=PLOT_DPI)
        axS.scatter(res["soil"], res["irrigation_mm"], s=18)
        axS.set_title("Soil moisture vs Irrigation (mm)", fontsize=11)
        axS.set_xlabel("Soil moisture (%)"); axS.set_ylabel("Irrigation (mm)")
        st.pyplot(figS)

        # Correlation heatmap for selected columns
        cols = ["soil","temp","hum","rain","irrigation_mm","pest_risk","fert_need"]
        corr = res[cols].corr(numeric_only=True).values

        figC, axC = plt.subplots(figsize=(5.2, 3.8), dpi=PLOT_DPI)
        im = axC.imshow(corr, origin="upper", aspect="auto", vmin=-1, vmax=1)
        axC.set_xticks(range(len(cols))); axC.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
        axC.set_yticks(range(len(cols))); axC.set_yticklabels(cols, fontsize=8)
        cbar = plt.colorbar(im, ax=axC); cbar.set_label("Correlation")
        axC.set_title("Correlation matrix", fontsize=11)
        figC.tight_layout()
        st.pyplot(figC)

        buf = io.StringIO()
        res.to_csv(buf, index=False)
        st.download_button("Download results CSV", buf.getvalue(),
                           file_name="smart_agri_results.csv", mime="text/csv")


# What-if Simulator

with whatif_tab:
    st.write("Experiment with inputs (all 3 fuzzy engines update).")
    s = st.slider("Soil Moisture (%)", 0.0, 100.0, 35.0, 1.0)
    t = st.slider("Temperature (°C)",   0.0, 50.0,  28.0, 1.0)
    h = st.slider("Humidity (%)",       0.0, 100.0, 60.0, 1.0)
    r = st.slider("Rain Next 24h (mm)", 0.0, 100.0,  2.0, 1.0)

    irr_mm_fz, pest_idx_w, _, _, _ = mamdani_infer({"soil":s,"temp":t,"hum":h,"rain":r}, crop)
    irr_mm_w = irr_mm_fz * STAGE_IRRIG[crop_stage] * SOIL_HOLDING[soil_type]
    liters_w = (irr_mm_w * area_m2) / max(eff, 1e-6)

    fert_need_w, _, _ = mamdani_infer_fert(fert_idx, crop_stage, soil_type)
    npk_w = npk_from_fuzzy_need(crop, crop_stage, fert_need_w)

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Irrigation (mm)", f"{irr_mm_w:.1f}")
    with c2: st.metric("Pest Risk", f"{pest_idx_w:.2f}")
    with c3: st.metric("Fert Need", f"{fert_need_w:.2f}")
    with c4: st.metric("Water (L)", f"{liters_w:,.0f}")
