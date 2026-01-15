# ============================================================
# Reaction Toolkit with Interactive Global Session
# ============================================================
# What this module does
# ---------------------
# • Reads nuclear masses from a TSV file (expects columns like: IsoI, A, Z, N, D_use[, dD])
# • Lets you initialize a global "reaction session" (projectile, target, ejectile, temperature)
# • Most physics functions auto-use the global session if you don’t pass arguments
# • Provides helpers for Q-values, Coulomb barrier, Gamow energies, and plotting utilities
#
# Key repairs in this cleaned version
# ----------------------------------
# • ONLY ONE _parse_isotope() and ONLY ONE _resolve_isotope() (no duplicates)
# • Robust isotope aliasing: He-4 / he4 / 4he, neu-1 / n-1 / N1, gamma / g / γ
# • Auto-axis for all plots (no user xlim/ylim required)
# ============================================================

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict
import numpy as np
import matplotlib.pyplot as plt
import math
import re
from matplotlib.axes import Axes

# --- mark when user explicitly sets limits (works with plt.xlim/ylim too) ---
_ORIG_SET_XLIM = Axes.set_xlim
_ORIG_SET_YLIM = Axes.set_ylim

def _set_xlim_mark(self, *args, **kwargs):
    self._user_set_xlim = True
    return _ORIG_SET_XLIM(self, *args, **kwargs)

def _set_ylim_mark(self, *args, **kwargs):
    self._user_set_ylim = True
    return _ORIG_SET_YLIM(self, *args, **kwargs)

Axes.set_xlim = _set_xlim_mark
Axes.set_ylim = _set_ylim_mark

# -----------------------------
# Constants & file path
# -----------------------------
KEV_PER_U = 931_493.86       # keV / u
MEV_PER_U = KEV_PER_U / 1000.0
file_path = "nuc_data.txt"   # TSV input file (tab-separated)

# Physical constants (units noted on each for clarity)
k_MeV = 8.6173e-11           # Boltzmann constant in MeV/K
amu_to_mev = 931.49386       # Atomic mass unit to MeV/c^2
k_keV_per_K = 8.6173e-8      # Boltzmann constant in keV/K

# ============================================================
# TSV Data loading (cached)
# ============================================================

_NUC_ROWS: Optional[List[Dict]] = None

def _load_nuc_rows() -> List[Dict]:
    """
    Load & cache the nuclear table from `file_path`.
    Normalizes a few header variants onto: IsoI, N, Z, A, D_use, dD.
    Returns list of dict rows with those keys.
    """
    global _NUC_ROWS
    if _NUC_ROWS is not None:
        return _NUC_ROWS

    header_map = {
        "IsoI": "IsoI", "N": "N", "Z": "Z", "A": "A",
        "D_use": "D_use", "D to use": "D_use", "Δ to use": "D_use",
        "dD": "dD", "σΔ": "dD", "unc": "dD",
    }

    def to_int(x):
        return int(str(x).replace("#", "").strip()) if str(x).strip() else None

    def to_float(x):
        return float(str(x).replace("#", "").strip()) if str(x).strip() else None

    rows: List[Dict] = []
    with open(file_path, "r", encoding="utf-8") as f:
        raw_header = [h.strip() for h in f.readline().rstrip("\n").split("\t")]
        header = [header_map.get(h, h) for h in raw_header]
        idx = {h: i for i, h in enumerate(header)}
        for req in ("IsoI", "A", "Z", "N", "D_use"):
            if req not in idx:
                raise KeyError(f"Required column '{req}' not found (after normalization).")

        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < len(header):
                continue
            sym = parts[idx["IsoI"]].strip()
            rowA = to_int(parts[idx["A"]]) if parts[idx["A"]].strip() else None
            rowN = to_int(parts[idx["N"]]) if parts[idx["N"]].strip() else None
            rowZ = to_int(parts[idx["Z"]]) if parts[idx["Z"]].strip() else None
            Dus  = to_float(parts[idx["D_use"]]) if parts[idx["D_use"]].strip() else None
            dD   = to_float(parts[idx["dD"]])    if ("dD" in idx and parts[idx["dD"]].strip()) else None
            rows.append({"IsoI": sym, "N": rowN, "Z": rowZ, "A": rowA, "D_use": Dus, "dD": dD})

    _NUC_ROWS = rows
    return _NUC_ROWS

def _find_by_symbol_A(symbol: str, A: Optional[int]) -> Optional[Dict]:
    """Lookup by 'IsoI' symbol and optional mass number A."""
    for r in _load_nuc_rows():
        if r["IsoI"] == symbol and (A is None or r["A"] == A):
            return r
    return None

def _find_by_ZA(Z: int, A: int) -> Optional[Dict]:
    """Lookup by charge number Z and mass number A."""
    for r in _load_nuc_rows():
        if r["Z"] == Z and r["A"] == A:
            return r
    return None

# ============================================================
# Auto-axis for ALL plots (patch plt.show)
# ============================================================

_ORIGINAL_PLT_SHOW = plt.show

def _pad_limits(vmin, vmax, frac=0.06, min_pad=1e-6):
    if vmin is None or vmax is None:
        return None
    if not np.isfinite([vmin, vmax]).all():
        return None
    if vmax == vmin:
        pad = max(abs(vmax) * frac, min_pad)
        return vmin - pad, vmax + pad
    pad = max((vmax - vmin) * frac, min_pad)
    return vmin - pad, vmax + pad

def _auto_axes_for_figure(fig):
    if fig is None:
        return
    for ax in fig.get_axes():
        try:
            user_x = bool(getattr(ax, "_user_set_xlim", False))
            user_y = bool(getattr(ax, "_user_set_ylim", False))

            # Update data limits from artists
            ax.relim(visible_only=True)

            # IMPORTANT: only autoscale the axes the user did NOT lock
            ax.autoscale_view(scalex=not user_x, scaley=not user_y)

            # If user did not set xlim/ylim, add padding.
            # Use ORIGINAL setters so auto-axis does NOT mark user flags.
            if not user_x:
                xmin, xmax = ax.get_xlim()
                xx = _pad_limits(xmin, xmax)
                if xx:
                    _ORIG_SET_XLIM(ax, *xx)

            if not user_y:
                ymin, ymax = ax.get_ylim()
                yy = _pad_limits(ymin, ymax)
                if yy:
                    _ORIG_SET_YLIM(ax, *yy)

        except Exception:
            pass


def _patched_show(*args, **kwargs):
    try:
        _auto_axes_for_figure(plt.gcf())
    except Exception:
        pass
    return _ORIGINAL_PLT_SHOW(*args, **kwargs)

plt.show = _patched_show

# ============================================================
# Robust isotope alias dictionary (built from nuc_data.txt)
# ============================================================

ISO_ALIASES: Optional[Dict[str, str]] = None

def _clean_key(s: str) -> str:
    s = str(s).strip()
    s = s.replace("–", "-").replace("—", "-")
    s = s.replace(" ", "").replace("_", "")
    return s.casefold()

def _canon_key(sym: str, A: int) -> str:
    return f"{sym}-{A}"

def _make_variants(sym: str, A: int) -> set:
    symS = str(sym).strip()
    return {
        f"{symS}-{A}",
        f"{symS}{A}",
        f"{A}{symS}",
        f"{symS.lower()}-{A}",
        f"{symS.lower()}{A}",
        f"{A}{symS.lower()}",
        f"{symS.upper()}-{A}",
        f"{symS.upper()}{A}",
        f"{A}{symS.upper()}",
        f"{symS}_{A}",
        f"{symS} {A}",
        f"{symS} - {A}",
        f"{A} {symS}",
    }

def build_isotope_alias_dict() -> Dict[str, str]:
    rows = _load_nuc_rows()

    canon_list = []
    for r in rows:
        sym = str(r.get("IsoI", "")).strip()
        A = r.get("A", None)
        if sym and isinstance(A, int):
            canon_list.append(_canon_key(sym, A))

    aliases: Dict[str, str] = {}
    for ck in canon_list:
        sym, Astr = ck.split("-", 1)
        A = int(Astr)
        for v in _make_variants(sym, A):
            aliases[_clean_key(v)] = ck

    # gamma shortcuts
    for gi in ["g", "gam", "gamma", "photon", "γ"]:
        aliases[_clean_key(gi)] = "gamma"

    # neutron synonyms -> neutron-like entry in table if present else stub
    neutron_canon = None
    for ck in canon_list:
        sym, Astr = ck.split("-", 1)
        if int(Astr) == 1 and sym.casefold() in ("n", "neu", "neut", "neutron"):
            neutron_canon = ck
            break

    neutron_inputs = ["neu-1", "neu1", "neu", "n-1", "n1", "n", "N-1", "N1", "N", "neutron"]
    if neutron_canon is not None:
        for ni in neutron_inputs:
            aliases[_clean_key(ni)] = neutron_canon
    else:
        for ni in neutron_inputs:
            aliases[_clean_key(ni)] = "NEUTRON_STUB"

    return aliases

def _get_aliases() -> Dict[str, str]:
    global ISO_ALIASES
    if ISO_ALIASES is None:
        ISO_ALIASES = build_isotope_alias_dict()
    return ISO_ALIASES

# ============================================================
# Session (interactive init)
# ============================================================

def _parse_isotope(s: str) -> Tuple[str, Optional[int]]:
    """
    Robust parse:
      He-4 / he-4 / he4 / 4he
      neu-1 / n-1 / N1 / neutron
      gamma / g / γ
    Returns:
      ("gamma", None) or ("NEUTRON_STUB", None) or (symbol_from_table, A)
    """
    aliases = _get_aliases()
    raw = str(s).strip()
    k = _clean_key(raw)

    if k in aliases:
        canon = aliases[k]
        if canon == "gamma":
            return "gamma", None
        if canon == "NEUTRON_STUB":
            return "NEUTRON_STUB", None
        sym, Astr = canon.split("-", 1)
        return sym, int(Astr)

    # fallback pattern: he4, he-4, 4he
    compact = raw.replace(" ", "")
    m1 = re.fullmatch(r"([A-Za-z]+)-?(\d+)", compact)
    m2 = re.fullmatch(r"(\d+)([A-Za-z]+)", compact)
    if m1:
        sym = m1.group(1)
        A = int(m1.group(2))
        k2 = _clean_key(f"{sym}-{A}")
        if k2 in aliases:
            symC, Astr = aliases[k2].split("-", 1)
            return symC, int(Astr)
    if m2:
        A = int(m2.group(1))
        sym = m2.group(2)
        k2 = _clean_key(f"{sym}-{A}")
        if k2 in aliases:
            symC, Astr = aliases[k2].split("-", 1)
            return symC, int(Astr)

    raise ValueError(
        f"Isotope '{s}' not recognized.\n"
        f"Try: He-4 / he4 / 4he, neu-1 / n-1 / N1 / neutron, or gamma."
    )

def _gamma_row(role: Optional[str] = None) -> Dict:
    """Create a placeholder dict representing 'gamma' for role-tagging."""
    d = {"IsoI": "gamma", "N": 0, "Z": 0, "A": 0, "D_use": 0.0, "dD": 0.0}
    if role:
        d["role"] = role
    return d

def _resolve_isotope(s: str, role: str) -> Dict:
    """
    Resolve user input to isotope dict (from table), with role tagging.
    """
    sym, A = _parse_isotope(s)
    if sym == "gamma":
        return _gamma_row(role)
    if sym == "NEUTRON_STUB":
        return {"IsoI": "n", "N": 1, "Z": 0, "A": 1, "D_use": 0.0, "dD": 0.0, "role": role}

    r = _find_by_symbol_A(sym, A)
    if r is None:
        raise ValueError(f"{role} '{s}' resolved to '{sym}-{A}' but row not found in '{file_path}'.")
    rr = dict(r)
    rr["role"] = role
    return rr

def _compute_recoil(p: Dict, t: Dict, e: Dict) -> Dict:
    """
    Infer recoil Z,A from Z_p + Z_t - Z_e, A_p + A_t - A_e.
    If absent in the table, return a stub with 'IsoI'='?'.
    """
    def ZA(r):
        return (r["Z"] or 0, r["A"] or 0)
    Zp, Ap = ZA(p); Zt, At = ZA(t); Ze, Ae = ZA(e)
    Zr = Zp + Zt - Ze
    Ar = Ap + At - Ae
    rr = _find_by_ZA(Zr, Ar)
    if rr is None:
        rr = {"IsoI": "?", "N": None, "Z": Zr, "A": Ar, "D_use": None, "dD": None}
    rr = dict(rr)
    rr["role"] = "recoil"
    return rr

def _parse_T_to_MK(s: str) -> float:
    """
    Parse temperature strings to MK (mega-Kelvin).
    Accepted forms: '15', '15 MK', '1.5e7 K', etc.
    """
    s = str(s).strip().lower().replace("°", "")
    s = s.replace(" mk", "mk").replace(" k", "k")
    if s.endswith("mk"):
        return float(s[:-2])
    if s.endswith("k"):
        return float(s[:-1]) / 1.0e6
    val = float(s)
    return val / 1.0e6 if val >= 5.0e5 else val

def safe_name(iso: Optional[Dict]) -> str:
    """Pretty name for printing."""
    if iso is None:
        return "N/A"
    if str(iso.get("IsoI", "")).lower() == "gamma":
        return "gamma"
    return f"{iso.get('IsoI','?')}-{iso.get('A','?')}"

@dataclass
class ReactionSession:
    projectile: Dict
    target: Dict
    ejectile: Dict
    recoil: Dict
    T_MK: float

_GLOBAL_SESSION: Optional[ReactionSession] = None

def get_session() -> ReactionSession:
    """Return the active global session or raise if none."""
    if _GLOBAL_SESSION is None:
        raise RuntimeError("No active session. Run init_session() first.")
    return _GLOBAL_SESSION

def reset_session() -> None:
    """Clear global session."""
    global _GLOBAL_SESSION
    _GLOBAL_SESSION = None

def init_session() -> ReactionSession:
    """
    Interactive session setup. Call any time to (re)initialize.
    """
    print("=== init session ===")
    proj_txt = input("please specify the projectile e.g., He-4,H-1 :").strip()
    targ_txt = input("please specify the target / trajectory e.g., Ne-20 :").strip()
    ejec_txt = input("please specify the ejectile e.g., neu-1,gamma :  ").strip()
    temp_txt = input("please specify the temperature of interest : e.g., 15 (in MK)").strip()

    p = _resolve_isotope(proj_txt, "projectile")
    t = _resolve_isotope(targ_txt, "target")
    e = _resolve_isotope(ejec_txt, "ejectile")
    r = _compute_recoil(p, t, e)
    T_MK = _parse_T_to_MK(temp_txt)

    global _GLOBAL_SESSION
    _GLOBAL_SESSION = ReactionSession(p, t, e, r, T_MK)

    print(f"[session] projectile={safe_name(p)}, target={safe_name(t)}, ejectile={safe_name(e)}, T={T_MK:.3f} MK")
    return _GLOBAL_SESSION

# ============================================================
# Tracing / strict role checks (no auto-swap)
# ============================================================

def _trace_args(projectile: Dict, target: Dict, where: str = ""):
    p = f"{projectile.get('IsoI','?')}-{projectile.get('A','?')}" if isinstance(projectile, dict) else "N/A"
    t = f"{target.get('IsoI','?')}-{target.get('A','?')}" if isinstance(target, dict) else "N/A"
    rp = isinstance(projectile, dict) and projectile.get("role")
    rt = isinstance(target, dict) and target.get("role")
    loc = f" [{where}]" if where else ""
    print(f"[trace]{loc} arg(projectile)={p} role={rp} | arg(target)={t} role={rt}")

def _assert_roles_match_keywords(projectile: Dict, target: Dict, where: str = ""):
    rp = isinstance(projectile, dict) and projectile.get("role")
    rt = isinstance(target, dict) and target.get("role")
    if rp == "target" or rt == "projectile":
        loc = f" in {where}" if where else ""
        raise ValueError(
            f"[error]{loc} You passed TARGET as 'projectile' or PROJECTILE as 'target'. "
            f"Use named keywords in correct order: func(projectile=..., target=...)."
        )

# ============================================================
# Mass helpers (D_use only)
# ============================================================

def mass_excess(row: Optional[Dict]) -> Optional[float]:
    if row is None:
        return None
    if str(row.get("IsoI", "")).lower() == "gamma":
        return 0.0
    if "D_use" not in row:
        return None
    return float(row["D_use"]) / 1000.0  # MeV

def mass_amu(row: Optional[Dict]) -> Optional[float]:
    if row is None:
        return None
    if str(row.get("IsoI", "")).lower() == "gamma":
        return 0.0
    if "D_use" not in row or "A" not in row:
        return None
    return row["A"] + float(row["D_use"]) / KEV_PER_U

def mass_mev(row: Optional[Dict]) -> Optional[float]:
    if row is None:
        return None
    if str(row.get("IsoI", "")).lower() == "gamma":
        return 0.0
    if "D_use" not in row or "A" not in row:
        return None
    return row["A"] * MEV_PER_U + float(row["D_use"]) / 1000.0

# ============================================================
# Utilities (table + names)
# ============================================================

def _format_table(rows: List[List[str]], headers: List[str]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt_row(r):
        return "|" + "|".join(f" {c:<{w}} " for c, w in zip(r, widths)) + "|"

    lines = [sep, fmt_row(headers), sep]
    for r in rows:
        lines.append(fmt_row(r))
    lines.append(sep)
    return "\n".join(lines)

def _row_to_display(role: str, row: Optional[Dict]) -> List[str]:
    def fnum(x, fmt):
        return fmt.format(x) if x is not None else "N/A"
    if row is None:
        name = "N/A"; m_amu = m_mev = mex = "N/A"
    elif str(row.get("IsoI", "")).lower() == "gamma":
        name = "gamma"; m_amu = fnum(0.0, "{:.6f}"); m_mev = fnum(0.0, "{:.3f}"); mex = fnum(0.0, "{:.6f}")
    else:
        name = f"{row['IsoI']}-{row['A']}"
        m_amu = fnum(mass_amu(row), "{:.6f}")
        m_mev = fnum(mass_mev(row), "{:.3f}")
        mex   = fnum(mass_excess(row), "{:.6f}")
    return [role, name, m_amu, m_mev, mex]

# ============================================================
# Physics: Q-value, Coulomb barrier, Gamow quantities
# ============================================================

def _ensure_PT_from_session(projectile: Optional[Dict], target: Optional[Dict]):
    if projectile is None or target is None:
        s = get_session()
        projectile = s.projectile if projectile is None else projectile
        target = s.target if target is None else target
    return projectile, target

def _ensure_PTER_from_session(projectile, target, ejectile, recoil):
    s = get_session()
    projectile = s.projectile if projectile is None else projectile
    target     = s.target     if target     is None else target
    ejectile   = s.ejectile   if ejectile   is None else ejectile
    recoil     = s.recoil     if recoil     is None else recoil
    return projectile, target, ejectile, recoil

def _ensure_T_from_session(T_MK: Optional[float]) -> float:
    if T_MK is None:
        return get_session().T_MK
    return T_MK

def q_value(projectile: Optional[Dict]=None, target: Optional[Dict]=None,
            ejectile: Optional[Dict]=None, recoil: Optional[Dict]=None) -> float:
    projectile, target, ejectile, recoil = _ensure_PTER_from_session(projectile, target, ejectile, recoil)
    Mi = (mass_mev(projectile) or 0.0) + (mass_mev(target) or 0.0)
    Mf = (mass_mev(ejectile) or 0.0) + (mass_mev(recoil) or 0.0)
    return Mi - Mf

def coulomb_barrier(*, projectile: Optional[Dict]=None, target: Optional[Dict]=None,
                    r0: float = 1.3, debug: bool = False) -> Optional[float]:
    projectile, target = _ensure_PT_from_session(projectile, target)
    _assert_roles_match_keywords(projectile, target, where="coulomb_barrier")
    if projectile is None or target is None:
        return None
    if str(projectile.get("IsoI","")).lower() == "gamma" or str(target.get("IsoI","")).lower() == "gamma":
        return 0.0
    Zp, Zt = projectile.get("Z"), target.get("Z")
    mp, mt = mass_amu(projectile), mass_amu(target)
    if Zp is None or Zt is None or mp is None or mt is None:
        return None
    R = r0 * (mp**(1/3) + mt**(1/3))
    if debug:
        print(f"[debug] R = {R:.3f} fm  (r0={r0})")
    return 1.44 * Zp * Zt / R

def compute_E0_from_isotopes(projectile: Optional[Dict]=None, target: Optional[Dict]=None,
                             T_MK: Optional[float]=None, debug: bool=False) -> Optional[float]:
    projectile, target = _ensure_PT_from_session(projectile, target)
    T_MK = _ensure_T_from_session(T_MK)
    if projectile is None or target is None:
        return None
    if projectile.get("IsoI") == "gamma" or target.get("IsoI") == "gamma":
        return 0.0
    Z1, Z2 = projectile.get("Z"), target.get("Z")
    A1, A2 = projectile.get("A"), target.get("A")
    if Z1 is None or Z2 is None or A1 is None or A2 is None:
        return None
    mu = (A1 * A2) / (A1 + A2)
    E0 = 1.22 * ((Z1**2 * Z2**2 * mu * (T_MK**2)) ** (1/3))
    if debug:
        print(f"[debug] T={T_MK:.3f} MK, mu={mu:.6f} amu -> E0={E0:.2f} keV")
    return E0

def gamow_window_width(Z1: int, Z2: int, mu_amu: float, T_MK: float) -> float:
    return 0.749 * ((Z1**2 * Z2**2 * mu_amu * T_MK**5) ** (1.0/6.0))

def gamow_energy_kev(projectile: Optional[Dict]=None, target: Optional[Dict]=None,
                     debug: bool=False) -> Optional[float]:
    projectile, target = _ensure_PT_from_session(projectile, target)
    if projectile is None or target is None:
        return None
    if str(projectile.get("IsoI","")).lower() == "gamma" or str(target.get("IsoI","")).lower() == "gamma":
        return 0.0
    Z1, Z2 = projectile.get("Z"), target.get("Z")
    A1, A2 = projectile.get("A"), target.get("A")
    if Z1 is None or Z2 is None or A1 is None or A2 is None:
        return None
    mu = (A1 * A2) / (A1 + A2)
    EG = 0.9781 * (Z1**2) * (Z2**2) * mu
    if debug:
        print(f"[debug] EG={EG:.3f} keV")
    return EG

# ============================================================
# Gamow peak curve and plotting
# ============================================================

def maxwell_boltz(E_keV: np.ndarray, T_K: float) -> np.ndarray:
    kT_keV = k_keV_per_K * T_K
    with np.errstate(divide='ignore', invalid='ignore'):
        return 2.0 * np.sqrt(E_keV / (np.pi * (kT_keV ** 3))) * np.exp(-E_keV / (2.0 * kT_keV))

def plot_maxwell_boltz(*, T_MK: Optional[float]=None, E_max_keV: float=5000,
                       npts: int=100000, logx: bool=False, logy: bool=False,
                       xlim=None, ylim=None):
    T_MK = _ensure_T_from_session(T_MK)
    T_K = T_MK * 1e6
    E_keV = np.linspace(1e-20, E_max_keV, npts)
    y = maxwell_boltz(E_keV, T_K)
    plt.figure(figsize=(8, 5))
    plt.plot(E_keV, y, label=f"T = {T_MK} MK")
    if logx: plt.xscale("log")
    if logy: plt.yscale("log")
    if xlim: plt.xlim(xlim)
    if ylim: plt.ylim(ylim)
    plt.title("Maxwell Distribution for the reaction")
    plt.xlabel("Energy (keV)")
    plt.ylabel("Arbitrary Units")
    plt.grid(True, which="both", linestyle="--")
    plt.legend()
    plt.show()

# ============================================================
# Coulomb barrier curve
# ============================================================

def init_coulomb(*, projectile: Optional[Dict]=None, target: Optional[Dict]=None,
                 r0: float=1.3, r_max: float=20.0):
    projectile, target = _ensure_PT_from_session(projectile, target)
    _trace_args(projectile, target, where="init_coulomb")
    _assert_roles_match_keywords(projectile, target, where="init_coulomb")
    if str(projectile.get("IsoI","")).lower() == "gamma" or str(target.get("IsoI","")).lower() == "gamma":
        raise ValueError("Coulomb barrier not defined for gamma in entrance channel.")

    for obj, name in [(projectile, "projectile"), (target, "target")]:
        if obj.get("Z") is None:
            raise KeyError(f"{name} is missing 'Z'.")
        if obj.get("A") is None and obj.get("D_use") is None:
            raise KeyError(f"{name} needs 'A' or 'D_use' for mass_amu().")

    Zp, Zt = int(projectile["Z"]), int(target["Z"])
    mp, mt = mass_amu(projectile), mass_amu(target)
    if mp is None or mt is None:
        raise ValueError("mass_amu(projectile/target) returned None (need 'D_use' or 'A').")

    R = float(r0) * (mp**(1/3) + mt**(1/3))
    r_stop = max(float(r_max), R + 0.5)
    r = np.linspace(R, r_stop, 1000)
    V = 1.44 * Zp * Zt / r

    plt.figure(figsize=(8, 5))
    plt.plot(r, V, label=f"{safe_name(projectile)} + {safe_name(target)}")
    plt.axvline(R, linestyle="--", label=f"R = {R:.2f} fm")
    plt.title("Coulomb Barrier Potential")
    plt.xlabel("r (fm)")
    plt.ylabel("V(r) (MeV)")
    plt.grid(True)
    plt.legend()
    plt.show()

    return r, V, R, {"Zp": Zp, "Zt": Zt, "mp_amu": mp, "mt_amu": mt}

def plot_coulomb_barrier(*, projectile: Optional[Dict]=None, target: Optional[Dict]=None,
                         r0: float=1.3, r_max: float=20.0):
    return init_coulomb(projectile=projectile, target=target, r0=r0, r_max=r_max)

# ============================================================
# Reporting / main driver (uses session)
# ============================================================

def compute_reaction_properties(r0: float = 1.3, debug_barrier: bool = False):
    s = get_session()
    proj, targ, ej, rec, T_MK = s.projectile, s.target, s.ejectile, s.recoil, s.T_MK
    T_K = T_MK * 1.0e6

    headers = ["role", "isotope", "mass (amu)", "mass (MeV)", "mass excess (MeV)"]
    rows = [
        _row_to_display("projectile", proj),
        _row_to_display("target", targ),
        _row_to_display("ejectile", ej),
        _row_to_display("recoil", rec),
    ]
    print("\n=== Masses and Mass Excess ===")
    print(_format_table(rows, headers))

    Q = q_value(proj, targ, ej, rec)
    print("\n=== Reaction Q-value ===")
    print(f"Q = {Q:.3f} MeV")

    print("\n=== Coulomb Barrier ===")
    Vc = coulomb_barrier(projectile=proj, target=targ, r0=r0)
    if Vc is None:
        print("V_c: cannot compute (missing projectile/target or missing Z/A).")
    else:
        print(f"V_c (r0={r0:.1f} fm) = {Vc:.3f} MeV")

    print("\n=== Gamow Peak Energy ===")
    E0 = compute_E0_from_isotopes(proj, targ, T_MK)
    dE0 = None
    if E0 is None:
        print("E0: cannot compute (missing projectile/target or missing data).")
    else:
        print(f"E0 at T={T_MK:.3f} MK ({T_K:.3e} K) = {E0:.2f} keV")
        Z1, Z2 = proj["Z"], targ["Z"]
        mu_amu = (proj["A"] * targ["A"]) / (proj["A"] + targ["A"])
        dE0 = gamow_window_width(Z1, Z2, mu_amu, T_MK)
        print(f"ΔE0 (Gamow window width) = {dE0:.2f} keV")

    print("\n=== Gamow Energy ===")
    EG = gamow_energy_kev(proj, targ, debug=True)
    if EG is None:
        print("E_G: cannot compute (missing projectile/target data).")
    else:
        print(f"E_G = {EG:.3f} keV")

    # Level diagram (kept)
    try:
        E0_MeV = None if E0 is None else E0 / 1000.0
        dE0_MeV = None if dE0 is None else dE0 / 1000.0
        E_MeV = None if (Q is None or E0_MeV is None) else (Q + E0_MeV)

        def iso_label(iso):
            return "γ" if iso["IsoI"].lower() == "gamma" else f"{iso['IsoI']}-{iso['A']}"

        init_label = f"{iso_label(proj)} + {iso_label(targ)}"
        final_label = f"{iso_label(ej)} + {iso_label(rec)}"

        xL, xC, xR = -3.0, -0.5, 3.0
        y_init, y_final, y_top = 0.0, -3.0, 2.2

        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.text(xL, y_top + 0.9, "LEVEL DIAGRAMS",
                fontsize=14, fontweight="bold", ha="left")

        ax.hlines(y_init, xL, xC, linewidth=2, zorder=3)
        ax.plot([xC], [y_init], "o", ms=2, zorder=3)
        ax.text(xL + 0.4, y_init - 0.3, init_label,
                ha="left", va="center", fontsize=14)

        ax.hlines(y_final, xC, xR, linewidth=2, zorder=3)
        ax.text(xC + 0.6, y_final - 0.3, final_label,
                ha="left", va="center", fontsize=14)

        ax.annotate("", xy=(xC, y_final), xytext=(xC, y_init),
                    arrowprops=dict(arrowstyle="<->", lw=1.5))
        ax.annotate("", xy=(xC, y_top - 0.05), xytext=(xC, y_init),
                    arrowprops=dict(arrowstyle="<->", lw=1.5))

        ax.hlines(y_top, xL, xC, linewidth=1.2, linestyles="dashed", zorder=4)

        if E0_MeV is not None and dE0_MeV is not None and E0_MeV != 0:
            MeV_to_y = (y_top - y_init) / E0_MeV
            dy = 0.5 * dE0_MeV * MeV_to_y
            ax.fill_between([xC-0.2, xR-3.1], [y_top - dy, y_top - dy], [y_top + dy, y_top + dy],
                            color="grey", alpha=0.30, zorder=1)

        ax.annotate("", xy=(xR, y_top), xytext=(xR, y_final),
                    arrowprops=dict(arrowstyle="<->", lw=1.8))

        if E_MeV is not None:
            ax.text(xR + 0.2, (y_top + y_final) / 2,
                    rf"$E = {E_MeV:.3f}\ \mathrm{{MeV}}$",
                    va="center", ha="left", fontsize=12)

        if dE0_MeV is not None:
            ax.text(xC + 0.2, y_top - 0.05,
                    rf"$\Delta E_0 (shaded) = {dE0_MeV:.3f}\ \mathrm{{MeV}}$",
                    va="top", ha="left", fontsize=12)

        if E0_MeV is not None:
            ax.text(xC + 0.2, (y_init + y_top) / 2 - 0.1,
                    rf"$E_0 = {E0_MeV:.3f}\ \mathrm{{MeV}}$",
                    va="center", ha="left", fontsize=12)

        if Q is not None:
            ax.text(xC + 0.2, (y_init + y_final) / 2,
                    rf"$Q = {Q:.3f}\ \mathrm{{MeV}}$",
                    va="center", ha="left", fontsize=12)

        ax.set_xlim(xL - 0.3, xR + 1.2)
        ax.set_ylim(y_final - 0.5, y_top + 0.9)
        ax.axis("off")
        plt.show()

    except Exception as e:
        print(f"[level diagram skipped] {e}")

    return proj, targ, ej, rec, T_MK

# ============================================================
# Reduced mass helpers & Gamow envelope parts
# ============================================================

def reduced_mass_amu(projectile=None, target=None) -> float:
    projectile, target = _ensure_PT_from_session(projectile, target)
    if str(projectile.get("IsoI","")).lower() == "gamma" or str(target.get("IsoI","")).lower() == "gamma":
        raise ValueError("Non-resonant σ requires two massive particles (no gamma).")
    m1 = mass_amu(projectile)
    m2 = mass_amu(target)
    if m1 is None or m2 is None:
        raise ValueError("mass_amu(...) returned None. Ensure A and D_use exist for both isotopes.")
    return (m1 * m2) / (m1 + m2)

def non_resonant_sigma(E_keV: np.ndarray, mu_amu: float, Z1: int, Z2: int) -> np.ndarray:
    two_pi_eta = 31.29 * Z1 * Z2 * np.sqrt(mu_amu / E_keV)
    with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
        return np.exp(-two_pi_eta)

def exp_factor(E_keV: np.ndarray, T_K: float) -> np.ndarray:
    with np.errstate(over='ignore', under='ignore'):
        return np.exp(-E_keV / (k_keV_per_K * T_K))

def _to_iso_dict(x, role: str):
    if x is None:
        return None
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        return _resolve_isotope(x, role)
    raise TypeError(f"Expected isotope string or dict for {role}, got {type(x)}.")

def plot_non_resonant_sigma_exp(isotope1=None, isotope2=None, T_MK=None,
                                E_min_keV: float=1.0, E_max_keV: float=1e5,
                                npts: int=100000, P: float=1e4,
                                xlim=None, ylim=None):
    if isotope1 is None or isotope2 is None or T_MK is None:
        s = get_session()
        isotope1 = s.projectile if isotope1 is None else isotope1
        isotope2 = s.target     if isotope2 is None else isotope2
        T_MK     = s.T_MK       if T_MK is None else T_MK

    iso1 = _to_iso_dict(isotope1, "projectile")
    iso2 = _to_iso_dict(isotope2, "target")

    Z1 = iso1.get("Z"); Z2 = iso2.get("Z")
    if Z1 is None or Z2 is None:
        raise ValueError("Missing Z for one of the isotopes.")

    mu_amu = reduced_mass_amu(iso1, iso2)
    T_K = float(T_MK) * 1e6

    E_keV = np.logspace(np.log10(E_min_keV), np.log10(E_max_keV), npts)
    sigma    = non_resonant_sigma(E_keV, mu_amu, Z1, Z2)
    y_exp    = exp_factor(E_keV, T_K)
    envelope = y_exp * sigma

    P = float(P)
    if P <= 0:
        raise ValueError("P must be positive.")
    sigma_scaled    = sigma * P
    y_exp_scaled    = y_exp * P
    envelope_scaled = envelope * P

    def tag(iso):
        return "γ" if str(iso.get("IsoI","")).lower()=="gamma" else f"{iso['IsoI']}-{iso['A']}"
    title_pair = f"{tag(iso1)} + {tag(iso2)}"

    plt.figure(figsize=(9,6))
    plt.plot(E_keV, sigma_scaled, label=rf"$e^{{-2\pi \eta}}\times P$", linestyle='-.')
    plt.xlabel("Energy (keV)")
    plt.ylabel("Arbitrary Units (scaled by P)")
    if xlim: plt.xlim(xlim)
    if ylim: plt.ylim(ylim)
    plt.title(f"Non-Resonant Charged-Particle Reaction\n{title_pair}")
    plt.grid(True, which="both", linestyle="--")
    plt.legend()
    plt.show()

    return (E_keV, {
        "sigma": sigma, "exp": y_exp, "envelope": envelope,
        "sigma_scaled": sigma_scaled, "exp_scaled": y_exp_scaled, "envelope_scaled": envelope_scaled,
        "mu_amu": mu_amu, "Z1": Z1, "Z2": Z2, "T_MK": T_MK, "P": P,
    })

def plot_factorP_gamow_integrand(isotope1=None, isotope2=None, T_MK=None,
                                 E_min_keV: float=1.0, E_max_keV: float=1e5,
                                 npts: int=100000, P: float=1e4,
                                 xlim=None, ylim=None):
    if isotope1 is None or isotope2 is None or T_MK is None:
        s = get_session()
        isotope1 = s.projectile if isotope1 is None else isotope1
        isotope2 = s.target     if isotope2 is None else isotope2
        T_MK     = s.T_MK       if T_MK is None else T_MK

    iso1 = _to_iso_dict(isotope1, "projectile")
    iso2 = _to_iso_dict(isotope2, "target")

    T_K = float(T_MK) * 1e6
    kT_keV = k_keV_per_K * T_K
    Eg_keV = gamow_energy_kev(iso1, iso2)

    E_keV = np.logspace(np.log10(max(E_min_keV, 1e-12)), np.log10(E_max_keV), npts)

    with np.errstate(divide='ignore', invalid='ignore', over='ignore', under='ignore'):
        prefactor = 2.0 * np.sqrt(E_keV / (np.pi * (kT_keV ** 3)))
        expo = np.exp(-(E_keV / kT_keV) - np.sqrt(Eg_keV*1000 / E_keV))
        y = float(P) * prefactor * expo

    Z1, Z2 = iso1["Z"], iso2["Z"]
    A1, A2 = iso1["A"], iso2["A"]
    mu_amu = (A1 * A2) / (A1 + A2)
    dE0_keV = gamow_window_width(Z1, Z2, mu_amu, T_MK)
    E0_keV  = compute_E0_from_isotopes(iso1, iso2, T_MK)

    dE0_txt = "N/A" if dE0_keV is None else f"{dE0_keV:.2f}"
    E0_txt  = "N/A" if E0_keV  is None else f"{E0_keV:.2f}"
    label = f"E0 at T={T_MK:.3f} MK, E0 = {E0_txt} keV\nΔE0 (Gamow window width) = {dE0_txt} keV"

    def tag(iso):
        return "γ" if str(iso.get("IsoI","")).lower()=="gamma" else f"{iso['IsoI']}-{iso['A']}"
    title_pair = f"{tag(iso1)} + {tag(iso2)}"

    plt.figure(figsize=(9,6))
    plt.plot(E_keV, y, label=label)
    plt.xlabel("Energy (keV)")
    plt.ylabel("Arbitrary Units (scaled by P)")
    if xlim: plt.xlim(xlim)
    if ylim: plt.ylim(ylim)
    plt.title(f"Scaled Gamow Integrand\n{title_pair}")
    plt.grid(True, which="both", linestyle="--")
    plt.legend()
    plt.show()

    return (E_keV, {"y": y, "prefactor": prefactor, "exp": expo, "kT_keV": kT_keV, "Eg_keV": Eg_keV})

def plot_probability(isotope1=None, isotope2=None, T_MK=None,
                     E_min_keV: float=1.0, E_max_keV: float=1e4,
                     npts: int=100000, P: float=1e8, S: float=1e23,
                     xlim=None, ylim=None, logy: bool=False,
                     emin_eps: float=1e-12):
    """
    Same physics as before.
    Visual fix:
      - Default x-axis starts at 0.
      - If user passes xlim/ylim, they ALWAYS override (even with patched plt.show()).
    """
    # Defaults from session if not supplied
    if isotope1 is None or isotope2 is None or T_MK is None:
        s = get_session()
        isotope1 = s.projectile if isotope1 is None else isotope1
        isotope2 = s.target     if isotope2 is None else isotope2
        T_MK     = s.T_MK       if T_MK is None else T_MK

    iso1 = _to_iso_dict(isotope1, "projectile")
    iso2 = _to_iso_dict(isotope2, "target")

    # Inputs & units
    Z1, Z2 = iso1.get("Z"), iso2.get("Z")
    if Z1 is None or Z2 is None:
        raise ValueError("Missing Z for one of the isotopes.")
    mu_amu = reduced_mass_amu(iso1, iso2)  # for σ (amu)
    T_K    = float(T_MK) * 1e6
    kT_keV = k_keV_per_K * T_K             # keV
    Eg_keV = gamow_energy_kev(iso1, iso2)  # keV

    # ---- Energy grid (keV), numerically safe ----
    E_min_eff = max(float(E_min_keV), float(emin_eps))
    E_max_eff = float(E_max_keV)
    if not np.isfinite(E_min_eff) or not np.isfinite(E_max_eff):
        raise ValueError("E_min_keV and E_max_keV must be finite.")
    if E_max_eff <= E_min_eff:
        raise ValueError(f"E_max_keV must be > E_min_keV (got {E_max_keV} <= {E_min_keV}).")

    # Use log spacing; E>0 guaranteed
    E_keV = np.logspace(np.log10(E_min_eff), np.log10(E_max_eff), int(npts))

    # 1) Maxwell–Boltzmann
    y_mb = maxwell_boltz(E_keV, T_K)

    # 2) σ(E) ~ exp(-2π η)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore', under='ignore'):
        two_pi_eta   = 31.29 * Z1 * Z2 * np.sqrt(mu_amu / E_keV)
        sigma        = np.exp(-two_pi_eta)
        sigma_scaled = float(P) * sigma

    # 3) Scaled MB×Gamow integrand
    with np.errstate(divide='ignore', invalid='ignore', over='ignore', under='ignore'):
        pref = 2.0 * np.sqrt(E_keV / (np.pi * (kT_keV ** 3)))
        expo = np.exp(-(E_keV / kT_keV) - np.sqrt(Eg_keV*1000.0 / E_keV))
        integrand_scaled = float(S) * pref * expo

    # ---- Annotation values ----
    A1, A2   = iso1["A"], iso2["A"]
    mu_Aonly = (A1 * A2) / (A1 + A2)
    dE0_keV  = gamow_window_width(Z1, Z2, mu_Aonly, T_MK)
    E0_keV   = compute_E0_from_isotopes(iso1, iso2, T_MK)
    dE0_txt  = "N/A" if dE0_keV is None else f"{dE0_keV:.2f}"
    E0_txt   = "N/A" if E0_keV  is None else f"{E0_keV:.2f}"
    ann_text = f"E0 = {E0_txt} keV\nΔE0 (Gamow window width) = {dE0_txt} keV"

    def tag(iso):
        return "γ" if str(iso.get("IsoI","")).lower()=="gamma" else f"{iso['IsoI']}-{iso['A']}"
    title_pair = f"{tag(iso1)} + {tag(iso2)}"

    def _mask_nonpositive(y):
        if not logy:
            return y
        y = np.asarray(y)
        return np.where(y > 0, y, np.nan)

    y_mb_plot         = _mask_nonpositive(y_mb)
    sigma_scaled_plot = _mask_nonpositive(sigma_scaled)
    integrand_plot    = _mask_nonpositive(integrand_scaled)

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(E_keV, y_mb_plot,             label="Maxwell-Boltzmann Distribution")
    ax.plot(E_keV, sigma_scaled_plot,     label=f"Coulomb Barrier Penetrability × P (P={P:g})", linestyle='--')
    ax.plot(E_keV, integrand_plot,        label=f"Gamow Curve × S (S={S:g})", linestyle='-.')

    # ---- Annotate peak ----
    x_pk = y_pk = None
    try:
        i_peak = int(np.nanargmax(integrand_scaled))
        x_pk   = float(E_keV[i_peak])
        y_pk   = float(integrand_scaled[i_peak])
        ax.scatter([x_pk], [y_pk], s=22)

        y_off = (y_pk * 1.5) if (logy and y_pk > 0) else (y_pk * 1.1 if y_pk > 0 else y_pk + 1.0)
        x_off = x_pk * 0.8
        ax.annotate(
            ann_text, xy=(x_pk, y_pk), xytext=(x_off, y_off),
            arrowprops=dict(arrowstyle="->", lw=1.2),
            ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85), fontsize=9
        )
    except Exception:
        pass

    if logy:
        ax.set_yscale("log")

    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Relative Probability")
    ax.set_title(f"The fusion probability\n{title_pair} at T={T_MK} MK")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend()
    fig.tight_layout()

    # -------------------------------
    # AXIS POLICY (this is the fix)
    # -------------------------------
    # Default: start x-axis at 0 visually (even though data starts at emin_eps)
    if xlim is None:
        ax.set_xlim(0.0, float(E_max_eff))
    else:
        ax.set_xlim(xlim)
        ax.set_autoscalex_on(False)      # stop any autoscale from changing it
        ax._user_set_xlim = True         # if you still use your patched show, mark it

    if ylim is not None:
        ax.set_ylim(ylim)
        ax.set_autoscaley_on(False)
        ax._user_set_ylim = True

    # IMPORTANT: bypass patched plt.show if it exists
    if "_ORIGINAL_PLT_SHOW" in globals():
        _ORIGINAL_PLT_SHOW()
    else:
        plt.show()

    return (
        E_keV,
        {
            "y_mb": y_mb,
            "y_int": integrand_scaled,
            "y_exp_scaled": sigma_scaled,
            "kT_keV": kT_keV,
            "Eg_keV": Eg_keV,
            "T_MK": T_MK,
            "P": float(P), "S": float(S),
            "E0_keV": E0_keV, "dE0_keV": dE0_keV,
            "integrand_peak_E_keV": x_pk,
            "integrand_peak_y": y_pk,
            "emin_effective_keV": E_min_eff,
        }
    )


# ============================================================
# compute_exp_info (your function, kept and cleaned)
# ============================================================

def compute_exp_info():
    """
    Interactive E_cm from lab energy, with tabular printout and an illustration diagram.
    - Asks for: E_lab (MeV), ejectile Ex (MeV), recoil Ex (MeV)
    - Uses current session isotopes (projectile, target, ejectile, recoil)
    - Uses mass_amu(...) and q_value(...) already in your codebase

    Prints tables and shows a level diagram.
    Returns a dict of results (in MeV).
    """
    import math
    import matplotlib.pyplot as plt

    def _fmt(x, nd=6):
        return f"{x:.{nd}f}"
    def _safe(x, nd=6, na="N/A"):
        return na if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else _fmt(x, nd)

    def _tag(iso):
        if iso is None: return "N/A"
        return "γ" if str(iso.get("IsoI","")).lower()=="gamma" else f"{iso.get('IsoI','?')}-{iso.get('A','?')}"

    s = get_session()
    proj, targ, ej, rec = s.projectile, s.target, s.ejectile, s.recoil

    mp = mass_amu(proj)
    mt = mass_amu(targ)
    if mp is None or mt is None:
        raise ValueError("Missing mass_amu(projectile/target). Ensure A and D_use are available.")

    def _ask_float(prompt, default=0.0):
        txt = input(prompt).strip()
        return float(txt) if txt else float(default)

    print("Enter energies in MeV (press Enter for 0):")
    E_lab  = _ask_float("  E_lab (MeV): ", 0.0)
    Ex_ej  = _ask_float("  Ejectile excitation Ex_ej (MeV): ", 0.0)
    Ex_rec = _ask_float("  Recoil   excitation Ex_rec (MeV): ", 0.0)

    E_cm = E_lab * (mt / (mp + mt))

    Q = q_value(proj, targ, ej, rec)
    Ex_sum = Ex_ej + Ex_rec
    Q_eff = (Q if Q is not None else 0.0) - Ex_sum

    E_avail_cm = E_cm + Q_eff

    E_thr_lab = None
    if Q_eff < 0:
        E_thr_lab = -Q_eff * (mp + mt) / mt

    chan_headers = ["Projectile", "Target", "Ejectile", "Recoil"]
    chan_rows = [[_tag(proj), _tag(targ), _tag(ej), _tag(rec)]]

    mass_headers = ["m_p (amu)", "m_t (amu)"]
    mass_rows    = [[_safe(mp, 6), _safe(mt, 6)]]

    energy_headers = ["Quantity", "Value", "Units", "Note"]
    energy_rows = [
        ["E_lab",          _fmt(E_lab, 8),        "MeV", "input"],
        ["E_cm",           _fmt(E_cm, 8),         "MeV", "E_lab * m_t / (m_p + m_t)"],
        ["Q (g.s.)",       _safe(Q, 8),           "MeV", "from masses (D_use)"],
        ["Ex_ejectile",    _fmt(Ex_ej, 8),        "MeV", "input"],
        ["Ex_recoil",      _fmt(Ex_rec, 8),       "MeV", "input"],
        ["Q_eff",          _fmt(Q_eff, 8),        "MeV", "Q - (Ex_ejectile + Ex_recoil)"],
        ["E_avail^cm",     _fmt(E_avail_cm, 8),   "MeV", "E_cm + Q_eff"],
    ]
    if E_thr_lab is not None:
        energy_rows.append(["E_thr (lab)", _fmt(E_thr_lab, 8), "MeV", "threshold lab energy (Q_eff<0)"])

    print("\n=== Reaction channel ===")
    print(_format_table(chan_rows, chan_headers))
    print("\n=== Masses ===")
    print(_format_table(mass_rows, mass_headers))
    print("\n=== Energetics ===")
    print(_format_table(energy_rows, energy_headers))

    # diagram
    xL, xC, xR = -3.0, 0.0, 3.2
    y_final, y_init, y_top = -2.0, 0.0, 2.2

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    fig.patch.set_facecolor("#d9d9d9")
    ax.set_facecolor("#d9d9d9")

    ax.hlines(y_init, xL, -0.6, color="k", lw=2)
    ax.text(xL + 0.2, y_init - 0.25, f"{_tag(proj)}  +  {_tag(targ)}", ha="left", va="top", fontsize=12)

    ax.hlines(y_final, -0.6, xR, color="k", lw=2)
    ax.text(-0.4, y_final - 0.25, f"{_tag(ej)}  +  {_tag(rec)}", ha="left", va="top", fontsize=12)

    ax.annotate("", xy=(xC-0.5, y_init),  xytext=(xC-0.5, y_final), arrowprops=dict(arrowstyle="<->", lw=1.6))
    ax.annotate("", xy=(xC-0.5, y_top),   xytext=(xC-0.5, y_init),  arrowprops=dict(arrowstyle="<->", lw=1.6))
    ax.hlines(y_top, xC-0.5, xR, color="k", lw=1.4, linestyles="dashed")

    ax.text(xC, (y_final + y_init) / 2.0, f"Q   =  {_safe(Q, 3)}   MeV",
            ha="left", va="center", fontsize=12)
    ax.text(xC, (y_init + y_top) / 2.0,  f"E_cm =  {_fmt(E_cm, 3)}   MeV",
            ha="left", va="center", fontsize=12)

    ax.set_xlim(xL - 0.4, xR + 0.6)
    ax.set_ylim(y_final - 0.6, y_top + 0.6)
    ax.axis("off")
    ax.set_title("Reaction Energetics Diagram", fontsize=13, weight="bold", pad=10)
    plt.show()

    return {
        "E_lab_MeV": E_lab,
        "E_cm_MeV": E_cm,
        "Ex_ejectile_MeV": Ex_ej,
        "Ex_recoil_MeV": Ex_rec,
        "Q_ground_MeV": Q,
        "Q_eff_MeV": Q_eff,
        "E_avail_cm_MeV": E_avail_cm,
        "E_thr_lab_MeV": E_thr_lab,
        "m_p_amu": mp,
        "m_t_amu": mt,
        "projectile": proj, "target": targ, "ejectile": ej, "recoil": rec,
    }

# ============================================================
# Kinematics (your original plot_kinematic kept)
# + movie helpers (new)
# ============================================================

def plot_kinematic(
    debug: bool = True,
    save_path: str = "data.txt",
    theta_start: int = 0,
    theta_stop: int = 180,
):
    s = get_session()
    proj, targ, ej, rec = s.projectile, s.target, s.ejectile, s.recoil

    m_p_amu = mass_amu(proj)
    m_t_amu = mass_amu(targ)
    m_e_amu = mass_amu(ej)
    m_r_amu = mass_amu(rec)
    if None in (m_p_amu, m_t_amu, m_e_amu, m_r_amu):
        raise ValueError("Missing mass_amu for one or more isotopes (need A and D_use).")

    def _ask_float(prompt, default=0.0):
        t = input(prompt).strip()
        return float(t) if t else float(default)

    print("Enter energies in MeV (press Enter for 0):")
    E_lab  = _ask_float("  E_lab (MeV): ", 0.0)
    Ex_ej  = _ask_float("  Ejectile excitation Ex_ej (MeV): ", 0.0)
    Ex_rec = _ask_float("  Recoil   excitation Ex_rec (MeV): ", 0.0)

    Q = q_value(proj, targ, ej, rec)
    Q_eff = (Q if Q is not None else 0.0) - (Ex_ej + Ex_rec)

    E_cm = E_lab * (m_t_amu / (m_p_amu + m_t_amu))
    E_avail_cm = E_cm + Q_eff

    if debug:
        def _tag(iso):
            return "γ" if str(iso.get("IsoI","")).lower()=="gamma" else f"{iso.get('IsoI','?')}-{iso.get('A','?')}"
        print("\n[debug] Channel:", _tag(proj), "+", _tag(targ), "→", _tag(ej), "+", _tag(rec))
        print(f"[debug] E_lab (MeV) = {E_lab:.6f}")
        print(f"[debug] Q (MeV)     = {'N/A' if Q is None else f'{Q:.6f}'}")
        print(f"[debug] m_p_amu={m_p_amu:.6f}, m_t_amu={m_t_amu:.6f}, m_e_amu={m_e_amu:.6f}, m_r_amu={m_r_amu:.6f}")

    mu_er_amu = (m_e_amu * m_r_amu) / (m_e_amu + m_r_amu) if (m_e_amu + m_r_amu) != 0 else 0.0

    arg_aa = 2.0 * mu_er_amu * E_avail_cm
    if arg_aa <= 0:
        if debug:
            print(f"[warning] Channel closed: E_avail_cm={E_avail_cm:.6f} MeV → below threshold")
        aa = float("nan")
    else:
        aa = math.sqrt(arg_aa)

    m_p, m_t, m_e, m_r = m_p_amu, m_t_amu, m_e_amu, m_r_amu

    arg_bb = 2.0 * m_p * E_lab
    bb = math.sqrt(arg_bb) * (m_e / (m_p + m_t)) if (m_p + m_t) != 0 else float('nan')
    cc = aa * (m_e / m_r) if m_r != 0 else float('nan')

    r   = (bb / aa) if (aa != 0 and math.isfinite(aa)) else float('nan')
    rp  = (bb / cc) if (cc != 0 and math.isfinite(cc)) else float('nan')
    rpp = (aa / cc) if (cc != 0 and math.isfinite(cc)) else float('nan')

    def _f(x):
        return "nan" if (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else f"{x:.6g}"
    print("\n=== Values ===")
    print(f"aa = {_f(aa)}")
    print(f"bb = {_f(bb)}")
    print(f"cc = {_f(cc)}")
    print(f"bb/aa = {_f(r)}")
    print(f"bb/cc = {_f(rp)}")
    print(f"aa/cc = {_f(rpp)}")

    THETA = np.arange(theta_start, theta_stop + 1, 1, dtype=float)
    th_rad = np.radians(THETA)
    s_th, c_th = np.sin(th_rad), np.cos(th_rad)

    with np.errstate(divide='ignore', invalid='ignore'):
        den3 = r  + c_th
        den4 = rp - c_th
        A3 = np.degrees(np.arctan(s_th / den3))
        A4 = np.degrees(np.arctan(s_th / den4))

    def _excel_map(arr_deg):
        arr = np.asarray(arr_deg, dtype=float)
        return arr - 180.0 * (-1.0 + np.sign(arr)) / 2.0

    A3_lab = _excel_map(A3)
    A4_lab = _excel_map(A4)

    sA3 = np.sin(np.radians(A3))
    sA4 = np.sin(np.radians(A4))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        ratio3 = np.divide(s_th, sA3, out=np.full_like(s_th, np.nan), where=np.abs(sA3) > 0)
        ratio4 = np.divide(s_th, sA4, out=np.full_like(s_th, np.nan), where=np.abs(sA4) > 0)
        E3 = (aa * ratio3)**2 / (2.0 * m_e)
        E4 = (aa * ratio4)**2 / (2.0 * m_r)

    out = np.column_stack([THETA, A3, A4, A3_lab, A4_lab, E3, E4])
    header = "theta_deg\tA3_deg\tA4_deg\tA3_lab_deg\tA4_lab_deg\tE3_MeV\tE4_MeV"
    np.savetxt(save_path, out, fmt="%.6f", delimiter="\t", header=header, comments="")
    print(f"\nSaved angles and energies to: {save_path}")

    title_txt = f"Kinematic curves of {safe_name(proj)}({safe_name(targ)},{safe_name(ej)}){safe_name(rec)} reaction"

    mask1 = np.isfinite(A3_lab) & np.isfinite(E3)
    mask2 = np.isfinite(A4_lab) & np.isfinite(E4)

    plt.figure(figsize=(9, 6))
   
    plt.plot(A3_lab[mask1], E3[mask1], label="Ejectile: E3 vs A3_lab")
    plt.plot(A4_lab[mask2], E4[mask2], label="Recoil: E4 vs A4_lab")
    plt.xlabel("Angle (deg)")
    plt.ylabel("Energy (MeV)")
    plt.title(title_txt)
    plt.grid(True, which="both", linestyle="--")
    plt.legend()
    plt.tight_layout()
    plt.show()

    mask3a = np.isfinite(THETA) & np.isfinite(E3)
    mask3b = np.isfinite(THETA) & np.isfinite(E4)

    plt.figure(figsize=(8, 5))
    plt.plot(THETA[mask3a], E3[mask3a], label="Ejectile (E3)")
    plt.plot(THETA[mask3b], E4[mask3b], label="Recoil (E4)")
    plt.xlabel("θ (deg)")
    plt.ylabel("Energy (MeV)")
    plt.title(title_txt)
    plt.grid(True, which="both", linestyle="--")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return {
        "E_lab_MeV": E_lab, "Q_MeV": Q, "Q_eff_MeV": Q_eff,
        "aa_MeV": aa, "bb_MeV": bb, "cc_MeV": cc,
        "bb_over_aa": r, "bb_over_cc": rp, "aa_over_cc": rpp,
        "theta_deg": THETA,
        "A3_deg": A3, "A4_deg": A4,
        "A3_lab_deg": A3_lab, "A4_lab_deg": A4_lab,
        "E3_MeV": E3, "E4_MeV": E4,
        "saved_to": save_path,
    }
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

def make_kinematic_movie(
    E_min=0.0,
    E_max=100.0,
    E_step=1.0,
    Ex_ej=0.0,
    Ex_rec=0.0,
    theta_start=0,
    theta_stop=180,
    fps=15,
    out_path="kinematics.mp4",
    debug=False,
):
    """
    Movie version of plot_kinematic().
    Uses the SAME math, no fixed y-limits (Option A).
    Each frame autoscale exactly like the original plots.
    """

    # ------------------------------------------------------------------
    # Session & masses (unchanged)
    # ------------------------------------------------------------------
    s = get_session()
    proj, targ, ej, rec = s.projectile, s.target, s.ejectile, s.recoil

    m_p_amu = mass_amu(proj)
    m_t_amu = mass_amu(targ)
    m_e_amu = mass_amu(ej)
    m_r_amu = mass_amu(rec)
    if None in (m_p_amu, m_t_amu, m_e_amu, m_r_amu):
        raise ValueError("Missing mass_amu for one or more isotopes.")

    Q = q_value(proj, targ, ej, rec)
    Q_eff = (Q if Q is not None else 0.0) - (Ex_ej + Ex_rec)

    # ------------------------------------------------------------------
    # Theta grid (unchanged)
    # ------------------------------------------------------------------
    THETA = np.arange(theta_start, theta_stop + 1, 1, dtype=float)
    th_rad = np.radians(THETA)
    s_th, c_th = np.sin(th_rad), np.cos(th_rad)

    def _excel_map(arr_deg):
        arr = np.asarray(arr_deg, dtype=float)
        return arr - 180.0 * (-1.0 + np.sign(arr)) / 2.0

    # ------------------------------------------------------------------
    # Core physics: IDENTICAL math to plot_kinematic()
    # ------------------------------------------------------------------
    def compute_curves(E_lab):
        E_cm = E_lab * (m_t_amu / (m_p_amu + m_t_amu))
        E_avail_cm = E_cm + Q_eff

        mu_er_amu = (m_e_amu * m_r_amu) / (m_e_amu + m_r_amu) \
            if (m_e_amu + m_r_amu) != 0 else 0.0

        arg_aa = 2.0 * mu_er_amu * E_avail_cm
        if arg_aa <= 0:
            aa = float("nan")
        else:
            aa = math.sqrt(arg_aa)

        arg_bb = 2.0 * m_p_amu * E_lab
        bb = math.sqrt(arg_bb) * (m_e_amu / (m_p_amu + m_t_amu)) \
            if (m_p_amu + m_t_amu) != 0 else float("nan")

        cc = aa * (m_e_amu / m_r_amu) if m_r_amu != 0 else float("nan")

        r  = (bb / aa) if (aa != 0 and math.isfinite(aa)) else float("nan")
        rp = (bb / cc) if (cc != 0 and math.isfinite(cc)) else float("nan")

        with np.errstate(divide="ignore", invalid="ignore"):
            den3 = r  + c_th
            den4 = rp - c_th
            A3 = np.degrees(np.arctan(s_th / den3))
            A4 = np.degrees(np.arctan(s_th / den4))

        A3_lab = _excel_map(A3)
        A4_lab = _excel_map(A4)

        sA3 = np.sin(np.radians(A3))
        sA4 = np.sin(np.radians(A4))

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ratio3 = np.divide(s_th, sA3, out=np.full_like(s_th, np.nan),
                               where=np.abs(sA3) > 0)
            ratio4 = np.divide(s_th, sA4, out=np.full_like(s_th, np.nan),
                               where=np.abs(sA4) > 0)
            E3 = (aa * ratio3) ** 2 / (2.0 * m_e_amu)
            E4 = (aa * ratio4) ** 2 / (2.0 * m_r_amu)

        return A3_lab, A4_lab, E3, E4

    energies = np.arange(E_min, E_max + 1e-12, E_step)

    rxn_txt = (
        f"{safe_name(proj)}({safe_name(targ)},"
        f"{safe_name(ej)}){safe_name(rec)}"
    )

    # ------------------------------------------------------------------
    # Figure setup: two panels, one centered title
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 6))
    fig.subplots_adjust(top=0.6)
    (l1a,) = ax1.plot([], [], label="Ejectile: E3 vs A3_lab")
    (l1b,) = ax1.plot([], [], label="Recoil: E4 vs A4_lab")
    ax1.set_xlabel("Angle (deg)")
    ax1.set_ylabel("Energy (MeV)")
    ax1.grid(True, which="both", linestyle="--")
    ax1.legend()

    (l2a,) = ax2.plot([], [], label="Ejectile (E3)")
    (l2b,) = ax2.plot([], [], label="Recoil (E4)")
    ax2.set_xlabel("θ (deg)")
    ax2.set_ylabel("Energy (MeV)")
    ax2.grid(True, which="both", linestyle="--")
    ax2.legend()
    ax2.set_xlim(theta_start, theta_stop)

    # ------------------------------------------------------------------
    # Animation callbacks
    # ------------------------------------------------------------------
    def init():
        l1a.set_data([], [])
        l1b.set_data([], [])
        l2a.set_data([], [])
        l2b.set_data([], [])
        fig.suptitle("")
        return l1a, l1b, l2a, l2b

    def update(i):
        E_lab = energies[i]
        A3_lab, A4_lab, E3, E4 = compute_curves(E_lab)

        m1 = np.isfinite(A3_lab) & np.isfinite(E3)
        m2 = np.isfinite(A4_lab) & np.isfinite(E4)

        l1a.set_data(A3_lab[m1], E3[m1])
        l1b.set_data(A4_lab[m2], E4[m2])

        m3 = np.isfinite(THETA) & np.isfinite(E3)
        m4 = np.isfinite(THETA) & np.isfinite(E4)

        l2a.set_data(THETA[m3], E3[m3])
        l2b.set_data(THETA[m4], E4[m4])

        # Autoscale EVERY frame (matches original behavior)
        ax1.relim()
        ax1.autoscale_view()

        ax2.relim()
        ax2.autoscale_view(scalex=False, scaley=True)

        fig.suptitle(
            f"Kinematic curves: {rxn_txt}  |  E_lab = {E_lab:.1f} MeV",
            y=0.98
        )
        return l1a, l1b, l2a, l2b

    anim = FuncAnimation(
        fig, update, frames=len(energies),
        init_func=init, blit=False
    )

    # ------------------------------------------------------------------
    # Save movie
    # ------------------------------------------------------------------
    try:
        if out_path.lower().endswith(".gif"):
            anim.save(out_path, writer=PillowWriter(fps=fps))
        else:
            anim.save(out_path, writer=FFMpegWriter(fps=fps, bitrate=1800))
    except Exception as e:
        gif = out_path.rsplit(".", 1)[0] + ".gif"
        print(f"[warning] MP4 failed ({e}), saving GIF → {gif}")
        anim.save(gif, writer=PillowWriter(fps=fps))

    plt.close(fig)
    print(f"Saved movie to: {out_path}")
    return out_path

# ============================================================
# Compatibility: if your main calls plot_gamow_peak_formula
# ============================================================

def plot_gamow_peak_formula(*args, **kwargs):
    return plot_maxwell_boltz(*args, **kwargs)

# ============================================================
# Convenience: simple CLI demo (optional)
# ============================================================

if __name__ == "__main__":
    init_session()
    compute_reaction_properties()
    try:
        plot_coulomb_barrier()
    except Exception as e:
        print(f"[coulomb plot skipped] {e}")
    try:
        plot_gamow_peak_formula()
    except Exception as e:
        print(f"[gamow-plot skipped] {e}")
