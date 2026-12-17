"""Technology profile definitions, validation, and Alpha-Power Law delay scaling."""

from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Union
import warnings

import numpy as np

TECH_PROFILES_DIR = Path(__file__).resolve().parent / "tech_profiles"
PRESETS_FILE = TECH_PROFILES_DIR / "presets.json"
DEFAULT_PROFILE = "ptm_45nm_hp"


class ResolvedEnvironment(NamedTuple):
    """Resolved profile and operating point shared by simulator entry points."""

    profile: Optional["TechProfile"]
    temperature: Optional[float]
    vdd: Optional[float]


def resolve_environment(
    profile: Optional[Union[str, Path, "TechProfile"]] = None,
    temperature: Optional[float] = None,
    vdd: Optional[float] = None,
    **overrides: Optional[float],
) -> ResolvedEnvironment:
    """Resolve explicit settings through a node profile, or preserve vanilla mode."""
    if profile is None and temperature is None and vdd is None and not any(
        value is not None for value in overrides.values()
    ):
        return ResolvedEnvironment(None, None, None)

    resolved_profile = (
        load_tech_profile(DEFAULT_PROFILE)
        if profile is None
        else profile if isinstance(profile, TechProfile) else load_tech_profile(profile)
    )
    active_overrides = {
        name: value for name, value in overrides.items()
        if value is not None and hasattr(resolved_profile, name)
    }
    if active_overrides:
        resolved_profile = replace(resolved_profile, **active_overrides)
    effective_temperature = (
        resolved_profile.T_nom_C if temperature is None else float(temperature)
    )
    effective_vdd = resolved_profile.V_nom if vdd is None else float(vdd)
    resolved_profile.validate_operating_point(effective_temperature, effective_vdd)
    return ResolvedEnvironment(resolved_profile, effective_temperature, effective_vdd)


@dataclass(frozen=True)
class TechProfile:
    """Technology-specific Alpha-Power Law parameters extracted from SPICE/PDK."""

    name: str
    source: str
    architecture: str
    T_nom_C: float
    V_nom: float
    T_min_C: float
    T_max_C: float
    vdd_min: float
    vdd_max: float
    V_th0: float
    k_T: float
    m: float
    alpha: float
    rmse_pct: float = 0.0
    max_rel_err_pct: float = 0.0
    vth_clip_sigma: float = 3.0
    vth_floor_abs_V: float = 0.1
    vth_floor_frac: float = 0.3
    overdrive_margin_V: float = 0.15
    window_tol_below_frac: float = 0.05
    window_tol_above_frac: float = 0.10
    vth_sigma: float = 0.0
    kT_sigma: float = 0.0
    path_delay_ratio: Optional[float] = None
    grid: Optional[Dict[str, Any]] = None
    fit_window_v: Optional[List[float]] = None
    fit_rmse_window_pct: Optional[float] = None
    fit_max_window_pct: Optional[float] = None
    fit_rmse_dense_pct: Optional[float] = None
    kT_source: Optional[str] = None
    alpha_nmos: Optional[float] = None
    alpha_pmos: Optional[float] = None
    bounds_hit: List[str] = field(default_factory=list)
    temperature_inversion: Optional[int] = None
    extraction_version: Optional[int] = None
    V_th0_dc: Optional[float] = None
    usable: bool = True
    unusable_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.kT_sigma) or self.kT_sigma < 0.0:
            raise ValueError(
                f"kT_sigma must be finite and non-negative for profile '{self.name}'."
            )
        if self.path_delay_ratio is not None and (
            not math.isfinite(self.path_delay_ratio) or self.path_delay_ratio <= 0.0
        ):
            raise ValueError(
                f"path_delay_ratio must be finite and positive for profile '{self.name}'."
            )

    def resolved_path_delay_ratio(self) -> float:
        """Return D/sigma_w: explicit path_delay_ratio or Pelgrom-implied 1/(sqrt(2)*sigma_rel)."""
        if self.path_delay_ratio is not None:
            return float(self.path_delay_ratio)
        if self.vth_sigma > 0.0:
            overdrive_nom = self.V_nom - self.V_th0
            if overdrive_nom <= 0.0:
                raise ValueError(
                    f"Nominal VDD {self.V_nom}V must exceed V_th0={self.V_th0:.3f}V "
                    f"for profile '{self.name}'."
                )
            sigma_rel = self.alpha * self.vth_sigma / overdrive_nom
            return float(1.0 / (math.sqrt(2.0) * sigma_rel))
        if self.kT_sigma > 0.0:
            raise ValueError(
                f"kT_sigma > 0 requires either vth_sigma > 0 or explicit path_delay_ratio "
                f"on profile '{self.name}'."
            )
        return 0.0

    def v_th(self, temperature: float) -> float:
        """Linear temperature-dependent threshold voltage V_th(T) = V_th0 - k_T * (T - T_nom)."""
        return float(self.V_th0 - self.k_T * (temperature - self.T_nom_C))

    def vth_floor(self) -> float:
        """Return the shared minimum allowed threshold voltage."""
        return max(self.vth_floor_abs_V, self.vth_floor_frac * self.V_th0)

    def vth_delta_clip_bound(self) -> float:
        """Return the symmetric per-stage Vth mismatch bound for this profile."""
        lower_headroom = self.V_th0 - self.vth_floor()
        voltage_floor = self.fit_window_v[0] if self.fit_window_v is not None else self.vdd_min
        kappa_bound = self.kT_delta_clip_bound()
        max_vth = max(
            self.v_th(self.T_min_C) + kappa_bound * abs(self.T_min_C - self.T_nom_C),
            self.v_th(self.T_max_C) + kappa_bound * abs(self.T_max_C - self.T_nom_C),
        )
        upper_headroom = voltage_floor - max_vth - self.overdrive_margin_V
        return max(0.0, float(min(self.vth_clip_sigma * self.vth_sigma, lower_headroom, upper_headroom)))

    def kT_delta_clip_bound(self) -> float:
        """Return the symmetric per-stage threshold-temperature-coefficient bound."""
        return float(self.vth_clip_sigma * self.kT_sigma)

    def validate_operating_point(self, temperature: float, vdd: float) -> None:
        """Validate that (temperature, vdd) lies within the calibrated super-threshold domain."""
        if not math.isfinite(temperature):
            raise ValueError(f"Temperature {temperature} must be finite for profile '{self.name}'.")
        if not math.isfinite(vdd):
            raise ValueError(f"VDD {vdd} must be finite for profile '{self.name}'.")
        if not math.isfinite(self.T_nom_C) or self.T_nom_C <= -273.15:
            raise ValueError(
                f"Nominal temperature {self.T_nom_C}°C must be finite and exceed -273.15°C "
                f"for profile '{self.name}'."
            )
        if not math.isfinite(self.V_nom):
            raise ValueError(f"Nominal VDD {self.V_nom} must be finite for profile '{self.name}'.")
        if temperature <= -273.15:
            raise ValueError(
                f"Temperature {temperature}°C must exceed absolute zero (-273.15°C) "
                f"for profile '{self.name}'."
            )
        if not (self.T_min_C <= temperature <= self.T_max_C):
            raise ValueError(
                f"Temperature {temperature}°C is outside [{self.T_min_C}, {self.T_max_C}]°C "
                f"for profile '{self.name}'."
            )
        if self.fit_window_v is not None:
            if len(self.fit_window_v) != 2:
                raise ValueError(f"Invalid fit_window_v for profile '{self.name}': {self.fit_window_v!r}.")
            lo, hi = self.fit_window_v
            lower_tolerance = self.window_tol_below_frac * self.V_nom
            upper_tolerance = self.window_tol_above_frac * self.V_nom
            if vdd < lo - lower_tolerance or vdd > hi + upper_tolerance:
                raise ValueError(
                    f"VDD {vdd:g}V is outside the tolerated range for profile '{self.name}' "
                    f"fit window [{lo:.3f}, {hi:.3f}]V."
                )
            if vdd < lo or vdd > hi:
                warnings.warn(
                    f"VDD {vdd:g}V is outside the fit window [{lo:.3f}, {hi:.3f}]V "
                    f"for profile '{self.name}'; model extrapolation is being used.",
                    UserWarning,
                    stacklevel=2,
                )
        elif not (self.vdd_min <= vdd <= self.vdd_max):
            raise ValueError(
                f"VDD {vdd}V is outside [{self.vdd_min}, {self.vdd_max}]V "
                f"for profile '{self.name}'."
            )
        if self.V_nom <= self.V_th0:
            raise ValueError(
                f"Nominal VDD {self.V_nom}V must exceed V_th0={self.V_th0:.3f}V "
                f"for profile '{self.name}'."
            )
        if temperature is not None and vdd <= self.v_th(temperature):
            raise ValueError(
                f"VDD {vdd}V must exceed V_th({temperature}°C)={self.v_th(temperature):.3f}V "
                f"for profile '{self.name}'."
            )

    def scaling_factor(
        self,
        temperature: float,
        vdd: float,
        vth_delta: Optional[np.ndarray] = None,
        kappa_ij: Optional[np.ndarray] = None,
    ) -> Union[float, np.ndarray]:
        """Compute delay scaling S(T, Vdd) normalized to (T_nom_C, V_nom).
        """
        self.validate_operating_point(temperature, vdd)

        eff_t = temperature
        eff_v = vdd

        if not math.isfinite(eff_t) or eff_t <= -273.15:
            raise ValueError(
                f"Effective temperature {eff_t}°C must be finite and exceed -273.15°C "
                f"for profile '{self.name}'."
            )
        if not math.isfinite(eff_v):
            raise ValueError(f"Effective VDD {eff_v}V must be finite for profile '{self.name}'.")

        t_k = eff_t + 273.15
        t_nom_k = self.T_nom_C + 273.15
        temp_term = float(np.power(t_k / t_nom_k, self.m))

        if vth_delta is None and kappa_ij is None:
            v_th_nom = self.V_th0
            v_th_t = self.v_th(eff_t)
            if eff_v <= v_th_t:
                raise ValueError(
                    f"Effective VDD {eff_v}V must exceed V_th({eff_t}°C)={v_th_t:.3f}V "
                    f"for profile '{self.name}'."
                )
            if self.V_nom <= v_th_nom:
                raise ValueError(
                    f"Nominal VDD {self.V_nom}V must exceed V_th0={v_th_nom:.3f}V "
                    f"for profile '{self.name}'."
                )
            volt_term = (eff_v / self.V_nom) * float(
                np.power((self.V_nom - v_th_nom) / (eff_v - v_th_t), self.alpha)
            )
            return temp_term * volt_term

        if kappa_ij is None:
            kappa = None
        else:
            kappa = np.asarray(kappa_ij, dtype=float)
            if not np.all(np.isfinite(kappa)):
                raise ValueError("kappa_ij must contain only finite values.")

        if vth_delta is None:
            delta = np.zeros_like(kappa) if kappa is not None else np.array(0.0)
        else:
            delta = np.asarray(vth_delta, dtype=float)
            if not np.all(np.isfinite(delta)):
                raise ValueError("vth_delta must contain only finite values.")

        if kappa is not None and kappa.shape != delta.shape:
            raise ValueError(
                f"kappa_ij shape {kappa.shape} must match vth_delta shape {delta.shape}."
            )

        v_th_nom = self.V_th0 + delta
        temp_delta = eff_t - self.T_nom_C
        v_th_t = self.v_th(eff_t) + delta
        if kappa is not None:
            v_th_t = v_th_t - kappa * temp_delta
        min_stage_vth = self.vth_floor()
        if np.any(v_th_nom < min_stage_vth):
            raise ValueError(
                f"V_th0 + vth_delta must be at least {min_stage_vth:.3f}V "
                f"for profile '{self.name}'."
            )
        if np.any(eff_v <= v_th_t):
            raise ValueError(
                f"Effective VDD {eff_v}V must exceed V_th({eff_t}°C)+delta "
                f"(max={float(np.max(v_th_t)):.3f}V) for profile '{self.name}'."
            )
        if np.any(self.V_nom <= v_th_nom):
            raise ValueError(
                f"Nominal VDD {self.V_nom}V must exceed V_th0+delta "
                f"(max={float(np.max(v_th_nom)):.3f}V) for profile '{self.name}'."
            )
        volt_term = (eff_v / self.V_nom) * np.power(
            (self.V_nom - v_th_nom) / (eff_v - v_th_t), self.alpha
        )
        return temp_term * volt_term

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the technology profile fields into a plain dictionary."""
        return asdict(self)

    def to_json(self, path: Union[str, Path]) -> Path:
        """Write the technology profile to a JSON file and return its path."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "TechProfile":
        """Load a :class:`TechProfile` from a JSON file path."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def _load_bundled_presets(preset_file: Union[str, Path] = PRESETS_FILE) -> Dict[str, TechProfile]:
    """Load presets from a selected JSON mapping."""
    path = Path(preset_file)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {name: TechProfile(**payload) for name, payload in raw.items()}


def list_tech_profiles(preset_file: Union[str, Path] = PRESETS_FILE) -> List[str]:
    """Return names of built-in TechProfile presets."""
    names = set(_load_bundled_presets(preset_file).keys())
    if TECH_PROFILES_DIR.exists():
        names.update(
            p.stem for p in TECH_PROFILES_DIR.glob("*.json")
            if p.name != "presets.json"
        )
    return sorted(names)


def _warn_if_high_rmse(profile: TechProfile) -> TechProfile:
    rmse = profile.fit_rmse_window_pct if profile.fit_rmse_window_pct is not None else profile.rmse_pct
    if rmse > 5.0:
        window = (
            f"fit window [{profile.fit_window_v[0]:.3f}, {profile.fit_window_v[1]:.3f}]V"
            if profile.fit_window_v is not None else f"vdd=[{profile.vdd_min:.3f}, {profile.vdd_max:.3f}]V"
        )
        warnings.warn(
            f"TechProfile '{profile.name}' has fit RMSE={rmse:.2f}% (> 5.0%) over {window}.",
            UserWarning,
            stacklevel=3,
        )
    return profile


def load_tech_profile(
    name_or_path: Union[str, Path, TechProfile],
    preset_file: Optional[Union[str, Path]] = None,
    allow_unusable: bool = False,
) -> TechProfile:
    """Load a TechProfile from an instance, preset mapping, or JSON file path."""
    if isinstance(name_or_path, TechProfile):
        profile = name_or_path
    else:
        candidate = Path(name_or_path)
        if candidate.is_file():
            profile = TechProfile.from_json(candidate)
        else:
            bundled = _load_bundled_presets(preset_file or PRESETS_FILE)
            if str(name_or_path) in bundled:
                profile = bundled[str(name_or_path)]
            else:
                builtin = TECH_PROFILES_DIR / f"{name_or_path}.json"
                if builtin.is_file():
                    profile = TechProfile.from_json(builtin)
                else:
                    raise FileNotFoundError(
                        f"TechProfile '{name_or_path}' not found as file or preset "
                        f"(available: {list_tech_profiles(preset_file or PRESETS_FILE)})."
                    )
    if not profile.usable and not allow_unusable:
        reason = profile.unusable_reason or "no extraction reason was recorded"
        raise ValueError(
            f"TechProfile '{profile.name}' is unusable: {reason}. "
            "Pass allow_unusable=True to load it explicitly."
        )
    return _warn_if_high_rmse(profile)
