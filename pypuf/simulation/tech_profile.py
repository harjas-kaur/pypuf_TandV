from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import warnings

import numpy as np

TECH_PROFILES_DIR = Path(__file__).resolve().parent / "tech_profiles"
PRESETS_FILE = TECH_PROFILES_DIR / "presets.json"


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
    model_variant: str = "alpha_power_vth"
    grid: Optional[Dict[str, Any]] = None

    def v_th(self, temperature: float) -> float:
        """Linear temperature-dependent threshold voltage V_th(T) = V_th0 - k_T * (T - T_nom)."""
        return float(self.V_th0 - self.k_T * (temperature - self.T_nom_C))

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
        if not (self.vdd_min <= vdd <= self.vdd_max):
            raise ValueError(
                f"VDD {vdd}V is outside [{self.vdd_min}, {self.vdd_max}]V "
                f"for profile '{self.name}'."
            )
        if self.model_variant == "alpha_power_vth":
            if self.V_nom <= self.V_th0:
                raise ValueError(
                    f"Nominal VDD {self.V_nom}V must exceed V_th0={self.V_th0:.3f}V "
                    f"for profile '{self.name}'."
                )
            if vdd <= self.v_th(temperature):
                raise ValueError(
                    f"VDD {vdd}V must exceed V_th({temperature}°C)={self.v_th(temperature):.3f}V "
                    f"for profile '{self.name}'."
                )
        elif self.model_variant == "legacy_ratio":
            if self.V_nom <= 0 or vdd <= 0:
                raise ValueError(
                    f"VDD {vdd}V and V_nom {self.V_nom}V must be positive for profile '{self.name}'."
                )

    def scaling_factor(
        self,
        temperature: float,
        vdd: float,
        Tfactor: bool = True,
        Vfactor: bool = True,
    ) -> float:
        """Compute delay scaling S(T, Vdd) normalized to (T_nom_C, V_nom)."""
        self.validate_operating_point(temperature, vdd)

        if not Tfactor and not Vfactor:
            return 1.0

        eff_t = temperature if Tfactor else self.T_nom_C
        eff_v = vdd if Vfactor else self.V_nom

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

        if self.model_variant == "legacy_ratio":
            if eff_v <= 0 or self.V_nom <= 0:
                raise ValueError(
                    f"Effective VDD {eff_v}V and V_nom {self.V_nom}V must be positive "
                    f"for profile '{self.name}'."
                )
            volt_term = float(np.power(eff_v / self.V_nom, self.alpha))
            return temp_term / volt_term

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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "TechProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def _load_bundled_presets() -> Dict[str, TechProfile]:
    """Load all bundled presets from tech_profiles/presets.json."""
    if not PRESETS_FILE.is_file():
        return {}
    raw = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
    return {name: TechProfile(**payload) for name, payload in raw.items()}


def list_tech_profiles() -> List[str]:
    """Return names of built-in TechProfile presets."""
    names = set(_load_bundled_presets().keys())
    if TECH_PROFILES_DIR.exists():
        names.update(p.stem for p in TECH_PROFILES_DIR.glob("*.json") if p.name != "presets.json")
    return sorted(names)


def _warn_if_high_rmse(profile: TechProfile) -> TechProfile:
    if profile.rmse_pct > 5.0:
        warnings.warn(
            f"TechProfile '{profile.name}' has fit RMSE={profile.rmse_pct:.2f}% (> 5.0%) "
            f"over vdd=[{profile.vdd_min:.3f}, {profile.vdd_max:.3f}]V.",
            UserWarning,
            stacklevel=3,
        )
    return profile


def load_tech_profile(name_or_path: Union[str, Path, TechProfile]) -> TechProfile:
    """Load a TechProfile from an instance, built-in preset name, or JSON file path."""
    if isinstance(name_or_path, TechProfile):
        return _warn_if_high_rmse(name_or_path)
    candidate = Path(name_or_path)
    if candidate.is_file():
        return _warn_if_high_rmse(TechProfile.from_json(candidate))
    bundled = _load_bundled_presets()
    if str(name_or_path) in bundled:
        return _warn_if_high_rmse(bundled[str(name_or_path)])
    builtin = TECH_PROFILES_DIR / f"{name_or_path}.json"
    if builtin.is_file():
        return _warn_if_high_rmse(TechProfile.from_json(builtin))
    raise FileNotFoundError(
        f"TechProfile '{name_or_path}' not found as file or built-in preset "
        f"(available: {list_tech_profiles()})."
    )
