import math
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .tech_profile import TechProfile, load_tech_profile

DEFAULT_TEMPERATURE = 20.0
# TODO(Stage 2, issue A3): reconcile the operating default with base.DEFAULT_VDD.
DEFAULT_VDD = 1.35
DEFAULT_M = 1.5
DEFAULT_ALPHA = 1.2

# TODO(Stage 2, issue A3): reconcile with paper nominal point.
DEFAULT_V_NOM = 1.00


class PhysicalFactors:
    """
    Implements variations in MUX delay due to environmental factors such as
    temperature and supply voltage using an Alpha-Power Law based scaling model.
    """

    def __init__(
        self,
        temperature: Optional[float] = None,
        vdd: Optional[float] = None,
        m: float = DEFAULT_M,
        alpha: float = DEFAULT_ALPHA,
        V_th0: Optional[float] = None,
        k_T: float = 0.0,
        T_nom_C: float = DEFAULT_TEMPERATURE,
        V_nom: float = DEFAULT_V_NOM,
        profile: Optional[Union[str, Path, TechProfile]] = None,
    ):
        """
        Initializes the PhysicalFactors instance.

        Parameters
        ----------
        temperature : float, optional
            Environmental temperature in °C (defaults to profile T_nom_C, or 20.0 if profile is None)

        vdd : float, optional
            Supply voltage in volts (defaults to profile V_nom, or 1.35 if profile is None)

        For no-profile calculations, ``V_nom`` defaults to 1.00 V;
        this is intentionally distinct from the default operating ``vdd``.

        m : float
            Temperature mobility exponent

        alpha : float
            Velocity saturation index

        V_th0 : float, optional
            Nominal threshold voltage at T_nom_C (enables Eq. 2 with V_th(T) when set)

        k_T : float
            Linear threshold voltage temperature coefficient dV_th/dT in V/K

        T_nom_C : float
            Nominal temperature in °C

        V_nom : float
            Nominal supply voltage in V

        profile : str, Path, or TechProfile, optional
            Optional technology profile preset name, path, or TechProfile object
        """
        if profile is None:
            self._profile: Optional[TechProfile] = None
        elif isinstance(profile, TechProfile):
            self._profile = profile
        else:
            self._profile = load_tech_profile(profile)

        if self._profile is not None:
            eff_temp = self._profile.T_nom_C if temperature is None else float(temperature)
            eff_vdd = self._profile.V_nom if vdd is None else float(vdd)
            self._profile.validate_operating_point(eff_temp, eff_vdd)
            self.temperature = eff_temp
            self.vdd = eff_vdd
            self.m = self._profile.m
            self.alpha = self._profile.alpha
            self.V_th0: Optional[float] = self._profile.V_th0
            self.k_T = self._profile.k_T
            self.T_nom_C = self._profile.T_nom_C
            self.V_nom = self._profile.V_nom
        else:
            eff_temp = DEFAULT_TEMPERATURE if temperature is None else float(temperature)
            eff_vdd = DEFAULT_VDD if vdd is None else float(vdd)

            if not math.isfinite(eff_temp) or not (0 <= eff_temp <= 150):
                raise ValueError("Temperature should be between 0°C and 150°C.")

            if not math.isfinite(eff_vdd) or not (0.5 <= eff_vdd <= 5):
                raise ValueError("VDD should be between 0.5V and 5V.")

            if not math.isfinite(T_nom_C) or T_nom_C <= -273.15:
                raise ValueError("T_nom_C must be finite and exceed -273.15°C.")

            if not math.isfinite(V_nom) or V_nom <= 0:
                raise ValueError("V_nom must be finite and positive.")

            if V_th0 is not None and (
                eff_vdd <= (V_th0 - k_T * (eff_temp - T_nom_C)) or V_nom <= V_th0
            ):
                raise ValueError("VDD must exceed V_th(T) in super-threshold Alpha-Power Law mode.")

            self.temperature = eff_temp
            self.vdd = eff_vdd
            self.m = m
            self.alpha = alpha
            self.V_th0 = V_th0
            self.k_T = k_T
            self.T_nom_C = T_nom_C
            self.V_nom = V_nom

    @classmethod
    def from_profile(
        cls,
        profile: Union[str, Path, TechProfile],
        temperature: Optional[float] = None,
        vdd: Optional[float] = None,
    ) -> "PhysicalFactors":
        """Construct PhysicalFactors from a TechProfile preset or file."""
        loaded = profile if isinstance(profile, TechProfile) else load_tech_profile(profile)
        return cls(
            temperature=loaded.T_nom_C if temperature is None else temperature,
            vdd=loaded.V_nom if vdd is None else vdd,
            profile=loaded,
        )

    def v_th(self, temperature: Optional[float] = None) -> float:
        """Return threshold voltage V_th(T) = V_th0 - k_T * (T - T_nom_C)."""
        t = self.temperature if temperature is None else temperature
        v_th0 = 0.0 if self.V_th0 is None else self.V_th0
        return float(v_th0 - self.k_T * (t - self.T_nom_C))

    def temperature_dependencies(self) -> float:
        """
        Computes delay scaling due to temperature (with voltage held at V_nom).
        """
        return self._process(self.temperature, self.V_nom)

    def voltage_dependencies(self) -> float:
        """
        Computes delay scaling due to supply voltage (with temperature held at T_nom_C).
        """
        return self._process(self.T_nom_C, self.vdd)

    def process(self) -> float:
        """
        Returns combined delay scaling due to temperature and voltage.
        """
        return self._process(self.temperature, self.vdd)

    def _process(self, temperature: float, vdd: float) -> float:
        if self._profile is not None:
            return self._profile.scaling_factor(
                temperature=temperature,
                vdd=vdd,
            )

        T_nom_K = self.T_nom_C + 273.15
        current_T_K = temperature + 273.15
        temp_term = float(np.power(current_T_K / T_nom_K, self.m))

        if self.V_th0 is None:
            volt_term = float(np.power(vdd / self.V_nom, self.alpha))
            if volt_term == 0:
                return float("inf")
            return temp_term / volt_term

        v_th_t = self.v_th(temperature)
        if vdd <= v_th_t:
            raise ValueError("VDD must exceed V_th(T) in super-threshold Alpha-Power Law mode.")
        volt_term = (vdd / self.V_nom) * float(
            np.power((self.V_nom - self.V_th0) / (vdd - v_th_t), self.alpha)
        )
        return temp_term * volt_term
