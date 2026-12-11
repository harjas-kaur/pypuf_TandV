import math
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .tech_profile import TechProfile, load_tech_profile


class PhysicalFactors:
    """
    Implements variations in MUX delay due to environmental factors such as
    temperature and supply voltage using an Alpha-Power Law based scaling model.
    """

    def __init__(
        self,
        temperature: Optional[float] = None,
        vdd: Optional[float] = None,
        m: float = 1.5,
        alpha: float = 1.2,
        Tfactor: bool = False,
        Vfactor: bool = False,
        V_th0: Optional[float] = None,
        k_T: float = 0.0,
        T_nom_C: float = 20.0,
        V_nom: float = 1.00,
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

        m : float
            Temperature mobility exponent

        alpha : float
            Velocity saturation index

        Tfactor : bool
            Enable temperature scaling

        Vfactor : bool
            Enable voltage scaling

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
            eff_temp = 20.0 if temperature is None else float(temperature)
            eff_vdd = 1.35 if vdd is None else float(vdd)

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

        self.Tfactor = Tfactor
        self.Vfactor = Vfactor

    @classmethod
    def from_profile(
        cls,
        profile: Union[str, Path, TechProfile],
        temperature: Optional[float] = None,
        vdd: Optional[float] = None,
        Tfactor: bool = True,
        Vfactor: bool = True,
    ) -> "PhysicalFactors":
        """Construct PhysicalFactors from a TechProfile preset or file."""
        loaded = profile if isinstance(profile, TechProfile) else load_tech_profile(profile)
        return cls(
            temperature=loaded.T_nom_C if temperature is None else temperature,
            vdd=loaded.V_nom if vdd is None else vdd,
            Tfactor=Tfactor,
            Vfactor=Vfactor,
            profile=loaded,
        )

    def v_th(self, temperature: Optional[float] = None) -> float:
        """Return threshold voltage V_th(T) = V_th0 - k_T * (T - T_nom_C)."""
        t = self.temperature if temperature is None else temperature
        v_th0 = 0.0 if self.V_th0 is None else self.V_th0
        return float(v_th0 - self.k_T * (t - self.T_nom_C))


    def get_alpha(self, t: float, v: float) -> float:
        """
        First-order Taylor approximation of alpha(T, Vdd)
        around nominal operating point.

        alpha(T, V) ≈ alpha_ref
                    + k_T * (T - T_ref)
                    + k_V * (V - V_nom)
        """

        # Default coefficients
        alpha_ref = self.alpha
        k_T = 0.0005
        k_V = 0.01

        delta_T = t - self.T_nom_C
        delta_V = v - self.V_nom

        alpha = alpha_ref + k_T * delta_T + k_V * delta_V

        return alpha


    def temperature_dependencies(self) -> float:
        """
        Computes delay scaling due to temperature (with voltage held at V_nom).
        """
        return self.process(Tfactor=True, Vfactor=False)

    def voltage_dependencies(self) -> float:
        """
        Computes delay scaling due to supply voltage (with temperature held at T_nom_C).
        """
        return self.process(Tfactor=False, Vfactor=True)

    def process(self, Tfactor: bool, Vfactor: bool) -> float:
        """
        Returns combined delay scaling due to temperature and voltage.
        """
        if self._profile is not None:
            return self._profile.scaling_factor(
                temperature=self.temperature,
                vdd=self.vdd,
                Tfactor=Tfactor,
                Vfactor=Vfactor,
            )

        if not Tfactor and not Vfactor:
            return 1.0

        eff_t = self.temperature if Tfactor else self.T_nom_C
        eff_v = self.vdd if Vfactor else self.V_nom

        T_nom_K = self.T_nom_C + 273.15
        current_T_K = eff_t + 273.15
        temp_term = float(np.power(current_T_K / T_nom_K, self.m))

        if self.V_th0 is None:
            volt_term = float(np.power(eff_v / self.V_nom, self.alpha))
            if volt_term == 0:
                return float("inf")
            return temp_term / volt_term

        v_th_t = self.v_th(eff_t)
        if eff_v <= v_th_t:
            raise ValueError("VDD must exceed V_th(T) in super-threshold Alpha-Power Law mode.")
        volt_term = (eff_v / self.V_nom) * float(
            np.power((self.V_nom - self.V_th0) / (eff_v - v_th_t), self.alpha)
        )
        return temp_term * volt_term
