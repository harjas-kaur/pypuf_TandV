"""Temperature and supply-voltage scaling wrapper backed by :class:`TechProfile`."""

from pathlib import Path
from typing import Optional, Union

from .tech_profile import TechProfile, resolve_environment


class PhysicalFactors:
    """
    Implements environmental delay scaling using the resolved technology profile.
    """

    def __init__(
        self,
        temperature: Optional[float] = None,
        vdd: Optional[float] = None,
        m: Optional[float] = None,
        alpha: Optional[float] = None,
        V_th0: Optional[float] = None,
        k_T: Optional[float] = None,
        T_nom_C: Optional[float] = None,
        V_nom: Optional[float] = None,
        profile: Optional[Union[str, Path, TechProfile]] = None,
    ):
        """
        Initialize with optional environmental and profile-field overrides.

        If all arguments are omitted, no environment is active and scaling is 1.
        Supplying any environmental or model override selects the default node
        when no profile is provided.
        """
        resolved = resolve_environment(
            profile=profile,
            temperature=temperature,
            vdd=vdd,
            m=m,
            alpha=alpha,
            V_th0=V_th0,
            k_T=k_T,
            T_nom_C=T_nom_C,
            V_nom=V_nom,
        )
        self._profile = resolved.profile
        self.temperature = resolved.temperature
        self.vdd = resolved.vdd
        self.m = resolved.profile.m if resolved.profile is not None else None
        self.alpha = resolved.profile.alpha if resolved.profile is not None else None
        self.V_th0 = resolved.profile.V_th0 if resolved.profile is not None else None
        self.k_T = resolved.profile.k_T if resolved.profile is not None else None
        self.T_nom_C = resolved.profile.T_nom_C if resolved.profile is not None else None
        self.V_nom = resolved.profile.V_nom if resolved.profile is not None else None

    @classmethod
    def from_profile(
        cls,
        profile: Union[str, Path, TechProfile],
        temperature: Optional[float] = None,
        vdd: Optional[float] = None,
        m: Optional[float] = None,
        alpha: Optional[float] = None,
    ) -> "PhysicalFactors":
        """Construct PhysicalFactors from a TechProfile preset or file."""
        return cls(
            temperature=temperature,
            vdd=vdd,
            m=m,
            alpha=alpha,
            profile=profile,
        )

    def v_th(self, temperature: Optional[float] = None) -> float:
        """Return threshold voltage V_th(T) from the resolved profile."""
        if self._profile is None:
            raise ValueError("A technology profile is required to calculate V_th.")
        t = self.temperature if temperature is None else temperature
        if t is None:
            t = self._profile.T_nom_C
        return self._profile.v_th(t)

    def temperature_dependencies(self) -> float:
        """Compute delay scaling due to temperature with voltage held at V_nom."""
        if self._profile is None:
            return 1.0
        return self._profile.scaling_factor(self.temperature, self._profile.V_nom)

    def voltage_dependencies(self) -> float:
        """Compute delay scaling due to supply voltage with temperature held at T_nom_C."""
        if self._profile is None:
            return 1.0
        return self._profile.scaling_factor(self._profile.T_nom_C, self.vdd)

    def process(self) -> float:
        """Return combined delay scaling due to temperature and voltage."""
        if self._profile is None:
            return 1.0
        return self._profile.scaling_factor(self.temperature, self.vdd)
