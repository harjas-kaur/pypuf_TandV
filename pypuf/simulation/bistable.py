"""Bistable Ring PUF and XOR Bistable Ring PUF simulation models."""

import hashlib
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .base import LTFArray
from .tech_profile import TechProfile


class XORBistableRingPUF(LTFArray):
    """
    A simulation of the XOR Bistable Ring PUF [XRHB15]_.

    The simulation is based on the findings by Xu et al. [XRHB15]_ which show that Bistable Ring PUFs can be modeled
    by linear threshold functions.
    """

    def __init__(
        self,
        n: int,
        k: int,
        weights: np.ndarray,
        temperature: Optional[float] = None,
        vdd: Optional[float] = None,
        m: Optional[float] = None,
        alpha: Optional[float] = None,
        profile: Optional[Union[str, Path, TechProfile]] = None,
    ) -> None:
        """
        Initializes a XOR Bistable Ring PUF simulation.
        :param n: Number of challenge bits.
        :param k: Number of Bistable Ring PUFs
        :param weights: Array of weight values used for simulation.
        :param temperature: Optional operating temperature in Celsius.
        :param vdd: Optional supply voltage in Volts.
        :param m: Temperature mobility exponent.
        :param alpha: Velocity saturation index.
        :param profile: Optional technology profile name, path, or TechProfile instance.
        """
        if weights.shape != (k, n + 1):
            raise ValueError(f"Weights must be given as an array of shape (k, n+1) = ({k}, {n+1}), but {weights.shape}"
                             f"was given.")
        super().__init__(
            weight_array=weights[:, :-1],
            bias=weights[:, -1],
            transform=LTFArray.transform_id,
            combiner=self.combiner_xor,
            temperature=temperature,
            vdd=vdd,
            m=m,
            alpha=alpha,
            profile=profile,
            sigma_weight=1.0,  # bistable PUFs are outside the T/V delay model; keep the unit-scale convention
            vth_seed=int.from_bytes(
                hashlib.sha256(b'XORBistableRingPUF' + weights[:, :-1].tobytes()).digest(),
                byteorder='big',
            ),
        )


class BistableRingPUF(XORBistableRingPUF):
    """
    A simulation of the Bistable Ring PUF [CCLSR11]_.

    The simulation is based on the findings by Xu et al. [XRHB15]_ which show that Bistable Ring PUFs can be modeled
    by linear threshold functions.
    """

    def __init__(
        self,
        n: int,
        weights: np.ndarray,
        temperature: Optional[float] = None,
        vdd: Optional[float] = None,
        m: Optional[float] = None,
        alpha: Optional[float] = None,
        profile: Optional[Union[str, Path, TechProfile]] = None,
    ) -> None:
        """
        Initializes a Bistable Ring PUF simulation.

        :param n: Number of challenge bits.
        :param weights: 1D array of weight values of shape ``(n + 1,)``.
        :param temperature: Optional operating temperature in Celsius.
        :param vdd: Optional supply voltage in Volts.
        :param m: Temperature mobility exponent override.
        :param alpha: Velocity saturation index override.
        :param profile: Optional technology profile name, path, or TechProfile instance.
        """
        if weights.shape != (n + 1,):
            raise ValueError(f"Weights must be given as an array of length n+1 = {n+1}, but an array of shape "
                             f"{weights.shape} was given.")
        super().__init__(
            n,
            1,
            weights.reshape((1, -1)),
            temperature=temperature,
            vdd=vdd,
            m=m,
            alpha=alpha,
            profile=profile,
        )
