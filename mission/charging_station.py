from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ChargingStation:
    """A recharge point at a street intersection and docking altitude."""

    node: tuple
    altitude_m: float
    power_w: float

    def __post_init__(self):
        if not isfinite(self.altitude_m) or self.altitude_m <= 0:
            raise ValueError("Station altitude must be finite and positive.")
        if not isfinite(self.power_w) or self.power_w <= 0:
            raise ValueError("Station charging power must be finite and positive.")

    @property
    def position(self):
        return (*self.node, self.altitude_m)

    def charge(self, battery, elapsed_seconds):
        if not isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError("Charging time must be finite and nonnegative.")
        # Wh = W * seconds / 3600.
        return battery.recharge(self.power_w * elapsed_seconds / 3600)
