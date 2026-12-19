from math import isclose, isfinite


class Battery:
    """Distance-based energy model. Energy is measured in Wh, distances in metres."""

    def __init__(self, capacity_wh, energy_per_meter, initial_energy_wh=None):
        if not isfinite(capacity_wh) or capacity_wh <= 0:
            raise ValueError("Battery capacity must be finite and positive.")
        if not isfinite(energy_per_meter) or energy_per_meter <= 0:
            raise ValueError("Energy per metre must be finite and positive.")

        self.capacity_wh = float(capacity_wh)
        self.energy_per_meter = float(energy_per_meter)
        self._remaining_energy = self.capacity_wh if initial_energy_wh is None else float(initial_energy_wh)
        if not isfinite(self._remaining_energy) or not 0 <= self._remaining_energy <= self.capacity_wh:
            raise ValueError("Initial energy must be between zero and battery capacity.")

    @property
    def remaining_energy(self):
        return self._remaining_energy

    @property
    def remaining_range(self):
        """Remaining distance in metres at the configured Wh/m consumption."""
        return self.remaining_energy / self.energy_per_meter

    @property
    def is_full(self):
        return self.remaining_energy == self.capacity_wh

    def energy_required(self, distance_m):
        if not isfinite(distance_m) or distance_m < 0:
            raise ValueError("Travel distance must be finite and nonnegative.")
        return distance_m * self.energy_per_meter

    def has_energy(self, energy_wh):
        return self.remaining_energy >= energy_wh or isclose(self.remaining_energy, energy_wh, abs_tol=1e-10)

    def consume(self, distance_m):
        """Consume energy for actual travel. Return whether enough energy was available."""
        required = self.energy_required(distance_m)
        sufficient = self.has_energy(required)
        self._remaining_energy = max(0.0, self.remaining_energy - required)
        return sufficient

    def recharge(self, energy_wh):
        """Store energy in Wh and return the amount actually added."""
        if not isfinite(energy_wh) or energy_wh < 0:
            raise ValueError("Charging energy must be finite and nonnegative.")
        previous = self.remaining_energy
        self._remaining_energy = min(self.capacity_wh, previous + energy_wh)
        return self.remaining_energy - previous
