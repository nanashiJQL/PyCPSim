"""Simulation-run failure types."""


class NetworkInitializationError(RuntimeError):
    """The initial network topology/configuration cannot produce a trajectory."""


class PowerFlowError(RuntimeError):
    """The power flow of the case does not solve."""


class SimulationDivergenceError(FloatingPointError):
    """The numerical trajectory has deterministically diverged.

    This is intentionally narrower than ``FloatingPointError``.  Callers may
    keep catching the base class, while tools that distinguish an unstable run
    from setup/environment failures can catch this type alone.
    """
