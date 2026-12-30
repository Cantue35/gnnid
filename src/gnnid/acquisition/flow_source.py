"""The interface of everything that delivers flows."""

from typing import Protocol

from gnnid.acquisition.tables import FlowData


class FlowSource(Protocol):
    """A dataset, a simulated capture or a generator."""

    def load(self) -> FlowData:
        """Read or create all flows and map their labels to our classes."""
        ...
