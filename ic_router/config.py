"""
IC Router Layer Configuration
Defines metal, via, and block layers with their routing properties.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class LayerType(Enum):
    METAL = "metal"
    VIA = "via"
    BLOCK = "block"
    PIN = "pin"


class Direction(Enum):
    HORIZONTAL = "H"
    VERTICAL = "V"
    BOTH = "HV"   # vias and unrestricted layers


@dataclass
class LayerDef:
    name: str
    layer_type: LayerType
    index: int                         # z-index in the routing stack
    direction: Direction = Direction.BOTH
    min_width: float = 1.0             # minimum wire width (grid units)
    min_space: float = 1.0             # minimum spacing to other wires
    color: str = "gray"                # for visualization
    # For via layers: which two metal layers it connects
    connects_layers: Optional[tuple[str, str]] = None


@dataclass
class RouterConfig:
    """Full router configuration including all layer definitions."""

    grid_width: int = 20
    grid_height: int = 20
    layers: list[LayerDef] = field(default_factory=list)

    # Cost weights for the A* router
    via_cost: float = 5.0       # penalty per via used
    wire_cost: float = 1.0      # cost per grid step along a wire
    bend_cost: float = 2.0      # penalty for changing direction

    def get_layer(self, name: str) -> Optional[LayerDef]:
        for layer in self.layers:
            if layer.name == name:
                return layer
        return None

    def get_layer_by_index(self, index: int) -> Optional[LayerDef]:
        for layer in self.layers:
            if layer.index == index:
                return layer
        return None

    def metal_layers(self) -> list[LayerDef]:
        return [l for l in self.layers if l.layer_type == LayerType.METAL]

    def via_layers(self) -> list[LayerDef]:
        return [l for l in self.layers if l.layer_type == LayerType.VIA]

    def block_layers(self) -> list[LayerDef]:
        return [l for l in self.layers if l.layer_type == LayerType.BLOCK]


def default_config(grid_width: int = 20, grid_height: int = 20) -> RouterConfig:
    """
    Standard two-metal-layer process stack:
      metal1 (preferred horizontal)
      via1   (connects metal1 <-> metal2)
      metal2 (preferred vertical)
    """
    layers = [
        LayerDef(
            name="metal1",
            layer_type=LayerType.METAL,
            index=0,
            direction=Direction.HORIZONTAL,
            min_width=1.0,
            min_space=1.0,
            color="blue",
        ),
        LayerDef(
            name="via1",
            layer_type=LayerType.VIA,
            index=1,
            direction=Direction.BOTH,
            min_width=1.0,
            min_space=1.0,
            color="green",
            connects_layers=("metal1", "metal2"),
        ),
        LayerDef(
            name="metal2",
            layer_type=LayerType.METAL,
            index=2,
            direction=Direction.VERTICAL,
            min_width=1.0,
            min_space=1.0,
            color="red",
        ),
    ]
    return RouterConfig(
        grid_width=grid_width,
        grid_height=grid_height,
        layers=layers,
        via_cost=5.0,
        wire_cost=1.0,
        bend_cost=2.0,
    )


def four_layer_config(grid_width: int = 30, grid_height: int = 30) -> RouterConfig:
    """
    Four-metal-layer process stack:
      metal1 (H) -> via1 -> metal2 (V) -> via2 -> metal3 (H) -> via3 -> metal4 (V)
    """
    layers = [
        LayerDef("metal1", LayerType.METAL, 0, Direction.HORIZONTAL, color="blue"),
        LayerDef("via1",   LayerType.VIA,   1, Direction.BOTH, color="cyan",    connects_layers=("metal1","metal2")),
        LayerDef("metal2", LayerType.METAL, 2, Direction.VERTICAL,   color="red"),
        LayerDef("via2",   LayerType.VIA,   3, Direction.BOTH, color="magenta", connects_layers=("metal2","metal3")),
        LayerDef("metal3", LayerType.METAL, 4, Direction.HORIZONTAL, color="yellow"),
        LayerDef("via3",   LayerType.VIA,   5, Direction.BOTH, color="white",   connects_layers=("metal3","metal4")),
        LayerDef("metal4", LayerType.METAL, 6, Direction.VERTICAL,   color="orange"),
    ]
    return RouterConfig(
        grid_width=grid_width,
        grid_height=grid_height,
        layers=layers,
        via_cost=5.0,
        wire_cost=1.0,
        bend_cost=1.5,
    )
