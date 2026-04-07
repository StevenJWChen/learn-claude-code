"""
Routing Grid
3-D grid (x, y, layer_index) tracking obstacles, blockages, and routed wires.
"""

from dataclasses import dataclass, field
from typing import Optional
from .config import RouterConfig, LayerType, Direction


@dataclass(frozen=True)
class Point:
    x: int
    y: int
    layer: int   # layer index (matches LayerDef.index)

    def __repr__(self):
        return f"P({self.x},{self.y},L{self.layer})"


@dataclass
class Rect:
    """Axis-aligned rectangle on a specific layer."""
    x1: int
    y1: int
    x2: int
    y2: int
    layer_name: str

    def cells(self) -> list[tuple[int, int]]:
        return [
            (x, y)
            for x in range(self.x1, self.x2 + 1)
            for y in range(self.y1, self.y2 + 1)
        ]


@dataclass
class Net:
    """A net to be routed: a named list of pin locations."""
    name: str
    pins: list[Point]           # pins to connect (must all be on metal layers)
    routed_path: list[Point] = field(default_factory=list)


class RoutingGrid:
    """
    3-D boolean grid.

    Cells can be:
      - free
      - blocked (permanent obstacle / blockage layer geometry)
      - occupied (wire already routed by a previous net)
    """

    def __init__(self, config: RouterConfig):
        self.config = config
        self.W = config.grid_width
        self.H = config.grid_height

        # Build the set of valid layer indices (metal + via only)
        self._valid_layer_indices: set[int] = {
            l.index for l in config.layers if l.layer_type in (LayerType.METAL, LayerType.VIA)
        }

        # blocked[layer][x][y] — True means the cell cannot be used
        self.blocked: dict[int, list[list[bool]]] = {
            idx: [[False] * self.H for _ in range(self.W)]
            for idx in self._valid_layer_indices
        }

        # occupied[layer][x][y] — True means a routed wire already lives here
        self.occupied: dict[int, list[list[bool]]] = {
            idx: [[False] * self.H for _ in range(self.W)]
            for idx in self._valid_layer_indices
        }

    # ------------------------------------------------------------------
    # Blockage / obstacle helpers
    # ------------------------------------------------------------------

    def add_blockage(self, rect: Rect) -> None:
        """
        Mark every cell inside *rect* as permanently blocked.
        If the layer is a BLOCK layer, find all metal/via layers with the
        same z-index (or just use the matching metal layer by name convention).
        """
        layer_def = self.config.get_layer(rect.layer_name)
        if layer_def is None:
            raise ValueError(f"Unknown layer: {rect.layer_name}")

        if layer_def.layer_type == LayerType.BLOCK:
            # A BLOCK layer blocks ALL routing layers — apply to every layer
            target_indices = list(self._valid_layer_indices)
        else:
            target_indices = [layer_def.index]

        for idx in target_indices:
            for (x, y) in rect.cells():
                if self._in_bounds(x, y):
                    self.blocked[idx][x][y] = True

    def add_blockage_point(self, x: int, y: int, layer_index: int) -> None:
        if self._in_bounds(x, y) and layer_index in self.blocked:
            self.blocked[layer_index][x][y] = True

    # ------------------------------------------------------------------
    # Occupation helpers (called after a net is routed)
    # ------------------------------------------------------------------

    def mark_occupied(self, path: list[Point]) -> None:
        for p in path:
            if self._in_bounds(p.x, p.y) and p.layer in self.occupied:
                self.occupied[p.layer][p.x][p.y] = True

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def is_available(self, p: Point) -> bool:
        if not self._in_bounds(p.x, p.y):
            return False
        if p.layer not in self._valid_layer_indices:
            return False
        return (
            not self.blocked[p.layer][p.x][p.y]
            and not self.occupied[p.layer][p.x][p.y]
        )

    def is_available_or_pin(self, p: Point, pin_set: set[Point]) -> bool:
        """Available, or is a target pin (pins are always reachable)."""
        if p in pin_set:
            return True
        return self.is_available(p)

    def neighbors(self, p: Point, pin_set: set[Point]) -> list[tuple[Point, float]]:
        """
        Return (neighbor, move_cost) pairs reachable from *p*.
        Moves:
          - Slide along the preferred direction of the current metal layer
          - Place a via: go up or down one via layer, then arrive on the
            adjacent metal layer (combined in one step)
        """
        cfg = self.config
        layer_def = cfg.get_layer_by_index(p.layer)
        if layer_def is None:
            return []

        result: list[tuple[Point, float]] = []

        # --- in-plane moves (metal layer only) ---
        if layer_def.layer_type == LayerType.METAL:
            direction = layer_def.direction
            moves = []
            if direction in (Direction.HORIZONTAL, Direction.BOTH):
                moves += [(1, 0), (-1, 0)]
            if direction in (Direction.VERTICAL, Direction.BOTH):
                moves += [(0, 1), (0, -1)]

            for dx, dy in moves:
                nb = Point(p.x + dx, p.y + dy, p.layer)
                if self.is_available_or_pin(nb, pin_set):
                    result.append((nb, cfg.wire_cost))

        # --- via moves (go to adjacent metal layer) ---
        # Find all via layers that connect to/from the current layer
        for via in cfg.via_layers():
            if via.connects_layers is None:
                continue
            lo_name, hi_name = via.connects_layers
            lo = cfg.get_layer(lo_name)
            hi = cfg.get_layer(hi_name)
            if lo is None or hi is None:
                continue

            # Current layer is the lower metal → go up
            if lo.index == p.layer:
                via_pt = Point(p.x, p.y, via.index)
                dst_pt = Point(p.x, p.y, hi.index)
                if self.is_available_or_pin(via_pt, pin_set) and \
                   self.is_available_or_pin(dst_pt, pin_set):
                    result.append((dst_pt, cfg.via_cost))

            # Current layer is the upper metal → go down
            if hi.index == p.layer:
                via_pt = Point(p.x, p.y, via.index)
                dst_pt = Point(p.x, p.y, lo.index)
                if self.is_available_or_pin(via_pt, pin_set) and \
                   self.is_available_or_pin(dst_pt, pin_set):
                    result.append((dst_pt, cfg.via_cost))

        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.W and 0 <= y < self.H
