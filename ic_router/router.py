"""
A* Multi-Layer IC Router

Routes nets one at a time (sequential routing).  For each net:
  1. Collect all pins.
  2. Grow a Steiner tree by repeatedly connecting the nearest unconnected
     pin to the already-routed partial tree (greedy minimum-spanning-tree
     approach).
  3. Each segment is routed with A* on the 3-D grid.
  4. Routed wires are marked occupied so later nets avoid them.
"""

import heapq
import math
from dataclasses import dataclass, field
from typing import Optional

from .config import RouterConfig, LayerType
from .grid import RoutingGrid, Point, Net, Rect


# ---------------------------------------------------------------------------
# A* state
# ---------------------------------------------------------------------------

@dataclass(order=True)
class _State:
    f: float
    g: float = field(compare=False)
    point: Point = field(compare=False)
    prev: Optional["_State"] = field(compare=False, default=None)


def _heuristic(a: Point, b: Point, via_cost: float) -> float:
    """Manhattan distance + estimate for needed layer changes."""
    layer_diff = abs(a.layer - b.layer)
    # Each layer change costs at least one via
    return math.fabs(a.x - b.x) + math.fabs(a.y - b.y) + layer_diff * via_cost


def _astar(
    grid: RoutingGrid,
    starts: "Point | list[Point]",
    targets: set[Point],
    reachable: set[Point],
) -> Optional[list[Point]]:
    """
    Multi-source A* from any point in *starts* to any point in *targets*.

    *reachable* — cells that can always be traversed even if marked occupied
    (used to let a net route through its own already-committed cells, and to
    let pin positions stay reachable).

    Returns the path [first-reached-start … target], or None.
    """
    if isinstance(starts, Point):
        starts = [starts]

    def best_h(p: Point) -> float:
        return min(_heuristic(p, t, grid.config.via_cost) for t in targets)

    open_heap: list[_State] = []
    g_best: dict[Point, float] = {}
    visited: set[Point] = set()

    for s in starts:
        g_best[s] = 0.0
        heapq.heappush(open_heap, _State(f=best_h(s), g=0.0, point=s))

    while open_heap:
        state = heapq.heappop(open_heap)
        p = state.point

        if p in visited:
            continue
        visited.add(p)

        if p in targets:
            path = []
            s: Optional[_State] = state
            while s is not None:
                path.append(s.point)
                s = s.prev
            path.reverse()
            return path

        for nb, cost in grid.neighbors(p, reachable):
            if nb in visited:
                continue
            ng = state.g + cost
            # Direction-change penalty on the same metal layer
            if state.prev is not None:
                prev_p = state.prev.point
                if prev_p.layer == p.layer == nb.layer:
                    dx_prev = p.x - prev_p.x
                    dy_prev = p.y - prev_p.y
                    dx_next = nb.x - p.x
                    dy_next = nb.y - p.y
                    if dx_prev != dx_next or dy_prev != dy_next:
                        ng += grid.config.bend_cost

            if ng < g_best.get(nb, math.inf):
                g_best[nb] = ng
                heapq.heappush(open_heap, _State(f=ng + best_h(nb), g=ng, point=nb, prev=state))

    return None   # no path found


# ---------------------------------------------------------------------------
# Path expansion: insert via cells when the layer changes
# ---------------------------------------------------------------------------

def _expand_path_with_vias(path: list[Point], config: RouterConfig) -> list[Point]:
    """
    When consecutive points change layer, insert the via cell between them.
    """
    if len(path) < 2:
        return path

    expanded: list[Point] = [path[0]]
    for i in range(1, len(path)):
        prev = path[i - 1]
        curr = path[i]
        if prev.layer != curr.layer:
            # Find the via layer that connects them
            for via in config.via_layers():
                lo_name, hi_name = via.connects_layers or (None, None)
                lo = config.get_layer(lo_name) if lo_name else None
                hi = config.get_layer(hi_name) if hi_name else None
                if lo and hi:
                    lo_idx, hi_idx = lo.index, hi.index
                    if {prev.layer, curr.layer} == {lo_idx, hi_idx}:
                        via_pt = Point(prev.x, prev.y, via.index)
                        expanded.append(via_pt)
                        break
        expanded.append(curr)
    return expanded


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

class ICRouter:
    """
    Sequential A* router for IC layouts.

    Usage
    -----
    router = ICRouter(config)
    router.add_blockage(Rect(3, 3, 5, 5, "metal1"))
    router.add_net(Net("net_A", [Point(0,0,0), Point(10,10,0)]))
    router.route_all()
    for net in router.nets:
        print(net.name, net.routed_path)
    """

    def __init__(self, config: RouterConfig):
        self.config = config
        self.grid = RoutingGrid(config)
        self.nets: list[Net] = []

    # ------------------------------------------------------------------
    # Setup API
    # ------------------------------------------------------------------

    def add_blockage(self, rect: Rect) -> None:
        self.grid.add_blockage(rect)

    def add_net(self, net: Net) -> None:
        self.nets.append(net)

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route_all(self) -> dict[str, bool]:
        """
        Route all nets in order.  Returns a dict {net_name: success}.
        """
        results: dict[str, bool] = {}
        for net in self.nets:
            ok = self._route_net(net)
            results[net.name] = ok
            if ok:
                self.grid.mark_occupied(net.routed_path)
        return results

    def _route_net(self, net: Net) -> bool:
        """
        Connect all pins of *net* using a greedy Steiner-tree approach.

        Sub-segments of the same net are NOT marked occupied until the whole
        net is finished (done by route_all).  This prevents same-net sub-paths
        from blocking each other and causing detour-induced shorts with other
        nets.  A* is also offered every cell already committed to this net as
        an additional start point so it can branch off anywhere on the partial
        tree, not only at pin positions.
        """
        if len(net.pins) < 2:
            return True  # nothing to route

        all_pins: set[Point] = set(net.pins)
        connected_pins: list[Point] = [net.pins[0]]
        unconnected: list[Point] = list(net.pins[1:])
        full_path: list[Point] = [net.pins[0]]
        # Cells already committed to this net (traversable by later segments)
        net_cells: set[Point] = {net.pins[0]}

        while unconnected:
            best_path: Optional[list[Point]] = None
            best_cost = math.inf
            best_target_idx = -1

            for target_idx, target in enumerate(unconnected):
                # Source candidates: all pin positions in the partial tree
                # PLUS every cell already routed for this net (enables
                # branching off any point on the partial Steiner tree).
                sources: list[Point] = list(net_cells)
                path = _astar(self.grid, sources, {target}, all_pins | net_cells)
                if path is not None:
                    cost = len(path)
                    if cost < best_cost:
                        best_cost = cost
                        best_path = path
                        best_target_idx = target_idx

            if best_path is None:
                print(f"[WARN] Net '{net.name}': could not connect all pins.")
                return False

            # Expand path to include via cells
            expanded = _expand_path_with_vias(best_path, self.config)
            full_path.extend(expanded[1:])   # skip duplicate start point
            net_cells.update(expanded)        # track for next iteration

            connected_pins.append(unconnected.pop(best_target_idx))

        net.routed_path = full_path
        return True

    # ------------------------------------------------------------------
    # DRC: detect short circuits (two different nets sharing a cell)
    # ------------------------------------------------------------------

    def check_shorts(self) -> list[tuple[str, str, Point]]:
        """
        Return list of (net1_name, net2_name, point) for every detected short.
        """
        cell_owner: dict[Point, str] = {}
        shorts: list[tuple[str, str, Point]] = []
        for net in self.nets:
            for p in net.routed_path:
                if p in cell_owner and cell_owner[p] != net.name:
                    shorts.append((cell_owner[p], net.name, p))
                else:
                    cell_owner[p] = net.name
        return shorts
