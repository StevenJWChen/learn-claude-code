"""
GDS ↔ Router bridge
====================
Reads a GDSII file, extracts pin labels, groups same-name pins into nets,
routes them with the IC router, and writes the routed wires back to a new
GDSII file.

Pin convention (matches the sample GDS generator in make_demo_gds.py):
  - A pin is a gdstk.Label on a "pin layer"
  - The label text is the net name
  - The label origin is the pin location (in user units, e.g. µm)
  - A small rectangle on the same layer marks the pin area (optional)

Layer-to-router mapping is supplied via a LayerMap dict:
  { (gds_layer, gds_datatype): router_layer_name, ... }
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import gdstk

from .config import RouterConfig, LayerType, default_config
from .grid import Point, Rect, Net
from .router import ICRouter


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class GDSPin:
    net_name: str
    x_um: float          # position in µm
    y_um: float
    gds_layer: int
    gds_datatype: int
    router_layer: int    # resolved router layer index


@dataclass
class LayerMap:
    """
    Bidirectional mapping between GDS (layer, datatype) pairs and
    router layer names, plus the grid pitch used to discretise coordinates.
    """
    pitch_um: float = 1.0           # µm per grid cell
    origin_x_um: float = 0.0        # GDS origin → grid (0,0)
    origin_y_um: float = 0.0

    # (gds_layer, gds_datatype) → router layer name
    routing_layers: dict[tuple[int, int], str] = field(default_factory=dict)

    # GDS (layer, datatype) used to store routed wires in the output file
    # router layer name → (gds_layer, gds_datatype)
    output_layers: dict[str, tuple[int, int]] = field(default_factory=dict)

    # GDS layers that carry pin labels
    pin_layers: set[tuple[int, int]] = field(default_factory=set)

    # GDS layers considered permanent blockages
    block_layers: set[tuple[int, int]] = field(default_factory=set)

    def um_to_grid(self, x_um: float, y_um: float) -> tuple[int, int]:
        gx = round((x_um - self.origin_x_um) / self.pitch_um)
        gy = round((y_um - self.origin_y_um) / self.pitch_um)
        return gx, gy

    def grid_to_um(self, gx: int, gy: int) -> tuple[float, float]:
        x = self.origin_x_um + gx * self.pitch_um
        y = self.origin_y_um + gy * self.pitch_um
        return x, y


# ---------------------------------------------------------------------------
# Default layer map matching the sample GDS (make_demo_gds.py)
# ---------------------------------------------------------------------------

def default_layer_map(pitch_um: float = 1.0,
                      origin_x_um: float = 0.0,
                      origin_y_um: float = 0.0) -> LayerMap:
    """
    GDS layer convention used by make_demo_gds.py:
      layer 1, dt 0  → metal1  (router index 0)
      layer 2, dt 0  → via1    (router index 1)  [vias written back]
      layer 3, dt 0  → metal2  (router index 2)
      layer 10, dt 0 → pin labels on metal1
      layer 11, dt 0 → pin labels on metal2
      layer 20, dt 0 → blockage geometry
    """
    return LayerMap(
        pitch_um=pitch_um,
        origin_x_um=origin_x_um,
        origin_y_um=origin_y_um,
        routing_layers={
            (1,  0): "metal1",
            (3,  0): "metal2",
            # Pin-label layers mapped to their routing layer so the bridge
            # knows which router layer each pin lives on:
            (10, 0): "metal1",
            (11, 0): "metal2",
        },
        output_layers={
            "metal1": (1, 0),
            "via1":   (2, 0),
            "metal2": (3, 0),
        },
        pin_layers={(10, 0), (11, 0)},
        block_layers={(20, 0)},
    )


# ---------------------------------------------------------------------------
# GDS reader
# ---------------------------------------------------------------------------

def read_gds(
    gds_path: str | Path,
    layer_map: LayerMap,
    router_cfg: RouterConfig,
) -> tuple[ICRouter, list[GDSPin], gdstk.Library]:
    """
    Read *gds_path*, extract pins and blockages, return a configured
    ICRouter ready to call route_all(), the list of GDSPins found, and
    the original gdstk.Library (for later output enrichment).
    """
    lib = gdstk.read_gds(str(gds_path))
    top_cells = lib.top_level()
    if not top_cells:
        raise ValueError("GDS has no top-level cell")
    top = top_cells[0]

    router = ICRouter(router_cfg)

    # --- collect pins from labels on pin layers ---
    pins: list[GDSPin] = []
    for label in top.labels:
        ld = (label.layer, label.texttype)
        if ld not in layer_map.pin_layers:
            continue

        # The pin-label layer encodes which routing layer the pin lives on.
        # e.g. (10, 0) → "metal1",  (11, 0) → "metal2"
        router_layer_name = layer_map.routing_layers.get(ld)
        if router_layer_name is None:
            # Fallback: try with datatype 0
            router_layer_name = layer_map.routing_layers.get(
                (label.layer, 0),
                list(router_cfg.metal_layers())[0].name,
            )
        router_layer_def = router_cfg.get_layer(router_layer_name)
        if router_layer_def is None:
            continue

        gx, gy = layer_map.um_to_grid(label.origin[0], label.origin[1])
        gx = max(0, min(gx, router_cfg.grid_width - 1))
        gy = max(0, min(gy, router_cfg.grid_height - 1))

        pins.append(GDSPin(
            net_name=label.text,
            x_um=label.origin[0],
            y_um=label.origin[1],
            gds_layer=label.layer,
            gds_datatype=label.texttype,
            router_layer=router_layer_def.index,
        ))

    # --- collect blockages from rectangles on block layers ---
    for poly in top.polygons:
        ld = (poly.layer, poly.datatype)
        if ld not in layer_map.block_layers:
            continue
        bbox = poly.bounding_box()   # ((x_min,y_min),(x_max,y_max))
        (x1_um, y1_um), (x2_um, y2_um) = bbox
        gx1, gy1 = layer_map.um_to_grid(x1_um, y1_um)
        gx2, gy2 = layer_map.um_to_grid(x2_um, y2_um)
        # Block on all routing layers (use first metal as proxy — the router
        # will apply it to all layers because we pass every metal layer name)
        for metal in router_cfg.metal_layers():
            router.add_blockage(Rect(
                min(gx1, gx2), min(gy1, gy2),
                max(gx1, gx2), max(gy1, gy2),
                metal.name,
            ))

    # --- group pins by net name → create Net objects ---
    nets_map: dict[str, list[GDSPin]] = {}
    for pin in pins:
        nets_map.setdefault(pin.net_name, []).append(pin)

    for net_name, net_pins in nets_map.items():
        router_pins = [
            Point(
                max(0, min(p.x_um.__round__(), router_cfg.grid_width - 1)),
                max(0, min(p.y_um.__round__(), router_cfg.grid_height - 1)),
                p.router_layer,
            )
            for p in net_pins
        ]
        # Recalculate using the layer map for proper grid conversion
        router_pins = []
        for p in net_pins:
            gx, gy = layer_map.um_to_grid(p.x_um, p.y_um)
            gx = max(0, min(gx, router_cfg.grid_width - 1))
            gy = max(0, min(gy, router_cfg.grid_height - 1))
            router_pins.append(Point(gx, gy, p.router_layer))

        router.add_net(Net(net_name, router_pins))

    return router, pins, lib


# ---------------------------------------------------------------------------
# GDS writer — append routed wires to the top cell
# ---------------------------------------------------------------------------

def write_routed_gds(
    router: ICRouter,
    layer_map: LayerMap,
    input_lib: gdstk.Library,
    output_path: str | Path,
) -> None:
    """
    Take the routed paths from *router*, convert them back to µm
    coordinates, and write path/polygon geometry into a new GDS file.
    Each wire segment becomes a gdstk.Path; each via becomes a small square.
    """
    top = input_lib.top_level()[0]
    cfg = router.config

    VIA_HALF = layer_map.pitch_um * 0.3     # via square half-size

    for net in router.nets:
        if not net.routed_path:
            continue

        path = net.routed_path
        prev = path[0]

        for curr in path[1:]:
            layer_def = cfg.get_layer_by_index(curr.layer)
            if layer_def is None:
                prev = curr
                continue

            out_ld = layer_map.output_layers.get(layer_def.name)
            if out_ld is None:
                prev = curr
                continue

            gds_layer, gds_dt = out_ld

            if layer_def.layer_type == LayerType.VIA:
                # Draw a small square for the via
                x_um, y_um = layer_map.grid_to_um(curr.x, curr.y)
                top.add(gdstk.rectangle(
                    (x_um - VIA_HALF, y_um - VIA_HALF),
                    (x_um + VIA_HALF, y_um + VIA_HALF),
                    layer=gds_layer,
                    datatype=gds_dt,
                ))
            else:
                # Draw a wire segment from prev to curr
                if prev.layer == curr.layer:
                    x0, y0 = layer_map.grid_to_um(prev.x, prev.y)
                    x1, y1 = layer_map.grid_to_um(curr.x, curr.y)
                    wire_width = layer_map.pitch_um * 0.4
                    gpath = gdstk.FlexPath(
                        [(x0, y0)],
                        wire_width,
                        layer=gds_layer,
                        datatype=gds_dt,
                    )
                    gpath.segment((x1, y1))
                    top.add(gpath)

            prev = curr

    input_lib.write_gds(str(output_path))
    print(f"[gds_bridge] wrote routed GDS → {output_path}")
