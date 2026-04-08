"""
Generate a demo GDSII file with pins and blockages.

Layout (20 µm × 16 µm grid, 1 µm pitch):

  Nets to connect (same label text = same net):
    VDD   – 3 pins scattered across the chip  (metal1, metal2)
    GND   – 2 pins on opposite corners        (metal1)
    sig_A – 2 pins, one on each metal layer   (metal1, metal2)
    sig_B – 2 pins on metal2                  (metal2)
    clk   – 3 pins                            (metal1, metal2)

  Blockages (layer 20):
    - A 3×4 µm rectangle in the centre
    - A thin 1×6 µm bar near the right edge

GDS layer convention:
  layer 1  dt 0 → metal1 routing
  layer 2  dt 0 → via1
  layer 3  dt 0 → metal2 routing
  layer 10 dt 0 → pin labels on metal1  (text; router reads net name)
  layer 11 dt 0 → pin labels on metal2
  layer 20 dt 0 → blockage geometry
"""

from pathlib import Path
import gdstk


# ---------------------------------------------------------------------------
# Layer numbers
# ---------------------------------------------------------------------------
METAL1_LAYER  = 1
VIA1_LAYER    = 2
METAL2_LAYER  = 3
PIN_M1_LAYER  = 10      # pin labels that sit on metal1
PIN_M2_LAYER  = 11      # pin labels that sit on metal2
BLOCK_LAYER   = 20

PIN_DT        = 0       # datatype for pin labels
ROUTING_DT    = 0       # datatype for routing shapes


def make_demo_gds(output_path: str | Path = "demo.gds") -> Path:
    output_path = Path(output_path)

    lib  = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")

    # ------------------------------------------------------------------
    # Helper: add a pin marker + label
    #   routing_layer – GDS routing layer the pin lives on
    #   pin_layer     – dedicated pin-label layer (10 for M1, 11 for M2)
    #   x, y          – position in µm (integer grid coordinates)
    #   name          – net name (label text)
    # ------------------------------------------------------------------
    def add_pin(routing_layer: int, pin_layer: int,
                x: float, y: float, name: str) -> None:
        # Small filled square as a visual marker on the routing layer
        cell.add(gdstk.rectangle(
            (x - 0.4, y - 0.4), (x + 0.4, y + 0.4),
            layer=routing_layer, datatype=ROUTING_DT,
        ))
        # Text label on the per-metal pin layer
        cell.add(gdstk.Label(
            name, (x, y),
            layer=pin_layer, texttype=PIN_DT,
        ))

    # ------------------------------------------------------------------
    # Pins  (x, y in µm — grid pitch is 1 µm so these are also grid coords)
    # Each call: add_pin(routing_layer, pin_label_layer, x, y, net_name)
    # ------------------------------------------------------------------

    # VDD  – three pins (two on metal1, one on metal2)
    add_pin(METAL1_LAYER, PIN_M1_LAYER,  1,  1, "VDD")
    add_pin(METAL1_LAYER, PIN_M1_LAYER, 18,  1, "VDD")
    add_pin(METAL2_LAYER, PIN_M2_LAYER,  9, 15, "VDD")

    # GND  – two pins on metal1
    add_pin(METAL1_LAYER, PIN_M1_LAYER,  1, 14, "GND")
    add_pin(METAL1_LAYER, PIN_M1_LAYER, 18, 14, "GND")

    # sig_A – cross-layer: metal1 on the left, metal2 on the right
    add_pin(METAL1_LAYER, PIN_M1_LAYER,  1,  8, "sig_A")
    add_pin(METAL2_LAYER, PIN_M2_LAYER, 18,  8, "sig_A")

    # sig_B – both on metal2
    add_pin(METAL2_LAYER, PIN_M2_LAYER,  1,  5, "sig_B")
    add_pin(METAL2_LAYER, PIN_M2_LAYER, 18,  5, "sig_B")

    # clk  – three pins on mixed layers (no overlap with VDD)
    add_pin(METAL1_LAYER, PIN_M1_LAYER,  5,  0, "clk")
    add_pin(METAL2_LAYER, PIN_M2_LAYER, 14,  0, "clk")
    add_pin(METAL2_LAYER, PIN_M2_LAYER, 14, 15, "clk")

    # ------------------------------------------------------------------
    # Blockages (layer 20)
    # ------------------------------------------------------------------
    # Central obstacle  7–10 µm × 6–10 µm
    cell.add(gdstk.rectangle(
        (7, 6), (10, 10),
        layer=BLOCK_LAYER, datatype=0,
    ))
    # Thin vertical bar  15–16 µm × 3–9 µm
    cell.add(gdstk.rectangle(
        (15, 3), (16, 9),
        layer=BLOCK_LAYER, datatype=0,
    ))

    lib.write_gds(str(output_path))
    print(f"[make_demo_gds] wrote {output_path}")
    return output_path


if __name__ == "__main__":
    make_demo_gds()
