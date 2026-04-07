"""
IC Router — example usage.

Demonstrates:
  1. Default 2-layer config (metal1 H, via1, metal2 V)
  2. Adding blockage rectangles on metal1 and a full-layer block
  3. Routing three nets
  4. DRC short-circuit check
  5. ASCII visualisation of both metal layers
  6. Optional matplotlib plot
"""

from ic_router import (
    default_config, four_layer_config,
    ICRouter, Net, Point, Rect,
    LayerDef, LayerType, Direction, RouterConfig,
    print_all_layers, render_matplotlib,
)


# ---------------------------------------------------------------------------
# Helper: print a section header
# ---------------------------------------------------------------------------
def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Example 1 – 2-layer process, three nets, rectangular blockage
# ---------------------------------------------------------------------------
def example_two_layer():
    section("Example 1 – 2-layer process (metal1/via1/metal2)")

    cfg = default_config(grid_width=16, grid_height=12)
    router = ICRouter(cfg)

    # --- blockages ---
    # A solid metal1 obstacle in the middle of the chip
    router.add_blockage(Rect(5, 4, 8, 7, "metal1"))

    # --- nets ---
    # Pins are specified as Point(x, y, layer_index)
    # metal1 has layer index 0, metal2 has index 2
    router.add_net(Net("net_A", [Point(0, 0, 0), Point(15, 11, 0)]))
    router.add_net(Net("net_B", [Point(0, 11, 0), Point(15, 0, 0)]))
    router.add_net(Net("net_C", [Point(7, 0, 2), Point(7, 11, 2)]))

    # --- route ---
    results = router.route_all()
    for name, ok in results.items():
        print(f"  {name}: {'OK' if ok else 'FAILED'}")

    # --- DRC ---
    shorts = router.check_shorts()
    if shorts:
        print(f"\n  [DRC] {len(shorts)} short(s) detected!")
        for n1, n2, pt in shorts:
            print(f"    {n1} <-> {n2} at {pt}")
    else:
        print("\n  [DRC] No shorts detected.")

    # --- visualise ---
    print()
    print_all_layers(router)

    # Uncomment to get a matplotlib PNG:
    # render_matplotlib(router)


# ---------------------------------------------------------------------------
# Example 2 – 4-layer process, custom config, bus of 4 nets
# ---------------------------------------------------------------------------
def example_four_layer():
    section("Example 2 – 4-layer process (metal1…metal4)")

    cfg = four_layer_config(grid_width=20, grid_height=20)
    router = ICRouter(cfg)

    # Blockage on metal2 (index 2)
    router.add_blockage(Rect(8, 6, 11, 13, "metal2"))

    # A 4-net bus: pins on metal1 (idx 0) on the left, metal2 (idx 2) on the right
    for i in range(4):
        router.add_net(Net(f"bus[{i}]", [Point(0, i * 4 + 2, 0), Point(19, i * 4 + 2, 2)]))

    results = router.route_all()
    for name, ok in results.items():
        print(f"  {name}: {'OK' if ok else 'FAILED'}")

    shorts = router.check_shorts()
    print(f"\n  [DRC] {'No shorts.' if not shorts else f'{len(shorts)} short(s)!'}")

    print()
    print_all_layers(router)


# ---------------------------------------------------------------------------
# Example 3 – fully custom layer stack
# ---------------------------------------------------------------------------
def example_custom_layers():
    section("Example 3 – custom 3-layer stack with a dedicated BLOCK layer")

    # Build a config with an explicit BLOCK layer
    layers = [
        LayerDef("metal1", LayerType.METAL, 0, Direction.HORIZONTAL, color="blue"),
        LayerDef("via1",   LayerType.VIA,   1, Direction.BOTH,       color="cyan",
                 connects_layers=("metal1", "metal2")),
        LayerDef("metal2", LayerType.METAL, 2, Direction.VERTICAL,   color="red"),
        # A BLOCK layer blocks ALL routing layers wherever it appears
        LayerDef("nwell",  LayerType.BLOCK, 99, Direction.BOTH,      color="grey"),
    ]
    cfg = RouterConfig(
        grid_width=18,
        grid_height=14,
        layers=layers,
        via_cost=4.0,
        wire_cost=1.0,
        bend_cost=2.5,
    )

    router = ICRouter(cfg)

    # Blockage rectangle on the BLOCK layer → blocks all routing layers
    router.add_blockage(Rect(6, 5, 10, 9, "nwell"))

    router.add_net(Net("sig1", [Point(0, 2, 0), Point(17, 2, 0)]))
    router.add_net(Net("sig2", [Point(0, 11, 2), Point(17, 11, 2)]))
    router.add_net(Net("sig3", [Point(3, 0, 0), Point(3, 13, 2)]))

    results = router.route_all()
    for name, ok in results.items():
        print(f"  {name}: {'OK' if ok else 'FAILED'}")

    shorts = router.check_shorts()
    print(f"\n  [DRC] {'No shorts.' if not shorts else f'{len(shorts)} short(s)!'}")

    print()
    print_all_layers(router)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    example_two_layer()
    example_four_layer()
    example_custom_layers()
