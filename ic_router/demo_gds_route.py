"""
Demo: read a GDS file, connect same-name pins, write routed GDS.

Usage
-----
  python -m ic_router.demo_gds_route                   # uses built-in demo.gds
  python -m ic_router.demo_gds_route my_layout.gds     # your own file
  python -m ic_router.demo_gds_route my_layout.gds --pitch 0.5

The script:
  1. Generates (or reads) a GDSII file with labelled pins.
  2. Reads all pin labels — pins with the same text are in the same net.
  3. Adds blockages from the block layer geometry.
  4. Routes each net with the A* multi-layer router.
  5. Writes the original geometry + routed wires to  <input>_routed.gds
  6. Prints an ASCII visualisation for every metal layer.
"""

import argparse
import sys
from pathlib import Path

from .make_demo_gds import make_demo_gds
from .gds_bridge import read_gds, write_routed_gds, default_layer_map
from .config import default_config
from .visualizer import print_all_layers, render_matplotlib


def run(gds_input: Path, pitch_um: float = 1.0, plot: bool = False) -> None:
    # ------------------------------------------------------------------ #
    # 1. Load GDS                                                          #
    # ------------------------------------------------------------------ #
    print(f"\n[demo] reading GDS: {gds_input}")

    # Inspect the file to choose a grid that fits the bounding box
    import gdstk
    lib_peek = gdstk.read_gds(str(gds_input))
    top_peek = lib_peek.top_level()[0]
    bb = top_peek.bounding_box()
    if bb is None:
        print("[demo] WARNING: empty cell bounding box, using default 20×16 grid")
        grid_w, grid_h = 20, 16
        orig_x = orig_y = 0.0
    else:
        (x_min, y_min), (x_max, y_max) = bb
        # Snap origin to the nearest integer grid point at or below min
        import math as _math
        orig_x = _math.floor(x_min / pitch_um) * pitch_um
        orig_y = _math.floor(y_min / pitch_um) * pitch_um
        grid_w = int((x_max - orig_x) / pitch_um) + 2   # +2 margin
        grid_h = int((y_max - orig_y) / pitch_um) + 2

    print(f"[demo] grid: {grid_w} × {grid_h}  pitch={pitch_um} µm  "
          f"origin=({orig_x},{orig_y}) µm")

    layer_map = default_layer_map(
        pitch_um=pitch_um,
        origin_x_um=orig_x,
        origin_y_um=orig_y,
    )
    router_cfg = default_config(grid_width=grid_w, grid_height=grid_h)

    router, pins, original_lib = read_gds(gds_input, layer_map, router_cfg)

    # ------------------------------------------------------------------ #
    # 2. Report pins found                                                 #
    # ------------------------------------------------------------------ #
    from collections import defaultdict
    by_net: dict[str, list] = defaultdict(list)
    for p in pins:
        by_net[p.net_name].append(p)

    print(f"\n[demo] found {len(pins)} pins in {len(by_net)} nets:")
    for net_name, plist in sorted(by_net.items()):
        coords = ", ".join(
            f"({p.x_um:.1f},{p.y_um:.1f}) L{p.router_layer}"
            for p in plist
        )
        print(f"       {net_name:10s} [{len(plist)} pins] → {coords}")

    # ------------------------------------------------------------------ #
    # 3. Route                                                             #
    # ------------------------------------------------------------------ #
    print("\n[demo] routing …")
    results = router.route_all()
    ok_count  = sum(1 for v in results.values() if v)
    fail_count = len(results) - ok_count
    for net_name, ok in sorted(results.items()):
        status = "OK" if ok else "FAILED"
        path_len = len(router.nets[[n.name for n in router.nets].index(net_name)].routed_path) if ok else 0
        print(f"       {net_name:10s}: {status}  ({path_len} cells)")

    print(f"\n[demo] routing complete — {ok_count} OK, {fail_count} FAILED")

    # ------------------------------------------------------------------ #
    # 4. DRC                                                               #
    # ------------------------------------------------------------------ #
    shorts = router.check_shorts()
    if shorts:
        print(f"\n[DRC]  {len(shorts)} SHORT(S) detected!")
        for n1, n2, pt in shorts:
            print(f"       {n1} <-> {n2}  at {pt}")
    else:
        print("[DRC]  No shorts detected.")

    # ------------------------------------------------------------------ #
    # 5. ASCII visualisation                                               #
    # ------------------------------------------------------------------ #
    print()
    print_all_layers(router)

    # ------------------------------------------------------------------ #
    # 6. Write routed GDS                                                  #
    # ------------------------------------------------------------------ #
    out_path = gds_input.with_name(gds_input.stem + "_routed.gds")
    write_routed_gds(router, layer_map, original_lib, out_path)

    # ------------------------------------------------------------------ #
    # 7. Optional matplotlib plot                                          #
    # ------------------------------------------------------------------ #
    if plot:
        render_matplotlib(router)


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Route a GDS file by connecting same-name pins."
    )
    parser.add_argument(
        "gds_file", nargs="?", default=None,
        help="Input GDS file (omit to auto-generate demo.gds)",
    )
    parser.add_argument(
        "--pitch", type=float, default=1.0,
        help="Grid pitch in µm (default 1.0)",
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Show matplotlib visualisation after routing",
    )
    args = parser.parse_args()

    if args.gds_file is None:
        gds_path = Path("demo.gds")
        make_demo_gds(gds_path)
    else:
        gds_path = Path(args.gds_file)
        if not gds_path.exists():
            print(f"[error] file not found: {gds_path}", file=sys.stderr)
            sys.exit(1)

    run(gds_path, pitch_um=args.pitch, plot=args.plot)


if __name__ == "__main__":
    main()
