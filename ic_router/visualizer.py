"""
ASCII + optional matplotlib visualizer for the IC router.
"""

from .config import RouterConfig, LayerType
from .grid import RoutingGrid, Point, Net, Rect
from .router import ICRouter

# Layer-index → single character for ASCII art
_LAYER_CHAR = {
    0: "1",   # metal1
    1: "V",   # via1
    2: "2",   # metal2
    3: "W",   # via2
    4: "3",   # metal3
    5: "X",   # via3
    6: "4",   # metal4
}


def ascii_render(router: ICRouter, layer_index: int = 0) -> str:
    """
    Return an ASCII grid showing one layer.

    Legend:
      '#' – blocked cell
      '.' – free cell
      '1','2',… – wire on metal layer N
      'V','W',… – via
      'P' – pin
    """
    grid = router.grid
    W, H = grid.config.grid_width, grid.config.grid_height

    # Collect wire cells per (x,y) on this layer
    wire_cells: dict[tuple[int, int], str] = {}
    for net in router.nets:
        for p in net.routed_path:
            if p.layer == layer_index:
                wire_cells[(p.x, p.y)] = _LAYER_CHAR.get(layer_index, "?")

    # Collect pin locations on this layer
    pin_cells: set[tuple[int, int]] = set()
    for net in router.nets:
        for pin in net.pins:
            if pin.layer == layer_index:
                pin_cells.add((pin.x, pin.y))

    rows = []
    rows.append(f"  Layer index {layer_index} "
                f"({router.config.get_layer_by_index(layer_index).name if router.config.get_layer_by_index(layer_index) else '?'})")
    rows.append("  " + "".join(str(x % 10) for x in range(W)))
    rows.append("  " + "-" * W)

    for y in range(H - 1, -1, -1):   # top-to-bottom display
        row_chars = []
        for x in range(W):
            if layer_index in grid.blocked and grid.blocked[layer_index][x][y]:
                row_chars.append("#")
            elif (x, y) in pin_cells:
                row_chars.append("P")
            elif (x, y) in wire_cells:
                row_chars.append(wire_cells[(x, y)])
            else:
                row_chars.append(".")
        rows.append(f"{y:2}|{''.join(row_chars)}")

    return "\n".join(rows)


def print_all_layers(router: ICRouter) -> None:
    for layer in router.config.metal_layers():
        print(ascii_render(router, layer.index))
        print()


def render_matplotlib(router: ICRouter, layer_index: int | None = None) -> None:
    """
    Render all nets on all metal layers using matplotlib.
    Each layer gets its own color.  Vias are shown as small squares.
    Blockages are grey rectangles.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[visualizer] matplotlib not installed — skipping plot")
        return

    cfg = router.config
    grid = router.grid
    W, H = cfg.grid_width, cfg.grid_height

    fig, ax = plt.subplots(figsize=(max(8, W // 2), max(8, H // 2)))
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(-0.5, H - 0.5)
    ax.set_aspect("equal")
    ax.set_title("IC Router result")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(True, color="lightgrey", linewidth=0.4)

    # Draw blockages (all layers shown as dark grey)
    for layer_def in cfg.metal_layers():
        li = layer_def.index
        if li not in grid.blocked:
            continue
        for x in range(W):
            for y in range(H):
                if grid.blocked[li][x][y]:
                    ax.add_patch(mpatches.Rectangle(
                        (x - 0.45, y - 0.45), 0.9, 0.9,
                        color="dimgray", zorder=1,
                    ))

    # Color map: net index → color
    import itertools
    _COLORS = itertools.cycle([
        "tab:blue", "tab:red", "tab:green", "tab:orange",
        "tab:purple", "tab:brown", "tab:pink", "tab:cyan",
    ])
    net_colors = {net.name: next(_COLORS) for net in router.nets}

    # Draw routed wires
    for net in router.nets:
        color = net_colors[net.name]
        path = net.routed_path
        if not path:
            continue

        # Group consecutive points by layer for line drawing
        seg_x, seg_y = [path[0].x], [path[0].y]
        prev = path[0]
        for p in path[1:]:
            if p.layer == prev.layer and cfg.get_layer_by_index(p.layer) and \
               cfg.get_layer_by_index(p.layer).layer_type == LayerType.METAL:
                seg_x.append(p.x)
                seg_y.append(p.y)
            else:
                if len(seg_x) > 1:
                    ax.plot(seg_x, seg_y, color=color, linewidth=2, zorder=3)
                # Draw via as a square
                ldef = cfg.get_layer_by_index(p.layer)
                if ldef and ldef.layer_type == LayerType.VIA:
                    ax.add_patch(mpatches.Rectangle(
                        (p.x - 0.25, p.y - 0.25), 0.5, 0.5,
                        color=color, zorder=4,
                    ))
                seg_x, seg_y = [p.x], [p.y]
            prev = p
        if len(seg_x) > 1:
            ax.plot(seg_x, seg_y, color=color, linewidth=2, zorder=3)

    # Draw pins
    for net in router.nets:
        color = net_colors[net.name]
        for pin in net.pins:
            ax.plot(pin.x, pin.y, marker="s", markersize=8,
                    color=color, zorder=5)
            ax.text(pin.x + 0.1, pin.y + 0.1, net.name,
                    fontsize=6, color=color, zorder=6)

    # Legend
    legend_handles = [
        mpatches.Patch(color=net_colors[net.name], label=net.name)
        for net in router.nets
    ]
    legend_handles.append(mpatches.Patch(color="dimgray", label="blockage"))
    ax.legend(handles=legend_handles, loc="upper right", fontsize=7)

    plt.tight_layout()
    plt.savefig("ic_router_result.png", dpi=120)
    print("[visualizer] saved ic_router_result.png")
    plt.show()
