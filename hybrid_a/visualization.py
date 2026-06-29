import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D


# -----------------------------------------------------------------------
# Path smoothing (simple moving-average on x, y)
# -----------------------------------------------------------------------
def smooth_path(path, window=5, iterations=3):
    if path is None or len(path) < window + 2:
        return path
    pts = np.array([(p[0], p[1]) for p in path], dtype=float)
    thetas = [p[2] for p in path]
    for _ in range(iterations):
        smoothed = pts.copy()
        for i in range(1, len(pts) - 1):
            lo = max(0, i - window // 2)
            hi = min(len(pts), i + window // 2 + 1)
            smoothed[i] = pts[lo:hi].mean(axis=0)
        pts = smoothed
    return [(pts[i, 0], pts[i, 1], thetas[i]) for i in range(len(pts))]


# -----------------------------------------------------------------------
# Draw one truck footprint
# -----------------------------------------------------------------------
def draw_truck(ax, x, y, theta, vehicle,
               body_color='#1565C0', wheel_color='#212121',
               alpha=1.0, zorder=5):
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    def to_world(lx, ly):
        return (x + lx * cos_t - ly * sin_t,
                y + lx * sin_t + ly * cos_t)

    hw     = vehicle.width / 2.0
    front  = vehicle.wheelbase + vehicle.front_overhang
    rear   = -vehicle.rear_overhang
    length = front - rear

    # ---- Truck body ------------------------------------------------
    origin = to_world(rear, -hw)
    body = patches.Rectangle(
        origin, length, vehicle.width,
        angle=math.degrees(theta),
        rotation_point='xy',
        linewidth=1.2,
        edgecolor='white',
        facecolor=body_color,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(body)

    # ---- Cab (front portion) ----------------------------------------
    cab_length = 1.8
    cab_origin = to_world(front - cab_length, -hw)
    cab = patches.Rectangle(
        cab_origin, cab_length, vehicle.width,
        angle=math.degrees(theta),
        rotation_point='xy',
        linewidth=0,
        facecolor='#0D47A1',
        alpha=alpha,
        zorder=zorder + 1,
    )
    ax.add_patch(cab)

    # ---- Windshield line --------------------------------------------
    ws_inner = 0.2
    ws0 = to_world(front - ws_inner, -hw + 0.25)
    ws1 = to_world(front - ws_inner,  hw - 0.25)
    ax.plot([ws0[0], ws1[0]], [ws0[1], ws1[1]],
            color='#90CAF9', lw=1.2, alpha=alpha, zorder=zorder + 2)

    # ---- Wheels (4 rectangles) -------------------------------------
    wheel_l = 1.0
    wheel_w = 0.4
    wheel_offsets = [
        (vehicle.wheelbase * 0.85,  hw),   # front-left
        (vehicle.wheelbase * 0.85, -hw),   # front-right
        (0.0,  hw),                         # rear-left
        (0.0, -hw),                         # rear-right
    ]
    for (wlx, wly) in wheel_offsets:
        worigin = to_world(wlx - wheel_l / 2, wly - wheel_w / 2 * np.sign(wly))
        wheel = patches.Rectangle(
            worigin, wheel_l, wheel_w * np.sign(wly) if wly != 0 else wheel_w,
            angle=math.degrees(theta),
            rotation_point='xy',
            linewidth=0,
            facecolor=wheel_color,
            alpha=alpha,
            zorder=zorder + 2,
        )
        ax.add_patch(wheel)

    # ---- Direction arrow (heading) ----------------------------------
    arrow_start = to_world((rear + front) / 2, 0)
    arrow_end   = to_world((rear + front) / 2 + 2.0, 0)
    ax.annotate(
        '', xy=arrow_end, xytext=arrow_start,
        arrowprops=dict(arrowstyle='->', color='white', lw=1.5),
        zorder=zorder + 3,
    )


# -----------------------------------------------------------------------
# Main plotting function
# -----------------------------------------------------------------------
def plot_map(grid_map, path, start, goal, vehicle=None):
    fig, ax = plt.subplots(figsize=(10, 10))
    fig.patch.set_facecolor('#0F1923')
    ax.set_facecolor('#0F1923')

    # ---- Obstacle map -----------------------------------------------
    obstacle_img = np.zeros((*grid_map.grid.shape, 4))
    obstacle_mask = grid_map.grid.T == 1
    obstacle_img[obstacle_mask] = [0.85, 0.22, 0.22, 1.0]   # red obstacles
    obstacle_img[~obstacle_mask] = [0.08, 0.13, 0.18, 1.0]  # dark blue bg
    ax.imshow(obstacle_img, origin='lower', zorder=1)

    # ---- Grid lines (subtle) ----------------------------------------
    for i in range(0, grid_map.width + 1, 10):
        ax.axvline(i - 0.5, color='#1E2D3A', lw=0.4, zorder=2)
        ax.axhline(i - 0.5, color='#1E2D3A', lw=0.4, zorder=2)

    # ---- Smoothed path ----------------------------------------------
    smoothed = smooth_path(path) if path else None

    if smoothed:
        px = [p[0] for p in smoothed]
        py = [p[1] for p in smoothed]
        # Shadow
        ax.plot(px, py, color='#00E5FF', lw=5, alpha=0.15, zorder=3)
        # Core line
        ax.plot(px, py, color='#00E5FF', lw=1.8, alpha=0.85,
                linestyle='--', dashes=(6, 4), zorder=3)

    # ---- Truck snapshots along path ---------------------------------
    if smoothed and vehicle:
        n_snaps = 6
        indices = [int(i * (len(smoothed) - 1) / n_snaps)
                   for i in range(1, n_snaps)]
        for idx in indices:
            draw_truck(ax,
                       smoothed[idx][0], smoothed[idx][1], smoothed[idx][2],
                       vehicle,
                       body_color='#1565C0',
                       alpha=0.35,
                       zorder=4)

    # ---- Start truck (green) ----------------------------------------
    if vehicle:
        draw_truck(ax, start[0], start[1], start[2], vehicle,
                   body_color='#2E7D32', alpha=0.95, zorder=6)

    # ---- Goal truck (red) -------------------------------------------
    goal_theta = goal[2] if len(goal) == 3 else start[2]
    if vehicle:
        draw_truck(ax, goal[0], goal[1], goal_theta, vehicle,
                   body_color='#B71C1C', alpha=0.95, zorder=6)

    # ---- Start / Goal markers ---------------------------------------
    ax.plot(start[0], start[1], 'o', color='#69F0AE',
            ms=8, zorder=7, label='Start')
    ax.plot(goal[0], goal[1], 'o', color='#FF5252',
            ms=8, zorder=7, label='Goal')

    # ---- Legend / labels --------------------------------------------
    legend_elements = [
        Line2D([0], [0], color='#69F0AE', marker='o', lw=0,
               markersize=8, label='Start'),
        Line2D([0], [0], color='#FF5252', marker='o', lw=0,
               markersize=8, label='Goal'),
        Line2D([0], [0], color='#00E5FF', lw=2,
               linestyle='--', label='Planned path'),
    ]
    legend = ax.legend(handles=legend_elements, loc='upper left',
                       framealpha=0.3, facecolor='#0F1923',
                       edgecolor='#334455', labelcolor='white',
                       fontsize=10)

    ax.set_title('Hybrid A*  —  Truck Path Planning',
                 color='white', fontsize=14, pad=14, fontweight='bold')
    ax.tick_params(colors='#607D8B')
    for spine in ax.spines.values():
        spine.set_edgecolor('#1E2D3A')

    ax.set_xlim(-1, grid_map.width)
    ax.set_ylim(-1, grid_map.height)
    ax.set_aspect('equal')

    plt.tight_layout()
    
    plt.show()
    print("Plot saved → hybrid_astar_result.png")