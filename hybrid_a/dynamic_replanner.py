"""
╔══════════════════════════════════════════════════╗
║   HYBRID A* — DYNAMIC REPLANNING (Phase 8)       ║
║   Click map → drop obstacle → truck replans      ║
╚══════════════════════════════════════════════════╝

Controls
────────
  Left-click   : drop a 10×10 obstacle, trigger replan
  Right-click  : erase obstacle at cursor
  R            : reset all dynamic obstacles
  Space        : animate truck along current path
  Q / Esc      : quit
"""

import math
import heapq
import threading
import time

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrow
from scipy.ndimage import binary_dilation

# ══════════════════════════════════════════════════════════
# MAP
# ══════════════════════════════════════════════════════════
class GridMap:
    def __init__(self, width=200, height=200, safety_margin=1):
        self.width  = width
        self.height = height
        self.safety_margin = safety_margin
        self.grid   = np.zeros((width, height), dtype=np.uint8)
        self._inflated = None

    def add_obstacle(self, x1, y1, x2, y2):
        x1=max(0,x1); y1=max(0,y1)
        x2=min(self.width,x2); y2=min(self.height,y2)
        self.grid[x1:x2, y1:y2] = 1
        self._inflated = None

    def remove_obstacle(self, x1, y1, x2, y2):
        x1=max(0,x1); y1=max(0,y1)
        x2=min(self.width,x2); y2=min(self.height,y2)
        self.grid[x1:x2, y1:y2] = 0
        self._inflated = None

    def _build_inflated(self):
        if self.safety_margin > 0:
            struct = np.ones((2*self.safety_margin+1,
                              2*self.safety_margin+1), dtype=bool)
            self._inflated = binary_dilation(
                self.grid.astype(bool), structure=struct).astype(np.uint8)
        else:
            self._inflated = self.grid.copy()

    def is_obstacle(self, x, y):
        if self._inflated is None:
            self._build_inflated()
        x, y = int(x), int(y)
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return True
        return self._inflated[x, y] == 1

    def get_inflated(self):
        if self._inflated is None:
            self._build_inflated()
        return self._inflated


# ══════════════════════════════════════════════════════════
# VEHICLE
# ══════════════════════════════════════════════════════════
class Vehicle:
    def __init__(self):
        self.wheelbase      = 4.5
        self.width          = 2.2
        self.front_overhang = 1.2
        self.rear_overhang  = 1.0
        self.length         = self.rear_overhang + self.wheelbase + self.front_overhang
        self.max_steer      = math.radians(30)
        self.step           = 2.0

    def move(self, x, y, theta, steer, direction):
        s = self.step if direction == 1 else -self.step
        xn = x + s * math.cos(theta)
        yn = y + s * math.sin(theta)
        tn = theta + (s / self.wheelbase) * math.tan(steer)
        tn = (tn + math.pi) % (2 * math.pi) - math.pi
        return xn, yn, tn

    def get_corners(self, x, y, theta):
        c, s = math.cos(theta), math.sin(theta)
        hw    = self.width / 2
        front = self.wheelbase + self.front_overhang
        rear  = -self.rear_overhang
        pts = [(front, hw),(front,-hw),(rear,-hw),(rear, hw)]
        return [(x + lx*c - ly*s, y + lx*s + ly*c) for lx,ly in pts]

    def get_footprint_cells(self, x, y, theta, margin=0.5):
        c, s = math.cos(theta), math.sin(theta)
        hw    = self.width / 2 + margin
        front = self.wheelbase + self.front_overhang + margin
        rear  = -self.rear_overhang - margin
        nl = max(3, int((front - rear) / 0.8) + 1)
        nw = max(3, int(2 * hw / 0.8) + 1)
        cells = set()
        for i in range(nl):
            lx = rear + (front - rear) * i / (nl - 1)
            for j in range(nw):
                ly = -hw + 2 * hw * j / (nw - 1)
                cells.add((int(x + lx*c - ly*s),
                           int(y + lx*s + ly*c)))
        return list(cells)


# ══════════════════════════════════════════════════════════
# PLANNER
# ══════════════════════════════════════════════════════════
class Node:
    __slots__ = ('x','y','theta','cost','parent')
    def __init__(self, x, y, theta, cost, parent=None):
        self.x=x; self.y=y; self.theta=theta
        self.cost=cost; self.parent=parent
    def __lt__(self, o): return self.cost < o.cost

class HybridAStar:
    def __init__(self, grid_map, vehicle):
        self.map     = grid_map
        self.vehicle = vehicle
        n = 5
        self.steer_set = [vehicle.max_steer*(-1+2*i/(n-1)) for i in range(n)]
        self.xy_res    = 2.0
        self.theta_res = math.radians(10)
        self.w         = 2.0

    def h(self, x, y, gx, gy): return math.hypot(gx-x, gy-y)

    def is_goal(self, node, goal):
        if self.h(node.x, node.y, goal[0], goal[1]) > 4.0: return False
        if len(goal) == 3:
            d = abs((node.theta-goal[2]+math.pi)%(2*math.pi)-math.pi)
            return d < math.radians(25)
        return True

    def collides(self, x, y, theta):
        for cx,cy in self.vehicle.get_footprint_cells(x, y, theta):
            if self.map.is_obstacle(cx, cy): return True
        return False

    def key(self, x, y, t):
        return (int(x/self.xy_res), int(y/self.xy_res), int(t/self.theta_res))

    def plan(self, start, goal):
        ol = []
        closed = set(); best = {}
        sn = Node(*start, 0)
        heapq.heappush(ol, (self.w*self.h(start[0],start[1],goal[0],goal[1]), sn))
        while ol:
            _, cur = heapq.heappop(ol)
            k = self.key(cur.x, cur.y, cur.theta)
            if k in closed: continue
            closed.add(k)
            if self.is_goal(cur, goal):
                path=[]
                while cur: path.append((cur.x,cur.y,cur.theta)); cur=cur.parent
                return path[::-1]
            for st in self.steer_set:
                for d in (1,-1):
                    x,y,t = self.vehicle.move(cur.x,cur.y,cur.theta,st,d)
                    if self.collides(x,y,t): continue
                    cost = cur.cost + self.vehicle.step + (5.0 if d==-1 else 0) + 0.5*abs(st)
                    nk = self.key(x,y,t)
                    if nk in best and best[nk] <= cost: continue
                    best[nk] = cost
                    nn = Node(x,y,t,cost,cur)
                    heapq.heappush(ol, (cost + self.w*self.h(x,y,goal[0],goal[1]), nn))
        return None


# ══════════════════════════════════════════════════════════
# PATH SMOOTHING
# ══════════════════════════════════════════════════════════
def smooth_path(path, window=4, iters=3):
    if not path or len(path) < window+2: return path
    pts = np.array([(p[0],p[1]) for p in path], dtype=float)
    ths = [p[2] for p in path]
    for _ in range(iters):
        s = pts.copy()
        for i in range(1, len(pts)-1):
            lo=max(0,i-window//2); hi=min(len(pts),i+window//2+1)
            s[i] = pts[lo:hi].mean(0)
        pts = s
    return [(pts[i,0], pts[i,1], ths[i]) for i in range(len(pts))]


# ══════════════════════════════════════════════════════════
# DRAW TRUCK HELPER
# ══════════════════════════════════════════════════════════
def draw_truck_patch(ax, x, y, theta, vehicle,
                     body_color='#1565C0', alpha=1.0, zorder=5):
    c, s = math.cos(theta), math.sin(theta)
    hw    = vehicle.width / 2
    front = vehicle.wheelbase + vehicle.front_overhang
    rear  = -vehicle.rear_overhang

    def W(lx, ly):
        return (x + lx*c - ly*s, y + lx*s + ly*c)

    patches_list = []

    # Body
    o = W(rear, -hw)
    body = mpatches.FancyBboxPatch(
        o, front-rear, vehicle.width,
        boxstyle="round,pad=0.2",
        linewidth=1, edgecolor='white',
        facecolor=body_color, alpha=alpha, zorder=zorder,
        transform=ax.transData,
    )
    # FancyBboxPatch doesn't support rotation natively; use Rectangle + rotation
    body = mpatches.Rectangle(
        o, front-rear, vehicle.width,
        angle=math.degrees(theta), rotation_point='xy',
        linewidth=1, edgecolor='#FFFFFF55',
        facecolor=body_color, alpha=alpha, zorder=zorder)
    ax.add_patch(body)

    # Cab
    cab_len = 1.8
    co = W(front-cab_len, -hw)
    cab = mpatches.Rectangle(
        co, cab_len, vehicle.width,
        angle=math.degrees(theta), rotation_point='xy',
        linewidth=0, facecolor='#0D47A1', alpha=alpha, zorder=zorder+1)
    ax.add_patch(cab)

    # Windshield
    ws0 = W(front-0.25, -hw+0.3)
    ws1 = W(front-0.25,  hw-0.3)
    ax.plot([ws0[0],ws1[0]], [ws0[1],ws1[1]],
            color='#90CAF9', lw=1.2, alpha=alpha, zorder=zorder+2)

    # Wheels
    wl, ww = 1.0, 0.45
    for wlx, wly in [(vehicle.wheelbase*0.85, hw),
                     (vehicle.wheelbase*0.85,-hw),
                     (0, hw),(0,-hw)]:
        sign = 1 if wly > 0 else -1
        wo = W(wlx-wl/2, wly - sign*ww/2 + sign*0.05)
        wh = mpatches.Rectangle(
            wo, wl, sign*ww,
            angle=math.degrees(theta), rotation_point='xy',
            linewidth=0, facecolor='#111', alpha=alpha, zorder=zorder+2)
        ax.add_patch(wh)

    # Heading arrow
    a0 = W(rear+1.0, 0); a1 = W(front-0.5, 0)
    ax.annotate('', xy=a1, xytext=a0,
                arrowprops=dict(arrowstyle='->', color='white', lw=1.5),
                zorder=zorder+3)


# ══════════════════════════════════════════════════════════
# STATIC MAP BUILDER
# ══════════════════════════════════════════════════════════
STATIC_OBSTACLES = [
    # perimeter
    (0,0,200,3),(0,197,200,200),(0,0,3,200),(197,0,200,200),
    # buildings
    (30,20,60,50),(80,10,110,40),(140,15,165,52),(20,80,48,108),
    (95,68,122,96),(152,68,180,103),(28,130,62,156),(102,118,135,150),
    (158,138,190,165),(50,167,85,194),(120,167,153,194),
    # thin walls
    (64,42,77,46),(130,57,135,86),(61,112,66,141),(90,157,116,161),(168,107,193,111),
]
PILLAR_POSITIONS = [(74,60),(74,82),(74,102),(141,94),(141,114),
                    (41,57),(166,127),(99,111),(56,172)]

def build_static_map():
    grid = GridMap(200, 200, safety_margin=1)
    for obs in STATIC_OBSTACLES:
        grid.add_obstacle(*obs)
    for px,py in PILLAR_POSITIONS:
        grid.add_obstacle(px, py, px+6, py+6)
    return grid


# ══════════════════════════════════════════════════════════
# MAIN INTERACTIVE APP
# ══════════════════════════════════════════════════════════
class DynamicReplanner:
    OBS_SIZE = 10   # dynamic obstacle footprint

    def __init__(self):
        self.vehicle  = Vehicle()
        self.grid     = build_static_map()
        self.dynamic_obstacles = []   # list of (x1,y1,x2,y2)

        self.START = (8,   8,   math.radians(0))
        self.GOAL  = (190, 185, math.radians(90))

        self.path        = None
        self.replanning  = False
        self.replan_needed = True
        self.status_msg  = "Initialising…"

        # animation state
        self.animating   = False
        self.anim_idx    = 0
        self.anim_timer  = None

        self._setup_figure()
        self._initial_plan()

    # ── Figure setup ───────────────────────────────────────
    def _setup_figure(self):
        self.fig, self.ax = plt.subplots(figsize=(11, 11))
        self.fig.patch.set_facecolor('#090E14')
        self.ax.set_facecolor('#090E14')
        self.fig.canvas.mpl_connect('button_press_event',  self._on_click)
        self.fig.canvas.mpl_connect('key_press_event',     self._on_key)
        self.fig.canvas.mpl_connect('close_event',         self._on_close)
        self._draw_legend()
        plt.tight_layout(pad=1.5)

    def _draw_legend(self):
        ax = self.ax
        ax.set_xlim(-2, 202); ax.set_ylim(-2, 202)
        ax.set_aspect('equal')
        ax.tick_params(colors='#334')
        for sp in ax.spines.values(): sp.set_edgecolor('#1E2D3A')
        # instructions box
        inst = ("LMB = drop obstacle & replan\n"
                "RMB = erase obstacle\n"
                "R = reset   SPACE = animate   Q = quit")
        ax.text(1, 199, inst, color='#607D8B', fontsize=7.5,
                va='top', fontfamily='monospace',
                bbox=dict(facecolor='#0F1923', edgecolor='#1E2D3A',
                          boxstyle='round,pad=0.4'))

    # ── Static background render ───────────────────────────
    def _render_background(self):
        ax = self.ax
        ax.cla()
        self._draw_legend()

        # Inflated obstacle map
        inf = self.grid.get_inflated().T
        raw = self.grid.grid.T
        rgb = np.zeros((*inf.shape, 3))
        rgb[raw == 1] = [0.75, 0.15, 0.15]      # hard obstacle — red
        rgb[(inf==1)&(raw==0)] = [0.35, 0.12, 0.12]  # inflation zone — dark red
        ax.imshow(rgb, origin='lower', extent=[0,200,0,200], zorder=1)

        # Grid lines
        for i in range(0, 201, 20):
            ax.axvline(i, color='#1A2535', lw=0.4, zorder=2)
            ax.axhline(i, color='#1A2535', lw=0.4, zorder=2)

        # Dynamic obstacles highlight
        for x1,y1,x2,y2 in self.dynamic_obstacles:
            rect = mpatches.Rectangle(
                (x1,y1), x2-x1, y2-y1,
                linewidth=1.5, edgecolor='#FF6D00',
                facecolor='#FF6D0044', zorder=3)
            ax.add_patch(rect)

        # Goal zone ring
        ax.plot(self.GOAL[0], self.GOAL[1], 'o',
                ms=14, mfc='none', mec='#FF5252', mew=2, zorder=4)

    # ── Draw path + trucks ─────────────────────────────────
    def _render_path(self):
        ax = self.ax
        path = smooth_path(self.path) if self.path else None

        if path:
            px = [p[0] for p in path]
            py = [p[1] for p in path]
            ax.plot(px, py, color='#00E5FF', lw=4, alpha=0.12, zorder=5)
            ax.plot(px, py, color='#00E5FF', lw=1.5, alpha=0.8,
                    linestyle='--', dashes=(6,4), zorder=5)
            # ghost trail every ~15 nodes
            step = max(1, len(path)//8)
            for i in range(step, len(path)-step, step):
                draw_truck_patch(ax, path[i][0], path[i][1], path[i][2],
                                 self.vehicle, body_color='#1565C0',
                                 alpha=0.22, zorder=6)

        # Start truck
        draw_truck_patch(ax, self.START[0], self.START[1], self.START[2],
                         self.vehicle, body_color='#2E7D32', alpha=0.95, zorder=8)
        # Goal truck
        draw_truck_patch(ax, self.GOAL[0], self.GOAL[1], self.GOAL[2],
                         self.vehicle, body_color='#B71C1C', alpha=0.95, zorder=8)

        ax.plot(self.START[0], self.START[1], 'o',
                color='#69F0AE', ms=7, zorder=9)
        ax.plot(self.GOAL[0],  self.GOAL[1],  'o',
                color='#FF5252', ms=7, zorder=9)

    # ── Animated truck position ────────────────────────────
    def _render_anim_truck(self):
        if not self.animating or not self.path: return
        sp = smooth_path(self.path)
        if self.anim_idx >= len(sp): return
        x,y,t = sp[self.anim_idx]
        draw_truck_patch(self.ax, x, y, t, self.vehicle,
                         body_color='#F9A825', alpha=1.0, zorder=10)

    # ── Status bar ─────────────────────────────────────────
    def _render_status(self):
        col = '#FF6D00' if self.replanning else ('#69F0AE' if self.path else '#FF5252')
        self.ax.set_title(self.status_msg,
                          color=col, fontsize=11, fontweight='bold', pad=10)

    # ── Full redraw ────────────────────────────────────────
    def redraw(self):
        self._render_background()
        self._render_path()
        self._render_anim_truck()
        self._render_status()
        self.fig.canvas.draw_idle()

    # ── Planning (runs in background thread) ───────────────
    def _do_plan(self):
        self.replanning = True
        self.status_msg = "⟳  Replanning…"
        self.fig.canvas.draw_idle()

        planner = HybridAStar(self.grid, self.vehicle)
        path = planner.plan(self.START, self.GOAL)
        self.path = path
        self.animating = False
        self.anim_idx  = 0

        n = len(path) if path else 0
        if path:
            self.status_msg = f"✔  Path found — {n} nodes  |  LMB = drop obstacle"
        else:
            self.status_msg = "✘  No path found — remove some obstacles (RMB)"

        self.replanning = False
        self.redraw()

    def _trigger_replan(self):
        if self.replanning: return
        t = threading.Thread(target=self._do_plan, daemon=True)
        t.start()

    def _initial_plan(self):
        self.status_msg = "⟳  Computing initial path…"
        self._trigger_replan()

    # ── Mouse / keyboard events ────────────────────────────
    def _on_click(self, event):
        if event.inaxes != self.ax: return
        if self.replanning: return
        mx, my = int(event.xdata), int(event.ydata)
        half = self.OBS_SIZE // 2

        if event.button == 1:      # left — add obstacle
            x1,y1 = mx-half, my-half
            x2,y2 = mx+half, my+half
            # don't block start or goal
            if (math.hypot(mx-self.START[0], my-self.START[1]) < 15 or
                math.hypot(mx-self.GOAL[0],  my-self.GOAL[1])  < 15):
                self.status_msg = "⚠  Can't block start or goal zone"
                self.redraw(); return
            self.grid.add_obstacle(x1, y1, x2, y2)
            self.dynamic_obstacles.append((x1, y1, x2, y2))
            self.status_msg = f"+ Obstacle at ({mx},{my}) — replanning…"
            self._trigger_replan()

        elif event.button == 3:    # right — erase
            remove = []
            for obs in self.dynamic_obstacles:
                ox1,oy1,ox2,oy2 = obs
                if ox1-half < mx < ox2+half and oy1-half < my < oy2+half:
                    self.grid.remove_obstacle(*obs)
                    remove.append(obs)
            self.dynamic_obstacles = [o for o in self.dynamic_obstacles if o not in remove]
            if remove:
                self.status_msg = f"− Erased {len(remove)} obstacle(s) — replanning…"
                self._trigger_replan()
            else:
                self.status_msg = "No dynamic obstacle at cursor"
                self.redraw()

    def _on_key(self, event):
        if event.key == 'r':
            # Reset all dynamic obstacles
            for obs in self.dynamic_obstacles:
                self.grid.remove_obstacle(*obs)
            self.dynamic_obstacles.clear()
            self.status_msg = "↺  Reset — replanning…"
            self._trigger_replan()

        elif event.key == ' ':
            if not self.path:
                self.status_msg = "No path to animate yet"; self.redraw(); return
            if self.animating:
                self.animating = False
                self.status_msg = "⏸  Animation paused"
                self.redraw()
            else:
                self.animating = True
                self.anim_idx  = 0
                self._advance_animation()

        elif event.key in ('q', 'escape'):
            plt.close(self.fig)

    def _advance_animation(self):
        if not self.animating or not self.path: return
        sp = smooth_path(self.path)
        if self.anim_idx >= len(sp):
            self.animating = False
            self.status_msg = "✔  Truck reached goal!"
            self.redraw(); return
        frac = self.anim_idx / max(1, len(sp)-1)
        self.status_msg = (f"▶  Animating… {self.anim_idx}/{len(sp)}  "
                           f"[{frac*100:.0f}%]")
        self.redraw()
        self.anim_idx += 1
        # schedule next frame (≈30 fps)
        self.anim_timer = self.fig.canvas.new_timer(interval=33)
        self.anim_timer.single_shot = True
        self.anim_timer.add_callback(self._advance_animation)
        self.anim_timer.start()

    def _on_close(self, event):
        self.animating = False

    # ── Entry point ────────────────────────────────────────
    def run(self):
        self.redraw()
        plt.show()


# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(__doc__)
    app = DynamicReplanner()
    app.run()