"""
╔══════════════════════════════════════════════════════════════════╗
║  TECH 3 — HYBRID A* + NUDGE  (CAT Tech Challenge 2026)          ║
║  Mining Paddock Simulation — Single Truck Full Dump Run          ║
║                                                                  ║
║  Pipeline:  Entry Point → NFP Mock Target → Hybrid A* Path       ║
║             → Animate Truck → Nudge on mid-path obstacle         ║
║             → Dump & record metrics                              ║
║                                                                  ║
║  Controls                                                        ║
║    Space   : animate truck along path                            ║
║    N       : new run  (new NFP target, replan)                   ║
║    LMB     : drop obstacle mid-path → triggers Nudge             ║
║    RMB     : erase obstacle                                      ║
║    Q / Esc : quit                                                ║
╚══════════════════════════════════════════════════════════════════╝
"""

import math
import heapq
import time
import random
import threading
import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
from scipy.ndimage import binary_dilation


# ══════════════════════════════════════════════════════════════════
# 1. PADDOCK GEOMETRY  (realistic mine dump site)
# ══════════════════════════════════════════════════════════════════
# All units = metres.  Origin = SW corner of haul road entry.

PADDOCK_POLY = np.array([
    (0,   0),
    (220, 0),
    (240, 30),
    (250, 90),
    (245, 160),
    (220, 200),
    (160, 210),
    (80,  205),
    (20,  190),
    (0,   140),
    (-10, 70),
    (0,   0),
], dtype=float)

# Haul-road corridor: trucks enter from the south, stay inside this band
HAUL_ROAD_X = (85, 135)          # x range of haul road
HAUL_ROAD_ENTRY_Y = 5            # where trucks start
DUMP_ZONE_Y_MIN   = 130          # anything above this is the "active dump face"

# Static rocks / berm walls inside paddock
BERMS = [
    (30,  20,  45,  45),    # (x1,y1,x2,y2)
    (190, 15,  210, 60),
    (10,  95,  25,  130),
    (210, 100, 245, 150),
    (40,  165, 75,  195),
    (170, 175, 205, 205),
]

# Existing pile footprints (from prior dumps) — grow during session
INITIAL_PILES = [
    [(130,155),(160,155),(165,175),(135,180),(120,170)],
    [(80, 160),(115,158),(120,178),(90, 185),(72, 172)],
]


# ══════════════════════════════════════════════════════════════════
# 2. GRID MAP
# ══════════════════════════════════════════════════════════════════
GRID_RES  = 1.0          # metres per cell
MAP_W     = 260
MAP_H     = 220
SAFETY_M  = 2            # inflation margin (cells)


class GridMap:
    def __init__(self):
        self.w = MAP_W
        self.h = MAP_H
        self.base   = np.zeros((MAP_W, MAP_H), np.uint8)   # static
        self.dynamic= np.zeros((MAP_W, MAP_H), np.uint8)   # runtime
        self._inf   = None
        self._build_base()

    # ── static obstacles ────────────────────────────────────────
    def _build_base(self):
        # Paddock boundary wall  (3-cell thick perimeter outside poly)
        self.base[:, :] = 1
        for xi in range(MAP_W):
            for yi in range(MAP_H):
                if self._in_poly(xi + 0.5, yi + 0.5, PADDOCK_POLY):
                    self.base[xi, yi] = 0
        # haul road always free
        hx1, hx2 = int(HAUL_ROAD_X[0]), int(HAUL_ROAD_X[1])
        self.base[hx1:hx2, :20] = 0

        for (x1,y1,x2,y2) in BERMS:
            self._fill(self.base, x1,y1,x2,y2, 1)

        for pile in INITIAL_PILES:
            self._fill_poly(self.base, pile, 0)   # piles are FREE (targets)

        self._inf = None

    def _in_poly(self, x, y, poly):
        n = len(poly)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > y) != (yj > y)) and (x < (xj-xi)*(y-yi)/(yj-yi+1e-9)+xi):
                inside = not inside
            j = i
        return inside

    def _fill(self, arr, x1,y1,x2,y2, val):
        x1,y1 = max(0,int(x1)), max(0,int(y1))
        x2,y2 = min(MAP_W,int(math.ceil(x2))), min(MAP_H,int(math.ceil(y2)))
        arr[x1:x2, y1:y2] = val

    def _fill_poly(self, arr, pts, val):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x1,x2 = max(0,int(min(xs))), min(MAP_W,int(max(xs))+1)
        y1,y2 = max(0,int(min(ys))), min(MAP_H,int(max(ys))+1)
        for xi in range(x1,x2):
            for yi in range(y1,y2):
                if self._in_poly(xi,yi,pts):
                    arr[xi,yi] = val

    # ── dynamic obstacles ────────────────────────────────────────
    def add_dyn(self, x1,y1,x2,y2):
        self._fill(self.dynamic, x1,y1,x2,y2, 1); self._inf=None
    def rem_dyn(self, x1,y1,x2,y2):
        self._fill(self.dynamic, x1,y1,x2,y2, 0); self._inf=None
    def clear_dyn(self):
        self.dynamic[:]=0; self._inf=None

    # ── inflated map ────────────────────────────────────────────
    def _rebuild_inf(self):
        combined = np.clip(self.base + self.dynamic, 0, 1).astype(bool)
        struct   = np.ones((2*SAFETY_M+1, 2*SAFETY_M+1), bool)
        self._inf = binary_dilation(combined, structure=struct).astype(np.uint8)

    def inflated(self):
        if self._inf is None: self._rebuild_inf()
        return self._inf

    def is_obs(self, x, y):
        xi,yi = int(x), int(y)
        if xi<0 or xi>=MAP_W or yi<0 or yi>=MAP_H: return True
        return self.inflated()[xi,yi]==1

    def raw_obstacle(self, x, y):
        xi,yi = int(x), int(y)
        if xi<0 or xi>=MAP_W or yi<0 or yi>=MAP_H: return True
        return (self.base[xi,yi] or self.dynamic[xi,yi])


# ══════════════════════════════════════════════════════════════════
# 3. VEHICLE MODEL  (CAT 793 scale-approximate)
# ══════════════════════════════════════════════════════════════════
class Vehicle:
    wheelbase      = 6.0    # m
    width          = 7.0    # m  (793 is ~6.7 m wide)
    front_overhang = 2.0
    rear_overhang  = 1.5
    max_steer      = math.radians(28)
    step           = 2.5    # m per A* expansion

    @property
    def length(self):
        return self.rear_overhang + self.wheelbase + self.front_overhang

    def move(self, x, y, t, steer, direction):
        s  = self.step * direction
        xn = x + s*math.cos(t)
        yn = y + s*math.sin(t)
        tn = t + (s/self.wheelbase)*math.tan(steer)
        tn = (tn + math.pi) % (2*math.pi) - math.pi
        return xn, yn, tn

    def footprint(self, x, y, t, margin=1.0):
        c, s = math.cos(t), math.sin(t)
        hw   = self.width/2 + margin
        fr   = self.wheelbase + self.front_overhang + margin
        re   = -(self.rear_overhang + margin)
        nl   = max(4, int((fr-re)/1.0)+1)
        nw   = max(4, int(2*hw/1.0)+1)
        cells= []
        for i in range(nl):
            lx = re + (fr-re)*i/(nl-1)
            for j in range(nw):
                ly = -hw + 2*hw*j/(nw-1)
                cells.append((int(x+lx*c-ly*s), int(y+lx*s+ly*c)))
        return cells

    def collides(self, x, y, t, gmap):
        return any(gmap.is_obs(cx,cy) for cx,cy in self.footprint(x,y,t))

    def get_corners(self, x, y, t):
        c,s = math.cos(t), math.sin(t)
        hw  = self.width/2
        fr  = self.wheelbase+self.front_overhang
        re  = -self.rear_overhang
        pts = [(fr,hw),(fr,-hw),(re,-hw),(re,hw)]
        return [(x+lx*c-ly*s, y+lx*s+ly*c) for lx,ly in pts]


VEH = Vehicle()


# ══════════════════════════════════════════════════════════════════
# 4. NFP MOCK  — returns a random valid dump coordinate
# ══════════════════════════════════════════════════════════════════
def nfp_mock_target(gmap, rng=None):
    """
    Simulates Tech 2 (NFP) output.
    Returns (x, y, heading) — a kinematically valid dump spot
    in the active dump zone, clear of obstacles.
    Heading points approximately toward the dump face (northward backing).
    """
    if rng is None: rng = random.Random()
    attempts = 0
    while attempts < 500:
        attempts += 1
        # random point in dump zone
        x = rng.uniform(40, 210)
        y = rng.uniform(DUMP_ZONE_Y_MIN, 200)
        # heading: truck backs in from south, so face south = pi*1.5 (pointing down)
        # we want the REAR of the truck touching the pile, so heading ~= -pi/2
        heading = rng.uniform(-math.pi/2 - math.radians(20),
                              -math.pi/2 + math.radians(20))
        # must be inside paddock and clear of obstacles
        if not gmap._in_poly(x, y, PADDOCK_POLY): continue
        if VEH.collides(x, y, heading, gmap): continue
        return (x, y, heading)
    # fallback
    return (110, 170, -math.pi/2)


# ══════════════════════════════════════════════════════════════════
# 5. HYBRID A*
# ══════════════════════════════════════════════════════════════════
XY_RES  = 2.5
TH_RES  = math.radians(8)
W_H     = 2.0
STEERS  = [-1,-0.6,-0.3,0,0.3,0.6,1]

class Node:
    __slots__ = ('x','y','t','g','par','rev')
    def __init__(self,x,y,t,g,par=None,rev=False):
        self.x=x; self.y=y; self.t=t; self.g=g; self.par=par; self.rev=rev
    def __lt__(self,o): return self.g<o.g

def _h(x,y,gx,gy): return math.hypot(gx-x,gy-y)

def _key(x,y,t):
    ti = int(((t%(2*math.pi))+(2*math.pi))%(2*math.pi)/TH_RES)
    return (int(x/XY_RES), int(y/XY_RES), ti)

def hybrid_astar(start, goal, gmap, max_iter=15000):
    """
    start / goal : (x, y, theta)
    Returns list of (x, y, theta) or None.
    """
    sx,sy,st = start
    gx,gy,gt = goal

    open_heap = []
    closed    = set()
    best_g    = {}

    sn = Node(sx,sy,st,0)
    heapq.heappush(open_heap, (W_H*_h(sx,sy,gx,gy), sn))

    def is_goal(n):
        if _h(n.x,n.y,gx,gy) > 6.0: return False
        da = abs((n.t-gt+math.pi)%(2*math.pi)-math.pi)
        return da < math.radians(22)

    def extract(n):
        path=[]
        while n: path.append((n.x,n.y,n.t)); n=n.par
        return path[::-1]

    steer_angles = [s*VEH.max_steer for s in STEERS]
    itr = 0
    while open_heap and itr < max_iter:
        itr += 1
        _, cur = heapq.heappop(open_heap)
        k = _key(cur.x, cur.y, cur.t)
        if k in closed: continue
        closed.add(k)
        if is_goal(cur): return extract(cur)

        for st_a in steer_angles:
            for d in (1,-1):
                nx,ny,nt = VEH.move(cur.x,cur.y,cur.t,st_a,d)
                if VEH.collides(nx,ny,nt,gmap): continue
                g = cur.g + VEH.step + (6.0 if d==-1 else 0) + 0.8*abs(st_a)
                nk = _key(nx,ny,nt)
                if nk in best_g and best_g[nk]<=g: continue
                best_g[nk]=g
                nn = Node(nx,ny,nt,g,cur,d==-1)
                f  = g + W_H*_h(nx,ny,gx,gy)
                heapq.heappush(open_heap,(f,nn))
    return None


# ══════════════════════════════════════════════════════════════════
# 6. NUDGE MANEUVER
# ══════════════════════════════════════════════════════════════════
def nudge_replan(path, truck_idx, gmap, goal):
    """
    Finds the first collision ahead of truck_idx,
    backs up to the last safe junction, replans from there.
    Returns (junction_idx, new_path) or (None, None) if clean.
    """
    # scan ahead for collision
    collision_idx = None
    for i in range(truck_idx, len(path)):
        x,y,t = path[i]
        if VEH.collides(x,y,t,gmap):
            collision_idx = i
            break

    if collision_idx is None:
        return None, None   # path still clear

    # walk back to safe junction
    junc = max(0, collision_idx - 1)
    while junc > truck_idx and VEH.collides(path[junc][0],path[junc][1],path[junc][2],gmap):
        junc -= 1

    junc = max(truck_idx, junc)
    jx,jy,jt = path[junc]

    # try a lateral nudge offset (±vehicle_width * 1.5) first
    for offset in [VEH.width*1.5, -VEH.width*1.5, VEH.width*2.5, -VEH.width*2.5]:
        perp = jt + math.pi/2
        ox = jx + offset*math.cos(perp)
        oy = jy + offset*math.sin(perp)
        nudge_start = (ox, oy, jt)
        if VEH.collides(ox,oy,jt,gmap): continue
        np2 = hybrid_astar(nudge_start, goal, gmap, max_iter=8000)
        if np2: return junc, np2

    # fallback: full replan from junction
    np2 = hybrid_astar((jx,jy,jt), goal, gmap, max_iter=12000)
    return junc, np2


# ══════════════════════════════════════════════════════════════════
# 7. PATH SMOOTHING
# ══════════════════════════════════════════════════════════════════
def smooth(path, win=5, iters=3):
    if not path or len(path) < win+2: return path
    pts = np.array([(p[0],p[1]) for p in path], float)
    ths = [p[2] for p in path]
    for _ in range(iters):
        s = pts.copy()
        for i in range(1,len(pts)-1):
            lo=max(0,i-win//2); hi=min(len(pts),i+win//2+1)
            s[i]=pts[lo:hi].mean(0)
        pts=s
    return [(pts[i,0],pts[i,1],ths[i]) for i in range(len(pts))]


# ══════════════════════════════════════════════════════════════════
# 8. METRICS
# ══════════════════════════════════════════════════════════════════
class Metrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.plan_time_ms   = 0.0
        self.path_length_m  = 0.0
        self.replan_count   = 0
        self.full_stops     = 0        # 0 = nudge worked, 1 = had to fully stop
        self.nudge_used     = False
        self.dump_spacing_m = None     # distance to nearest prior pile at dump
        self.run_start      = time.time()

    def path_len(self, path):
        if not path: return 0
        return sum(math.hypot(path[i][0]-path[i-1][0],
                              path[i][1]-path[i-1][1]) for i in range(1,len(path)))

    def summary(self):
        elapsed = time.time() - self.run_start
        lines = [
            "─── TECH 3 METRICS ───────────────────────────",
            f"  Plan time        : {self.plan_time_ms:.0f} ms",
            f"  Path length      : {self.path_length_m:.1f} m",
            f"  Replans (Nudge)  : {self.replan_count}",
            f"  Full stops       : {self.full_stops}",
            f"  Nudge used       : {self.nudge_used}",
            f"  Dump spacing     : {self.dump_spacing_m:.2f} m" if self.dump_spacing_m else
            f"  Dump spacing     : N/A",
            f"  Run time         : {elapsed:.1f} s",
            "───────────────────────────────────────────────",
        ]
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# 9. DRAWING HELPERS
# ══════════════════════════════════════════════════════════════════
COLORS = dict(
    bg        = '#08111a',
    paddock   = '#0d1f14',
    haul      = '#1a1208',
    berm      = '#4a3020',
    pile      = '#5a4510',
    obstacle  = '#8b1a1a',
    inf_zone  = '#3a0a0a',
    path_old  = '#00c8ff',
    path_new  = '#00ff88',
    ghost     = '#1560a0',
    start_t   = '#2ecc40',
    goal_t    = '#ff4136',
    anim_t    = '#ffdc00',
    reverse   = '#ff851b',
    metric_bg = '#0a1520',
)

def draw_truck(ax, x, y, t, color, alpha=1.0, zorder=8):
    corners = VEH.get_corners(x, y, t)
    poly = mpatches.Polygon(corners, closed=True,
                            facecolor=color, edgecolor='white',
                            linewidth=0.8, alpha=alpha, zorder=zorder)
    ax.add_patch(poly)
    # cab highlight
    c,s = math.cos(t), math.sin(t)
    fr = VEH.wheelbase + VEH.front_overhang
    hw = VEH.width/2
    cab = [(fr,hw*0.8),(fr,-hw*0.8),(fr-2,-hw*0.8),(fr-2,hw*0.8)]
    cab_w = [(x+lx*c-ly*s, y+lx*s+ly*c) for lx,ly in cab]
    cpoly = mpatches.Polygon(cab_w, closed=True,
                             facecolor='#001433', edgecolor='none',
                             alpha=alpha*0.8, zorder=zorder+1)
    ax.add_patch(cpoly)
    # direction arrow
    ax.annotate('', xy=(x+(fr-1)*c, y+(fr-1)*s),
                xytext=(x+(-VEH.rear_overhang+1)*c, y+(-VEH.rear_overhang+1)*s),
                arrowprops=dict(arrowstyle='->', color='white', lw=1.2),
                zorder=zorder+2)


# ══════════════════════════════════════════════════════════════════
# 10. MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════
class MiningSimApp:
    OBS_R = 8   # dynamic obstacle radius

    def __init__(self):
        self.gmap    = GridMap()
        self.rng     = random.Random()
        self.metrics = Metrics()
        self.dyn_obs : list = []   # list of (x1,y1,x2,y2)
        self.piles   = [list(p) for p in INITIAL_PILES]

        # fixed entry point
        self.entry = (110.0, 8.0, math.pi/2)  # truck faces north

        self.goal   = None
        self.path   = None
        self.sm_path= None   # smoothed

        # animation
        self.animating  = False
        self.anim_idx   = 0
        self.anim_timer = None

        # nudge state
        self.nudge_path = None   # new path after nudge
        self.nudge_junc = None   # index in old path where nudge branches
        self.phase      = 'idle' # idle|forward|reversing|nudge_forward

        self._setup_fig()
        self._new_run()

    # ── Figure ──────────────────────────────────────────────────
    def _setup_fig(self):
        self.fig, self.ax = plt.subplots(figsize=(13, 11))
        self.fig.patch.set_facecolor(COLORS['bg'])
        self.ax.set_facecolor(COLORS['bg'])
        self.ax.set_xlim(-15, 265); self.ax.set_ylim(-15, 225)
        self.ax.set_aspect('equal')
        self.ax.tick_params(colors='#334455')
        for sp in self.ax.spines.values(): sp.set_edgecolor('#1a2a3a')

        self.fig.canvas.mpl_connect('button_press_event',  self._on_click)
        self.fig.canvas.mpl_connect('key_press_event',     self._on_key)
        self.fig.canvas.mpl_connect('close_event',         self._on_close)

        # instruction text
        inst = ("LMB=obstacle+Nudge  RMB=erase  "
                "Space=animate  N=new run  Q=quit")
        self.ax.text(2, 222, inst, color='#4a6a7a', fontsize=8,
                     fontfamily='monospace', va='top',
                     bbox=dict(fc='#08111a', ec='#1a2a3a', boxstyle='round,pad=0.3'))

        # metrics box (updated each draw)
        self.metric_box = self.ax.text(
            -13, 100, '', color='#7aafcc', fontsize=7.5,
            fontfamily='monospace', va='center',
            bbox=dict(fc=COLORS['metric_bg'], ec='#1a3a5a', boxstyle='round,pad=0.5'))

    # ── New run ─────────────────────────────────────────────────
    def _new_run(self):
        self._stop_anim()
        self.metrics.reset()
        self.gmap.clear_dyn()
        self.dyn_obs.clear()
        self.nudge_path = None
        self.nudge_junc = None
        self.phase = 'idle'

        self._set_status("⟳  NFP computing target…", '#f39c12')
        self._do_plan()

    def _do_plan(self, from_pos=None):
        start_pos = from_pos if from_pos else self.entry
        self._set_status("⟳  Hybrid A* planning…", '#f39c12')

        t0 = time.time()
        self.goal = nfp_mock_target(self.gmap, self.rng)
        path = hybrid_astar(start_pos, self.goal, self.gmap)
        elapsed_ms = (time.time()-t0)*1000

        self.metrics.plan_time_ms  = elapsed_ms
        self.metrics.path_length_m = self.metrics.path_len(path)
        self.path    = path
        self.sm_path = smooth(path) if path else None
        self.anim_idx= 0

        if path:
            self._set_status(
                f"✔  Path found  {len(path)} nodes  "
                f"({elapsed_ms:.0f} ms) | NFP target ({self.goal[0]:.1f},{self.goal[1]:.1f})",
                '#2ecc40')
        else:
            self._set_status("✘  No path found — try N for new target", '#ff4136')

        self.redraw()

    # ── Status bar ───────────────────────────────────────────────
    def _set_status(self, msg, color='#2ecc40'):
        self.ax.set_title(msg, color=color, fontsize=10,
                          fontweight='bold', pad=8)

    # ── Redraw ───────────────────────────────────────────────────
    def redraw(self):
        ax = self.ax
        ax.cla()
        ax.set_xlim(-15,265); ax.set_ylim(-15,225)
        ax.set_aspect('equal')
        ax.set_facecolor(COLORS['bg'])
        for sp in ax.spines.values(): sp.set_edgecolor('#1a2a3a')
        ax.tick_params(colors='#334455')

        inst = ("LMB=obstacle+Nudge  RMB=erase  "
                "Space=animate  N=new run  Q=quit")
        ax.text(2, 222, inst, color='#4a6a7a', fontsize=8,
                fontfamily='monospace', va='top',
                bbox=dict(fc='#08111a', ec='#1a2a3a', boxstyle='round,pad=0.3'))

        self._draw_map()
        self._draw_paths()
        self._draw_trucks()
        self._draw_goal()
        self._draw_metrics()
        self.fig.canvas.draw_idle()

    def _draw_map(self):
        ax = self.ax
        # paddock fill
        pad = mpatches.Polygon(PADDOCK_POLY, closed=True,
                               fc=COLORS['paddock'], ec='#2a5a3a',
                               lw=1.5, zorder=1)
        ax.add_patch(pad)

        # haul road
        hr = mpatches.Rectangle((HAUL_ROAD_X[0],0),
                                 HAUL_ROAD_X[1]-HAUL_ROAD_X[0], 30,
                                 fc=COLORS['haul'], ec='#5a3a10',
                                 lw=0.8, zorder=2)
        ax.add_patch(hr)
        ax.axhline(DUMP_ZONE_Y_MIN, color='#3a5a2a', lw=0.8,
                   linestyle='--', zorder=2, alpha=0.6)
        ax.text(2, DUMP_ZONE_Y_MIN+2, 'DUMP ZONE', color='#3a7a3a',
                fontsize=7, fontfamily='monospace', zorder=3)

        # inflated map overlay
        inf = self.gmap.inflated().T
        raw = (self.gmap.base | self.gmap.dynamic).T
        rgb = np.zeros((*inf.shape, 4))
        rgb[raw==1]            = [0.5,0.10,0.10,0.85]
        rgb[(inf==1)&(raw==0)] = [0.2,0.04,0.04,0.55]
        ax.imshow(rgb, origin='lower', extent=[0,MAP_W,0,MAP_H],
                  zorder=3, interpolation='nearest')

        # pile polygons
        for pile in self.piles:
            pp = mpatches.Polygon(pile, closed=True,
                                  fc=COLORS['pile'], ec='#8a7020',
                                  lw=1, zorder=4, alpha=0.9)
            ax.add_patch(pp)
            # label
            cx = sum(p[0] for p in pile)/len(pile)
            cy = sum(p[1] for p in pile)/len(pile)
            ax.text(cx,cy,'PILE\n(TARGET)', color='#c0a030',
                    fontsize=6, ha='center', va='center',
                    fontfamily='monospace', zorder=5)

        # dynamic obstacles
        for (x1,y1,x2,y2) in self.dyn_obs:
            rect = mpatches.Rectangle((x1,y1),x2-x1,y2-y1,
                                      fc='#ff6d0033', ec='#ff6d00',
                                      lw=1.5, zorder=5)
            ax.add_patch(rect)

        # entry marker
        ex,ey,_ = self.entry
        ax.plot(ex,ey,'v', ms=10, color='#2ecc40', zorder=6)
        ax.text(ex+2,ey-4,'ENTRY', color='#2ecc40',
                fontsize=7, fontfamily='monospace', zorder=6)

    def _draw_paths(self):
        ax = self.ax
        sp = self.sm_path

        # original path
        if sp:
            xs=[p[0] for p in sp]; ys=[p[1] for p in sp]
            ax.plot(xs,ys, color=COLORS['path_old'], lw=3.5,
                    alpha=0.10, zorder=5)
            ax.plot(xs,ys, color=COLORS['path_old'], lw=1.4,
                    alpha=0.75, linestyle='--', dashes=(7,4), zorder=5)
            # ghost trail
            step = max(1, len(sp)//7)
            for i in range(step, len(sp)-step, step):
                draw_truck(ax, sp[i][0],sp[i][1],sp[i][2],
                           COLORS['ghost'], alpha=0.18, zorder=5)

        # nudge new path
        if self.nudge_path:
            sp2 = smooth(self.nudge_path) or self.nudge_path
            xs2=[p[0] for p in sp2]; ys2=[p[1] for p in sp2]
            ax.plot(xs2,ys2, color=COLORS['path_new'], lw=2.5,
                    alpha=0.85, linestyle='--', dashes=(5,3), zorder=6)
            ax.text(xs2[0]+2,ys2[0]+2,'NUDGE\nPATH',
                    color=COLORS['path_new'], fontsize=7,
                    fontfamily='monospace', zorder=7)

        # reverse segment highlight
        if self.phase=='reversing' and sp and self.nudge_junc is not None:
            rxi=[sp[i][0] for i in range(self.anim_idx, self.nudge_junc-1,-1)]
            ryi=[sp[i][1] for i in range(self.anim_idx, self.nudge_junc-1,-1)]
            ax.plot(rxi,ryi, color=COLORS['reverse'], lw=2.5,
                    alpha=0.9, zorder=6)

    def _draw_trucks(self):
        ax = self.ax
        # start truck (green)
        draw_truck(ax, self.entry[0],self.entry[1],self.entry[2],
                   COLORS['start_t'], alpha=0.9, zorder=7)
        # goal truck (red)
        if self.goal:
            draw_truck(ax, self.goal[0],self.goal[1],self.goal[2],
                       COLORS['goal_t'], alpha=0.9, zorder=7)

        # animated truck (yellow)
        sp = self.sm_path
        if self.animating and sp:
            if self.phase=='forward' and self.anim_idx < len(sp):
                p = sp[self.anim_idx]
                draw_truck(ax,p[0],p[1],p[2],COLORS['anim_t'],alpha=1.0,zorder=10)
            elif self.phase=='reversing' and self.anim_idx < len(sp):
                p = sp[self.anim_idx]
                draw_truck(ax,p[0],p[1],p[2],COLORS['reverse'],alpha=1.0,zorder=10)
            elif self.phase=='nudge_forward' and self.nudge_path:
                sp2 = smooth(self.nudge_path) or self.nudge_path
                if self.anim_idx < len(sp2):
                    p = sp2[self.anim_idx]
                    draw_truck(ax,p[0],p[1],p[2],COLORS['anim_t'],alpha=1.0,zorder=10)

    def _draw_goal(self):
        if not self.goal: return
        ax = self.ax
        gx,gy,_ = self.goal
        ax.plot(gx,gy,'o', ms=14, mfc='none',
                mec=COLORS['goal_t'], mew=2, zorder=9)
        ax.plot(gx,gy,'o', ms=22, mfc='none',
                mec=COLORS['goal_t'], mew=0.8, alpha=0.4, zorder=9)
        ax.text(gx+3,gy+3,'NFP TARGET', color=COLORS['goal_t'],
                fontsize=7, fontfamily='monospace', zorder=9)

    def _draw_metrics(self):
        txt = self.metrics.summary()
        self.ax.text(-13, 100, txt,
                     color='#7aafcc', fontsize=7.5,
                     fontfamily='monospace', va='center',
                     bbox=dict(fc=COLORS['metric_bg'], ec='#1a3a5a',
                               boxstyle='round,pad=0.5'), zorder=20)

    # ── Animation ───────────────────────────────────────────────
    def _start_anim(self):
        if not self.path:
            self._set_status("No path — press N", '#ff4136')
            self.redraw(); return
        self.animating = True
        self.phase     = 'forward'
        self.anim_idx  = 0
        self._tick()

    def _stop_anim(self):
        if self.anim_timer:
            try: self.anim_timer.stop()
            except: pass
            self.anim_timer = None
        self.animating = False
        self.phase     = 'idle'

    def _tick(self):
        if not self.animating: return
        sp = self.sm_path

        if self.phase == 'forward':
            if not sp or self.anim_idx >= len(sp):
                self._on_reach_goal()
                return
            # check for collision ahead → Nudge
            junc, np2 = nudge_replan(sp, self.anim_idx, self.gmap, self.goal)
            if junc is not None:
                self.metrics.replan_count += 1
                self.metrics.nudge_used    = True
                self.nudge_path = np2
                self.nudge_junc = junc
                if np2:
                    self.phase    = 'reversing'
                    self._set_status(
                        f"↩  Nudge! reversing to junction {junc}…",
                        COLORS['reverse'])
                else:
                    self.metrics.full_stops += 1
                    self._set_status("⚠  No nudge route — full stop", '#ff4136')
                    self._stop_anim(); self.redraw(); return
            else:
                pct = int(self.anim_idx/max(1,len(sp)-1)*100)
                self._set_status(
                    f"▶  Forward  {self.anim_idx}/{len(sp)}  [{pct}%]",
                    '#00c8ff')
                self.anim_idx += 1

        elif self.phase == 'reversing':
            if self.anim_idx <= self.nudge_junc:
                # done reversing — switch to nudge path
                self.phase    = 'nudge_forward'
                self.anim_idx = 0
                self._set_status("▶  Nudge forward on new path…", COLORS['path_new'])
            else:
                self._set_status(
                    f"↩  Reversing  {self.anim_idx} → {self.nudge_junc}",
                    COLORS['reverse'])
                self.anim_idx -= 1

        elif self.phase == 'nudge_forward':
            sp2 = smooth(self.nudge_path) if self.nudge_path else None
            if not sp2 or self.anim_idx >= len(sp2):
                self._on_reach_goal()
                return
            pct = int(self.anim_idx/max(1,len(sp2)-1)*100)
            self._set_status(
                f"▶  Nudge path  {self.anim_idx}/{len(sp2)}  [{pct}%]",
                COLORS['path_new'])
            self.anim_idx += 1

        self.redraw()
        self.anim_timer = self.fig.canvas.new_timer(interval=35)
        self.anim_timer.single_shot = True
        self.anim_timer.add_callback(self._tick)
        self.anim_timer.start()

    def _on_reach_goal(self):
        self._stop_anim()
        # compute dump spacing: distance to nearest pile centroid
        if self.goal:
            gx,gy,_ = self.goal
            spacings = []
            for pile in self.piles:
                cx = sum(p[0] for p in pile)/len(pile)
                cy = sum(p[1] for p in pile)/len(pile)
                spacings.append(math.hypot(gx-cx, gy-cy))
            if spacings:
                self.metrics.dump_spacing_m = min(spacings)

        self._set_status(
            f"✔  Dump complete!  spacing={self.metrics.dump_spacing_m:.2f}m  "
            f"| nudge={'YES' if self.metrics.nudge_used else 'NO'}  "
            f"| Press N for next truck",
            '#2ecc40')
        self.redraw()
        print(self.metrics.summary())

    # ── Events ──────────────────────────────────────────────────
    def _on_click(self, event):
        if event.inaxes != self.ax: return
        mx, my = event.xdata, event.ydata
        half = self.OBS_R
        if event.button == 1:
            x1,y1,x2,y2 = mx-half,my-half,mx+half,my+half
            self.gmap.add_dyn(x1,y1,x2,y2)
            self.dyn_obs.append((x1,y1,x2,y2))
            if not self.animating:
                # static replan
                threading.Thread(target=self._do_plan, daemon=True).start()
            # if animating, the _tick loop will detect it automatically
        elif event.button == 3:
            toRemove=[]
            for obs in self.dyn_obs:
                ox1,oy1,ox2,oy2 = obs
                if ox1-half<mx<ox2+half and oy1-half<my<oy2+half:
                    self.gmap.rem_dyn(*obs)
                    toRemove.append(obs)
            self.dyn_obs=[o for o in self.dyn_obs if o not in toRemove]
            if not self.animating:
                threading.Thread(target=self._do_plan, daemon=True).start()
            else:
                self.redraw()

    def _on_key(self, event):
        k = event.key
        if k == ' ':
            if self.animating: self._stop_anim(); self._set_status("⏸  Paused"); self.redraw()
            else: self._start_anim()
        elif k == 'n':
            self._new_run()
        elif k in ('q','escape'):
            plt.close(self.fig)

    def _on_close(self, event):
        self._stop_anim()

    def run(self):
        self.redraw()
        plt.tight_layout(pad=1.5)
        plt.show()


# ══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print(__doc__)
    app = MiningSimApp()
    app.run()