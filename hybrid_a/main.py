import math
from map import GridMap
from vehicle import Vehicle
from hybrid_astar import HybridAStar
from visualization import plot_map

def make_grid():
    # safety_margin=1 → every obstacle cell inflated 1 cell (~1m) on all sides
    grid = GridMap(width=200, height=200, safety_margin=1)

    # Perimeter walls
    grid.add_obstacle(0,   0,   200, 3)
    grid.add_obstacle(0,   197, 200, 200)
    grid.add_obstacle(0,   0,   3,   200)
    grid.add_obstacle(197, 0,   200, 200)

    # Large buildings — corridors ≥ 20 raw cells between any two blocks
    grid.add_obstacle(30,  20,  60,  50)   # A
    grid.add_obstacle(80,  10,  110, 40)   # B
    grid.add_obstacle(140, 15,  165, 52)   # C
    grid.add_obstacle(20,  80,  48,  108)  # D
    grid.add_obstacle(95,  68,  122, 96)   # E
    grid.add_obstacle(152, 68,  180, 103)  # F
    grid.add_obstacle(28,  130, 62,  156)  # G
    grid.add_obstacle(102, 118, 135, 150)  # H
    grid.add_obstacle(158, 138, 190, 165)  # I
    grid.add_obstacle(50,  167, 85,  194)  # J
    grid.add_obstacle(120, 167, 153, 194)  # K

    # Thin walls (leave ≥20-cell gap on each side)
    grid.add_obstacle(64,  42,  77,  46)   # horizontal
    grid.add_obstacle(130, 57,  135, 86)   # vertical
    grid.add_obstacle(61,  112, 66,  141)  # vertical
    grid.add_obstacle(90,  157, 116, 161)  # horizontal
    grid.add_obstacle(168, 107, 193, 111)  # horizontal

    # Pillars 6×6
    for px, py in [(74,60),(74,82),(74,102),
                   (141,94),(141,114),(41,57),
                   (166,127),(99,111),(56,172)]:
        grid.add_obstacle(px, py, px+6, py+6)

    return grid

def main():
    grid = make_grid()
    start = (8,   8,   math.radians(0))
    goal  = (75, 150, math.radians(90))

    vehicle = Vehicle()
    planner = HybridAStar(grid, vehicle)

    print("Planning on 200×200 map (1-cell obstacle inflation = 1 m clearance) …")
    path = planner.plan(start, goal)

    if path:
        print(f"Path found! ({len(path)} nodes)")
    else:
        print("No path found.")

    plot_map(grid, path, start, goal, vehicle=vehicle)

if __name__ == "__main__":
    main()