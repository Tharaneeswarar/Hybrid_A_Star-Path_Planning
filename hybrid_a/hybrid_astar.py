import math
import heapq


class Node:
    def __init__(self, x, y, theta, cost, parent=None):
        self.x = x; self.y = y; self.theta = theta
        self.cost = cost; self.parent = parent
    def __lt__(self, other):
        return self.cost < other.cost


class HybridAStar:
    def __init__(self, grid_map, vehicle):
        self.map = grid_map
        self.vehicle = vehicle
        n = 5
        self.steer_set = [vehicle.max_steer * (-1 + 2*i/(n-1)) for i in range(n)]
        self.direction_set = [1, -1]
        self.xy_res    = 2.0
        self.theta_res = math.radians(10)
        self.w         = 2.0

    def heuristic(self, x, y, goal):
        return math.hypot(goal[0]-x, goal[1]-y)

    def is_goal(self, node, goal):
        if math.hypot(goal[0]-node.x, goal[1]-node.y) > 4.0:
            return False
        if len(goal) == 3:
            d = abs((node.theta - goal[2] + math.pi) % (2*math.pi) - math.pi)
            return d < math.radians(25)
        return True

    def is_collision(self, x, y, theta):
        for cx, cy in self.vehicle.get_footprint_cells(x, y, theta):
            if self.map.is_obstacle(cx, cy):
                return True
        return False

    def _key(self, x, y, theta):
        return (int(x/self.xy_res), int(y/self.xy_res), int(theta/self.theta_res))

    def plan(self, start, goal):
        open_list = []
        closed = set()
        best_cost = {}
        start_node = Node(start[0], start[1], start[2], 0)
        heapq.heappush(open_list, (self.w * self.heuristic(start[0], start[1], goal), start_node))

        while open_list:
            _, cur = heapq.heappop(open_list)
            key = self._key(cur.x, cur.y, cur.theta)
            if key in closed: continue
            closed.add(key)
            if self.is_goal(cur, goal):
                return self.reconstruct_path(cur)
            for steer in self.steer_set:
                for direction in self.direction_set:
                    x, y, theta = self.vehicle.move(cur.x, cur.y, cur.theta, steer, direction)
                    if self.is_collision(x, y, theta): continue
                    cost = (cur.cost + self.vehicle.step
                            + (5.0 if direction == -1 else 0.0)
                            + 0.5 * abs(steer))
                    nkey = self._key(x, y, theta)
                    if nkey in best_cost and best_cost[nkey] <= cost: continue
                    best_cost[nkey] = cost
                    nn = Node(x, y, theta, cost, cur)
                    heapq.heappush(open_list, (cost + self.w * self.heuristic(x, y, goal), nn))
        return None

    def reconstruct_path(self, node):
        path = []
        while node:
            path.append((node.x, node.y, node.theta))
            node = node.parent
        return path[::-1]