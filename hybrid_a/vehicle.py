import math
import numpy as np


class Vehicle:
    def __init__(self):
        self.wheelbase = 4.5        # distance between axles (m)
        self.width = 2.2            # total vehicle width (m)
        self.front_overhang = 1.2   # ahead of front axle
        self.rear_overhang = 1.0    # behind rear axle

        # Total length = rear_overhang + wheelbase + front_overhang
        self.length = self.rear_overhang + self.wheelbase + self.front_overhang

        self.max_steer = math.radians(30)
        self.step = 2.0             # movement step size (m)

    def move(self, x, y, theta, steer, direction):
        """Bicycle model: move one step and return new (x, y, theta)."""
        step = self.step if direction == 1 else -self.step
        x_new = x + step * math.cos(theta)
        y_new = y + step * math.sin(theta)
        theta_new = theta + (step / self.wheelbase) * math.tan(steer)
        theta_new = (theta_new + math.pi) % (2 * math.pi) - math.pi  # normalize
        return x_new, y_new, theta_new

    def get_corners(self, x, y, theta):
        """
        Return the 4 corner coordinates of the truck footprint.
        Origin (x, y) is at the rear axle center.
        """
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        hw = self.width / 2.0
        front = self.wheelbase + self.front_overhang
        rear  = -self.rear_overhang

        # local (longitudinal, lateral) corners → world coords
        corners_local = [
            (front,  hw),
            (front, -hw),
            (rear,  -hw),
            (rear,   hw),
        ]

        corners = []
        for lx, ly in corners_local:
            wx = x + lx * cos_t - ly * sin_t
            wy = y + lx * sin_t + ly * cos_t
            corners.append((wx, wy))
        return corners

    def get_footprint_cells(self, x, y, theta, margin=0.5):
        """
        Rasterise the truck footprint (+ safety margin) into grid cells.
        Returns a list of (ix, iy) integer cell indices.
        """
        hw = self.width / 2.0 + margin
        front = self.wheelbase + self.front_overhang + margin
        rear  = -self.rear_overhang - margin

        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        # sample density: one point per ~0.6 m along each axis
        n_long = max(3, int((front - rear) / 0.6) + 1)
        n_lat  = max(3, int(2 * hw / 0.6) + 1)

        cells = set()
        for i in range(n_long):
            lx = rear + (front - rear) * i / (n_long - 1)
            for j in range(n_lat):
                ly = -hw + 2 * hw * j / (n_lat - 1)
                wx = x + lx * cos_t - ly * sin_t
                wy = y + lx * sin_t + ly * cos_t
                cells.add((int(wx), int(wy)))
        return list(cells)