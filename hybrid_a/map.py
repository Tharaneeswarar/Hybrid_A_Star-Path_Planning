import numpy as np
from scipy.ndimage import binary_dilation

class GridMap:
    def __init__(self, width=200, height=200, safety_margin=1):
        self.width = width
        self.height = height
        self.grid = np.zeros((width, height), dtype=np.uint8)
        self.safety_margin = safety_margin
        self._inflated = None

    def add_obstacle(self, x1, y1, x2, y2):
        self.grid[x1:x2, y1:y2] = 1
        self._inflated = None

    def _build_inflated(self):
        if self.safety_margin > 0:
            struct = np.ones((2*self.safety_margin+1, 2*self.safety_margin+1), dtype=bool)
            self._inflated = binary_dilation(self.grid.astype(bool), structure=struct).astype(np.uint8)
        else:
            self._inflated = self.grid

    def is_obstacle(self, x, y):
        if self._inflated is None:
            self._build_inflated()
        x, y = int(x), int(y)
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return True
        return self._inflated[x, y] == 1

    def get_raw_grid(self):
        return self.grid

    def get_inflated_grid(self):
        if self._inflated is None:
            self._build_inflated()
        return self._inflated