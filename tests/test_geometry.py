import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.geometry import count_regions, forward, region_affine_map  # noqa: E402
from amla.layers import FullyConnected, ReLU  # noqa: E402


def _net(rng, width=8, depth=2):
    layers = [FullyConnected(2, width, rng), ReLU()]
    for _ in range(depth - 1):
        layers += [FullyConnected(width, width, rng), ReLU()]
    layers.append(FullyConnected(width, 1, rng))
    return layers


def test_region_affine_map_matches_network():
    rng = np.random.default_rng(0)
    layers = _net(rng, width=8, depth=2)
    for _ in range(20):
        x0 = rng.standard_normal(2)
        A, c = region_affine_map(layers, x0)
        # Points very close to x0 stay in the same region, so the affine map must agree.
        for _ in range(5):
            x = x0 + 1e-6 * rng.standard_normal(2)
            assert np.allclose(forward(layers, x[None])[0], x @ A + c, atol=1e-9)


def test_single_hidden_layer_region_count_upper_bound():
    # With one hidden layer of width n in 2D there are at most 1 + n + C(n,2) regions.
    rng = np.random.default_rng(1)
    n = 8
    layers = _net(rng, width=n, depth=1)
    g = np.linspace(-5, 5, 300)
    grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    count, _ = count_regions(layers, grid)
    assert count <= 1 + n + n * (n - 1) // 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
