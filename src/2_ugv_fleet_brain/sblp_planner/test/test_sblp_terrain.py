import numpy as np
import pytest

from sblp_planner.sblp_terrain import TerrainCostmap, load_terrain_costmap


def test_uniform_white_and_black_maps_keep_absolute_costs():
    assert TerrainCostmap(np.full((2, 2), 255), 0, 0, 1).cost_at(.5, .5) == 0
    assert TerrainCostmap(np.zeros((2, 2)), 0, 0, 1).cost_at(.5, .5) == 1
    assert TerrainCostmap(np.full((2, 2), 128), 0, 0, 1).cost_at(.5, .5) == pytest.approx(127/255)


def test_boundary_and_unknown_cells_are_lethal():
    terrain = TerrainCostmap(np.full((2, 2), 255), -1, -1, 1)
    assert terrain.cost_at(-1.001, 0) == 1
    assert terrain.cost_at(0, -1.001) == 1
    assert terrain.cost_at(1, 0) == 1
    assert terrain.cost_at(float('nan'), 0) == 1
    assert TerrainCostmap(np.array([[np.nan]]), 0, 0, 1).cost_at(.5, .5) == 1


def test_vertical_convention_is_explicit():
    pixels = np.array([[0, 0], [255, 255]])
    assert TerrainCostmap(pixels, 0, 0, 1, flip_y=True).cost_at(.5, .5) == 0
    assert TerrainCostmap(pixels, 0, 0, 1, flip_y=False).cost_at(.5, .5) == 1


def test_unreadable_map_fails_instead_of_silent_fallback(tmp_path):
    with pytest.raises(ValueError, match='Cannot load terrain'):
        load_terrain_costmap(str(tmp_path / 'missing.pgm'))
