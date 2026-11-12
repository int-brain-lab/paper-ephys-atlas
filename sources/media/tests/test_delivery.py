"""The website loop preserves all source states and closes without an AP jump."""

import pytest

from media.delivery import sweep_loop_indices


@pytest.mark.parametrize("count", [2, 3, 4, 299, 300, 540])
def test_sweep_loop_covers_every_slice_and_seam_is_one_source_step(count):
    indices = sweep_loop_indices(count)
    assert indices[0] == count // 2
    assert len(indices) == 2 * (count - 1)
    assert set(indices) == set(range(count))
    assert indices.count(0) == indices.count(count - 1) == 1
    for index in range(1, count - 1):
        assert indices.count(index) == 2
    cyclic = indices + indices[:1]
    assert all(abs(b - a) == 1 for a, b in zip(cyclic, cyclic[1:]))
    # Physical AP speed is unchanged; direction reverses only at anatomy bounds.
    directions = [b - a for a, b in zip(cyclic, cyclic[1:])]
    assert sum(a != b for a, b in zip(directions, directions[1:] + directions[:1])) == 2


@pytest.mark.parametrize("count", [0, 1, -5, 300.0, True])
def test_invalid_sweep_length_is_rejected(count):
    with pytest.raises(ValueError):
        sweep_loop_indices(count)
