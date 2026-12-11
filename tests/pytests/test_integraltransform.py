import re

import numpy as np
import psi4
import pytest

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick]


def test_restricted_transform_frozen_core(tmp_path):
    """One frozen occupied, one active occupied, two active virtual, one frozen virtual."""
    core = psi4.core
    orbitals = np.eye(5)
    c, i, a, v = (core.Matrix.from_array(block) for block in np.split(orbitals, [1, 2, 4], axis=1))
    spaces = [core.MOSpace.occ(), core.MOSpace.vir()]

    # The occupied DPD space uses nalphapi, and the restricted virtual space uses nbetapi.
    output = tmp_path / "transform.out"
    psi4.set_options({"print": 6})
    core.set_output_file(str(output), False)
    try:
        core.IntegralTransform(core.Matrix("H", 5, 5), c, i, a, v, spaces)
    finally:
        psi4.set_output_file("pytest_output.dat", True)

    populations = dict(re.findall(r"Adding arrays for space ([OV]):-\s+alpha orbsPI = (\d+)", output.read_text()))
    assert populations == {"O": "1", "V": "2"}
