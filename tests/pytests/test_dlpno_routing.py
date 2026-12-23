import pytest

from psi4.driver.procrouting import proc
from psi4.driver.procrouting.proc_table import procedures
from psi4.driver.procrouting.proc_data import method_governing_type_keywords
from psi4.driver.driver_cbs import VARH
from psi4.driver.p4util.exceptions import ValidationError


def test_dlpno_energy_routing():
    assert procedures["energy"]["dlpno-ccsd"] is proc.run_dlpno
    assert procedures["energy"]["dlpno-bccd"] is proc.run_dlpno

    triples_names = {
        "dlpno-ccsd(t0)",
        "dlpno-ccsd(t)",
        "dlpno-ccsd(t)_l",
        "dlpno-ccsd(at)",
        "dlpno-bccd(t)",
        "dlpno-bccd(t)_l",
        "dlpno-bccd(at)",
        "dlpno-ccsdt",
        "dlpno-ccsdt(q0)",
        "dlpno-ccsdt(q0)_l",
        "dlpno-ccsdt(q)",
        "dlpno-ccsdt(q)_l",
        "dlpno-ccsdtq",
        "dlpno-bccdt",
        "dlpno-bccdt(q0)",
        "dlpno-bccdt(q0)_l",
        "dlpno-bccdt(q)",
        "dlpno-bccdt(q)_l",
        "dlpno-bccdtq",
    }
    for name in triples_names:
        assert procedures["energy"][name] is proc.run_dlpno
        assert method_governing_type_keywords[name] == "cc_type"

    assert "dlpno-ccsd_l" not in procedures["energy"]



def test_dlpno_property_routing():
    assert procedures["properties"]["dlpno-ccsd"] is proc.run_dlpnoccsd_property
    assert procedures["properties"]["dlpno-bccd"] is proc.run_dlpnoccsd_property


def test_dlpno_asymmetric_triples_cbs_aliases():
    assert VARH["dlpno-ccsd(at)"]["dlpno-ccsd(at)"] == "CCSD(AT) TOTAL ENERGY"
    assert VARH["dlpno-bccd(at)"]["dlpno-bccd(at)"] == "BCCD(AT) TOTAL ENERGY"


@pytest.mark.parametrize("name, algorithm, orbitals", [
    ("dlpno-bccd", "CCSD", "BCCD"),
    ("dlpno-bccd(t)", "CCSD(T)", "BCCD"),
    ("dlpno-bccd(t)_l", "CCSD(T)", "BCCD"),
    ("dlpno-bccdt", "CCSDT", "BCCDT"),
    ("dlpno-bccdt(q0)", "CCSDT(Q)", "BCCDT"),
    ("dlpno-bccdt(q)", "CCSDT(Q)", "BCCDT"),
    ("dlpno-bccdt(q)_l", "CCSDT(Q)", "BCCDT"),
    ("dlpno-bccdtq", "CCSDTQ", "BCCDTQ"),
])
def test_dlpno_brueckner_aliases(name, algorithm, orbitals):
    method = proc._dlpno_method_settings(name)
    assert method["algorithm"] == algorithm
    assert method["reference_orbitals"] == orbitals
    assert method["brueckner"]


@pytest.mark.parametrize("orbitals", ["HF", "BCCD", "BCCDT", "BCCDTQ"])
def test_dlpno_mixed_reference(orbitals):
    method = proc._dlpno_method_settings("dlpno-ccsdtq", orbitals)
    assert method["reference_orbitals"] == orbitals
    proc._validate_dlpno_reference(method, "RHF")


@pytest.mark.parametrize("name, orbitals", [
    ("dlpno-mp2", "BCCD"),
    ("dlpno-ccsd(t)", "BCCDT"),
    ("dlpno-ccsd(t)", "BCCDTQ"),
    ("dlpno-ccsdt(q)", "BCCDTQ"),
    ("dlpno-bccd(t)", "BCCDT"),
    ("dlpno-bccdtq", "BCCD"),
    ("dlpno-ccsd", "UNKNOWN"),
])
def test_dlpno_invalid_orbital_rank(name, orbitals):
    with pytest.raises(ValidationError):
        proc._dlpno_method_settings(name, orbitals)


@pytest.mark.parametrize("reference", ["ROHF", "UHF"])
@pytest.mark.parametrize("name, orbitals, valid", [
    ("dlpno-bccd", "HF", True),
    ("dlpno-bccd(t)", "HF", True),
    ("dlpno-ccsd(t)", "HF", True),
    ("dlpno-ccsdt", "HF", True),
    ("dlpno-ccsdt", "BCCD", True),
    ("dlpno-bccdt", "HF", True),
    ("dlpno-ccsdt(q0)", "HF", True),
    ("dlpno-ccsdt(q)", "HF", True),
    ("dlpno-ccsdt(q)", "BCCD", True),
    ("dlpno-bccdt(q0)", "HF", True),
    ("dlpno-bccdt(q)", "HF", True),
    ("dlpno-ccsdtq", "HF", True),
    ("dlpno-ccsdtq", "BCCD", True),
    ("dlpno-ccsdtq", "BCCDT", True),
    ("dlpno-ccsdtq", "BCCDTQ", True),
    ("dlpno-bccdtq", "HF", True),
    ("dlpno-ccsd(t)_l", "HF", True),
    ("dlpno-bccd(t)_l", "HF", True),
    ("dlpno-bccd(at)", "HF", True),
    ("dlpno-ccsd", "HF", True),
    ("dlpno-mp2", "HF", False),
])
def test_dlpno_reference_compatibility(name, orbitals, reference, valid):
    method = proc._dlpno_method_settings(name, orbitals)
    if valid:
        proc._validate_dlpno_reference(method, reference, method.get("use_lambda", False))
    else:
        with pytest.raises(ValidationError):
            proc._validate_dlpno_reference(method, reference, method.get("use_lambda", False))


@pytest.mark.parametrize("method", ["ccsdt", "bccdt"])
@pytest.mark.parametrize("quadruples", ["q", "q0"])
def test_dlpno_asymmetric_quadruples(method, quadruples):
    name = f"dlpno-{method}({quadruples})_l"
    settings = proc._dlpno_method_settings(name)
    assert settings["use_lambda"]
    assert settings["q0"] == (quadruples == "q0")
    assert settings["reference_orbitals"] == ("BCCDT" if method == "bccdt" else "HF")
    assert VARH[name][name] == name[6:].upper() + " TOTAL ENERGY"
    for reference in ("RHF", "ROHF", "UHF"):
        proc._validate_dlpno_reference(settings, reference, True)


@pytest.mark.parametrize("reference", ["RHF", "ROHF", "UHF"])
def test_dlpno_reject_higher_lambda(reference):
    with pytest.raises(ValidationError, match="Lambda"):
        proc._validate_dlpno_reference(proc._dlpno_method_settings("dlpno-bccdtq"), reference, True)


@pytest.mark.parametrize("name", ["dlpno-ccsdt", "dlpno-bccdt", "dlpno-ccsdt(q)_l", "dlpno-bccdt(q)_l"])
def test_dlpno_forbid_brueckner_lambda1_false_at_ccsdt_and_higher(name):
    method = proc._dlpno_method_settings(name)
    with pytest.raises(ValidationError, match="DLPNO_BRUECKNER_LAMBDA1"):
        proc._validate_dlpno_reference(method, "RHF", do_lambda=True, brueckner_lambda1=False)


@pytest.mark.parametrize("name", ["dlpno-bccd", "dlpno-bccd(t)_l"])
def test_dlpno_allow_brueckner_lambda1_false_at_ccsd(name):
    method = proc._dlpno_method_settings(name)
    proc._validate_dlpno_reference(method, "RHF", do_lambda=True, brueckner_lambda1=False)
    proc._validate_dlpno_reference(method, "ROHF", do_lambda=True, brueckner_lambda1=False)


def test_dlpno_legacy_brueckner_switch():
    assert proc._dlpno_method_settings("dlpno-ccsd", legacy_brueckner=True)["reference_orbitals"] == "BCCD"
    assert proc._dlpno_method_settings("dlpno-ccsdtq", "BCCDT", True)["reference_orbitals"] == "BCCDT"


@pytest.mark.parametrize("name", ["bccdt", "bccdt(q0)", "bccdt(q)", "bccdtq", "bccdt(q0)_l", "bccdt(q)_l"])
def test_dlpno_higher_brueckner_cbs(name):
    method = "dlpno-" + name
    assert VARH[method][method] == name.upper() + " TOTAL ENERGY"
    # A lower-rank solve in these orbitals is not the independently optimized
    # lower-rank method and must not be harvested as such by CBS.
    assert "dlpno-bccd" not in VARH[method]


@pytest.mark.parametrize("name", ["bccd", "bccd(t)", "bccd(t)_l", "bccd(at)"])
def test_dlpno_brueckner_cbs_does_not_harvest_rotated_mp2(name):
    assert "dlpno-mp2" not in VARH["dlpno-" + name]
