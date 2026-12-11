import pytest

from swarm.brains import BrainRegistry, Specialization, default_registry


def _spec(name="x"):
    return Specialization(name=name, description="d", persona="p", actions={"Go": ("where",)}, model_tag=f"swarmai/{name}:7b")


def test_default_registry_has_roster():
    reg = default_registry()
    assert {"recon", "operator", "triage"} <= set(reg.names())


def test_register_and_get():
    reg = BrainRegistry([_spec("recon")])
    assert reg.get("recon").model_tag == "swarmai/recon:7b"


def test_duplicate_registration_rejected():
    reg = BrainRegistry([_spec("recon")])
    with pytest.raises(ValueError):
        reg.register(_spec("recon"))


def test_unknown_specialization_raises():
    with pytest.raises(KeyError):
        default_registry().get("nope")


def test_select_subset_preserves_order():
    specs = default_registry().select(["operator", "recon"])
    assert [s.name for s in specs] == ["operator", "recon"]
