import asyncio

from swarm import assemble
from swarm.core.mission import Mission


def test_assemble_and_drive_one_turn_offline():
    swarm = assemble(["recon", "operator"])  # mock backend by default
    assert swarm.roster == ["recon", "operator"]
    mission = Mission(objective="map and assess")
    swarm.observe({"known_networks": "10.0.0.0/24", "controlled_hosts": "attacker"})
    actions = asyncio.run(swarm.decide(mission))
    # every specialist produced a valid action
    assert set(actions) == {"recon", "operator"}
    for a in actions.values():
        assert a.type


def test_blackboard_records_actions_across_turns():
    swarm = assemble(["recon"])
    mission = Mission(objective="map")
    for _ in range(3):
        swarm.observe({"known_networks": "10.0.0.0/24"})
        asyncio.run(swarm.decide(mission))
    transcript = swarm.transcript()
    action_entries = [e for e in transcript if e["kind"] == "action"]
    assert len(action_entries) == 3
    assert all(e["author"] == "recon" for e in action_entries)


def test_single_agent_roster_rejected_when_empty():
    import pytest

    from swarm.core.swarm import Swarm

    with pytest.raises(ValueError):
        Swarm([])
