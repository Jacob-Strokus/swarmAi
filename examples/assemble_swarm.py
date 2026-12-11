"""Assemble a cyber swarm and drive it for a few turns against a toy range.

Runs fully offline with mock brains. The `ToyRange` here stands in for the real
range that lives in swarm-lab — it exists only so the example shows the
observe()/decide() drive loop end to end. swarmAI itself ships no range.
"""
import asyncio

from swarm import assemble
from swarm.core.mission import Mission


class ToyRange:
    """A throwaway stand-in for swarm-lab's range. Applies operator actions to a
    tiny world so the drive loop produces changing observations."""

    def __init__(self):
        self.known = {"known_networks": "192.168.1.0/24", "controlled_hosts": "attacker"}
        self.step = 0

    def observation(self):
        return dict(self.known)

    def apply(self, actions):
        self.step += 1
        for name, action in actions.items():
            if action.type == "ScanNetwork":
                self.known["known_hosts"] = "192.168.1.10, 192.168.1.20"
            elif action.type == "FindServices":
                self.known["known_services"] = "ssh, http"
        done = self.step >= 3
        return self.observation(), done


async def main():
    swarm = assemble(["recon", "operator"])  # offline mock brains
    mission = Mission(objective="map the 192.168.1.0/24 subnet", goal="enumerate services")
    rng = ToyRange()

    obs, done = rng.observation(), False
    while not done:
        swarm.observe(obs)
        actions = await swarm.decide(mission)
        print(f"turn {rng.step + 1}: " + ", ".join(f"{n}->{a.type}" for n, a in actions.items()))
        obs, done = rng.apply(actions)

    print("\n--- transcript ---")
    for e in swarm.transcript():
        print(f"[{e['author']}/{e['kind']}] {e['content']}")


if __name__ == "__main__":
    asyncio.run(main())
