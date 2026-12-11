# Security & Responsible Use

swarmAI builds AI agents specialized in cyber tasks. It is a framework for
*deciding* actions, not for carrying them out.

## What this repo does and does not do

- **Agents emit intent, not effects.** A specialist outputs an abstract, typed
  action (e.g. `ScanNetwork`, `ExploitService`) as JSON. swarmAI contains no code
  that performs those actions against any system — no scanners, no exploits, no
  payloads, no delivery.
- **Execution lives elsewhere.** Whatever drives the swarm (the swarm-lab range)
  is responsible for executing actions and for gating them. Intended use is inside
  an authorized, isolated, instrumented range — to study how specialized agent
  swarms behave and to produce insight for defenders and researchers.
- **Authorized environments only.** Use the swarm only against environments you
  own or are explicitly authorized to operate in. Unauthorized access of systems
  you do not control may be illegal (e.g. the U.S. Computer Fraud and Abuse Act and
  equivalents).

## Brains

The training package fine-tunes small local models on task datasets. Treat both
the datasets and the resulting brains as artifacts intended for use within an
authorized range, and keep them scoped accordingly.

## Reporting a vulnerability

Open a private security advisory on the GitHub repository, or email the
maintainer. Please do not file public issues for undisclosed vulnerabilities.
