"""RoboDojo tooling around the benchmark's own simulator code, which stays unmodified.

- control: RoboDojo's 25 Hz joint-action arithmetic for all envs at once (torch).
- rl: GPU-parallel RoboDojo tasks for state-based experts (needs Isaac Lab).

Only the parts needed by scripts/robodojo_dagger_state.py (the plug_in_charger task) are included in this release.
"""
