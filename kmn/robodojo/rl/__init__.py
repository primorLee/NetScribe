"""GPU-parallel RoboDojo tasks for state-based RL experts: Isaac Lab DirectRLEnv tasks with one replicated object
set per task, GPU PhysX, batched resets / observations / rewards / success. The robots, objects and physics
parameters follow RoboDojo's own configuration; RoboDojo's files are not modified.

- scene: configs of the shared parts (two ARX X5 arms, table, ground, RoboDojo objects).
- base: the two-arm DirectRLEnv every task extends (RoboDojo's joint actions and physics settings).
- layout: pure-torch placement sampling, z rotations, policy-action mapping.
- success: RoboDojo's success predicates, batched in torch.
- plug_in_charger: an expert task (staged dense reward); teacher_plug: its scripted teacher; bc: the chunked BC policy used by DAgger.
"""
