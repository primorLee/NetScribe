"""Task registry: scripted re-entrant teacher, episode length and reward used for residual PPO,
plus optional env_kwargs passed to gym.make.

PlugCharger and StackPyramid only ship a sparse reward, so PPO uses our own dense reward
(reward_fn) for them; PullCubeTool's normalized_dense reward pays more for not succeeding than
for succeeding, so it gets a rescaled one. Every reward stays below 1 until success, the
absorbing value residual PPO assumes.

PokeCube and PlaceSphere allow 100 steps instead of ManiSkill's 50 (same horizon for teacher
and students).

The additional fixed-base table-top gripper tasks are registered lazily:
their teacher modules are imported only when a teacher is built, so a module still being written cannot break
the import of this registry. Their episode lengths are provisional until the teacher is done.
"""

import importlib

import torch

DEFAULTS = dict(control_mode="pd_ee_delta_pose", act_dim=7, gripper_dims=(6,), action_scale=1.0)


def spec(env_id):
    """A task's registry entry with the defaults filled in: control_mode, act_dim (two-arm tasks: 14, their
    dict action space flattened), gripper_dims (dims that are gripper commands, not arm motion) and action_scale
    (one unit of Panda's pd_ee_delta_pose, 0.1 m / 0.1 rad, in the task's arm action units: 0.1 for the WidowX
    tasks, whose arm actions are metres and radians)."""
    return {**DEFAULTS, **TASKS.get(env_id, {})}


def arm_mask(env_id, device=None):
    """1 on the arm dims, 0 on the gripper dims of a task's action."""
    s = spec(env_id)
    m = torch.ones(s["act_dim"], device=device)
    m[list(s["gripper_dims"])] = 0.0
    return m


def arm_scale(env_id, device=None):
    """arm_mask in the task's action units: perturbations and residuals sized for Panda (0.02 = 2 mm per step)
    keep their physical size on tasks with other units."""
    return arm_mask(env_id, device) * spec(env_id)["action_scale"]


def _goal_site(u):
    """Goal position (scene frame) of tasks with a hidden goal_site marker."""
    return u.goal_site.pose.p


def _lazy(module, name):
    """A teacher constructor that imports kmn.teachers.<module> on first use."""
    def make(env, **kw):
        return getattr(importlib.import_module(f"kmn.teachers.{module}"), name)(env, **kw)
    make.__name__ = name
    return make



from kmn.teacher_peg import PegInsertionTeacher
from kmn.teachers.lift_peg_upright import LiftPegUprightTeacher
from kmn.teachers.place_sphere import PlaceSphereTeacher
from kmn.teachers.plug_charger import PlugChargerTeacher, plug_charger_reward
from kmn.teachers.poke_cube import PokeCubeTeacher
from kmn.teachers.pull_cube_tool import PullCubeToolTeacher, pull_cube_tool_reward
from kmn.teachers.stack_cube import StackCubeTeacher
from kmn.teachers.stack_pyramid import StackPyramidTeacher, stack_pyramid_reward

BRIDGE_CM = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"

TASKS = {
    "PegInsertionSide-v1": dict(teacher=PegInsertionTeacher, max_steps=200, reward_mode="normalized_dense"),
    "StackCube-v1": dict(teacher=StackCubeTeacher, max_steps=150, reward_mode="normalized_dense"),
    "LiftPegUpright-v1": dict(teacher=LiftPegUprightTeacher, max_steps=200, reward_mode="normalized_dense"),
    "PlugCharger-v1": dict(teacher=PlugChargerTeacher, max_steps=200, reward_mode="sparse",
                           reward_fn=plug_charger_reward),
    "PullCubeTool-v1": dict(teacher=PullCubeToolTeacher, max_steps=200, reward_mode="sparse",
                            reward_fn=pull_cube_tool_reward),
    "PlaceSphere-v1": dict(teacher=PlaceSphereTeacher, max_steps=100, reward_mode="normalized_dense"),
    "PokeCube-v1": dict(teacher=PokeCubeTeacher, max_steps=100, reward_mode="normalized_dense"),
    "StackPyramid-v1": dict(teacher=StackPyramidTeacher, max_steps=250, reward_mode="sparse",
                            reward_fn=stack_pyramid_reward, env_kwargs=dict(robot_uids="panda")),
    # added later, lazy (see the module docstring)
    # task_input: the goal of tasks whose goal marker ManiSkill hides from the cameras, given to camera students as a
    # task instruction ("bring it here"), not object state (kmn/vision.py proprio)
    "PickCube-v1": dict(teacher=_lazy("pick_cube", "PickCubeTeacher"), max_steps=100, reward_mode="normalized_dense",
                        task_input=_goal_site),
    "PushCube-v1": dict(teacher=_lazy("push_cube", "PushCubeTeacher"), max_steps=100, reward_mode="normalized_dense"),
    "PullCube-v1": dict(teacher=_lazy("pull_cube", "PullCubeTeacher"), max_steps=100, reward_mode="normalized_dense"),
    "RollBall-v1": dict(teacher=_lazy("roll_ball", "RollBallTeacher"), max_steps=150, reward_mode="normalized_dense"),
    "TurnFaucet-v1": dict(teacher=_lazy("turn_faucet", "TurnFaucetTeacher"), max_steps=200,
                          reward_mode="normalized_dense"),
    "PickSingleYCB-v1": dict(teacher=_lazy("pick_single_ycb", "PickSingleYCBTeacher"), max_steps=150,
                             reward_mode="normalized_dense", task_input=_goal_site),
    "PickClutterYCB-v1": dict(teacher=_lazy("pick_clutter_ycb", "PickClutterYCBTeacher"), max_steps=200,
                              reward_mode="normalized_dense", task_input=_goal_site),
    "AssemblingKits-v1": dict(teacher=_lazy("assembling_kits", "AssemblingKitsTeacher"), max_steps=200,
                              reward_mode="normalized_dense"),
    "TwoRobotPickCube-v1": dict(teacher=_lazy("two_robot_pick_cube", "TwoRobotPickCubeTeacher"), max_steps=150,
                                reward_mode="normalized_dense", act_dim=14, gripper_dims=(6, 13),
                                task_input=_goal_site),
    "TwoRobotStackCube-v1": dict(teacher=_lazy("two_robot_stack_cube", "TwoRobotStackCubeTeacher"), max_steps=200,
                                 reward_mode="normalized_dense", act_dim=14, gripper_dims=(6, 13)),
    "SO100GraspCube-v1": dict(teacher=_lazy("so100_grasp_cube", "SO100GraspCubeTeacher"), max_steps=100,
                              # its pd_joint_pos takes radians beyond the pipeline's [-1, 1] clamp (the rest pose
                              # success needs is 1.571 on two joints); the delta mode is normalized, 0.05 rad per
                              # unit, so a Panda-sized perturbation (0.02 = 2 mm) is about 0.2 units at the jaw
                              reward_mode="normalized_dense", control_mode="pd_joint_target_delta_pos", action_scale=10.0,
                              act_dim=6,
                              gripper_dims=(5,)),
    # WidowX digital twins (Bridge scenes): KMN-* are kmn.bridge_envs's state-observation versions with a dense
    # reward and reset-safe partial resets; the original episode lengths
    **{f"KMN-{name}-v1": dict(teacher=_lazy(module, cls), max_steps=steps, reward_mode="normalized_dense",
                              control_mode=BRIDGE_CM, action_scale=0.1)
       for name, module, cls, steps in [
           ("PutCarrotOnPlateInScene", "bridge_carrot", "BridgeCarrotTeacher", 60),
           ("PutEggplantInBasketScene", "bridge_eggplant", "BridgeEggplantTeacher", 120),
           ("PutSpoonOnTableClothInScene", "bridge_spoon", "BridgeSpoonTeacher", 60),
           ("StackGreenCubeOnYellowCubeBakedTexInScene", "bridge_cube", "BridgeCubeTeacher", 60)]},
}
