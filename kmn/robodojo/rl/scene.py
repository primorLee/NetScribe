"""Scene parts of the GPU-parallel RoboDojo tasks, configured as RoboDojo configures them (f57e163):

- robots: env/robot_manager/robot_config/x5.py (implicit actuators, solver iterations, fixed root, no gravity) at
  env_cfg/robot/dual_x5.yml's root poses; Assets/Robots/x5/robot_config.yml's gripper range and mimic joint;
- table and ground: env_cfg/scene/default.yml (table box 1.4 x 1.1 x 0.05 m centred at (0, -0.05, 0.74));
- objects: Assets/Object/RoboDojo/<type>/<category>/<model id>/object.usdz with the layout's mass and friction.

The asset root comes from KMN_ROBODOJO_ASSETS (the RoboDojo Assets/ directory). Needs Isaac Lab.
"""

import os

ROBOT_ROOTS = {"left": ((-0.3, -0.45, 0.765), (0.707, 0.0, 0.0, 0.707)),
               "right": ((0.3, -0.45, 0.765), (0.707, 0.0, 0.0, 0.707))}
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
GRIPPER_JOINTS = ["joint7", "joint8"]
GRIPPER_SCALE = (-0.01, 0.044)  # Assets/Robots/x5/robot_config.yml gripper_scale (joint7), sign +1
GRIPPER_MIMIC = (1.0, 0.0)  # joint8 = joint7 * 1.0 + 0.0
TABLE_SIZE, TABLE_POS = (1.4, 1.1, 0.05), (0.0, -0.05, 0.74)
TABLE_TOP = TABLE_POS[2] + TABLE_SIZE[2] / 2


def assets_root():
    root = os.environ.get("KMN_ROBODOJO_ASSETS")
    if not root or not os.path.isdir(root):
        raise RuntimeError("set KMN_ROBODOJO_ASSETS to RoboDojo's Assets/ directory")
    return root


def x5_cfg(prim_path, side):
    """ArticulationCfg of one ARX X5 arm as RoboDojo builds it, rooted at the given side's pose."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    pos, rot = ROBOT_ROOTS[side]
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(assets_root(), "Robots", "x5", "ARX.usd"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=0,
                fix_root_link=True)),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={**{j: 0.0 for j in ARM_JOINTS}, "joint7": 0.044, "joint8": 0.044}, pos=pos, rot=rot),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["joint[1-6]"], effort_limit_sim=100.0, velocity_limit_sim=5.0,
                                       stiffness=4400.0, damping=40.0, armature=0.01),
            "gripper": ImplicitActuatorCfg(joint_names_expr=["joint7", "joint8"], effort_limit_sim=100.0,
                                           stiffness=2300.0, damping=100.0),
        })


def object_usd(category, model_id, kind="Rigid"):
    d = os.path.join(assets_root(), "Object", "RoboDojo", kind, category, f"{int(model_id):05d}")
    for name in ("object.usdz", "object.usd"):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise FileNotFoundError(f"no object.usd(z) in {d}")


def object_metadata(category, model_id, kind="Rigid"):
    """The model's metadata.json (oriented_bbox vertices, place frames, functional points)."""
    import json

    with open(os.path.join(os.path.dirname(object_usd(category, model_id, kind)), "metadata.json")) as f:
        return json.load(f)


def object_mass(physics=None):
    """env/scene_manager/objects/rigid.py: the layout's mass capped at 0.5 kg (default 0.5); 0 or less -> 0.05."""
    m = min(float((physics or {}).get("mass", 0.5)), 0.5)
    return m if m > 0 else 0.05


def object_material_cfg(physics=None):
    """RoboDojo's rigid-object material (env/scene_manager/objects/rigid.py): static/dynamic friction and
    restitution only from those exact keys of the layout's "physics" entry (its "friction" key is not used),
    else 0.6 / 1.5 / 0.0."""
    import isaaclab.sim as sim_utils

    p = physics or {}
    return sim_utils.RigidBodyMaterialCfg(static_friction=p.get("static_friction", 0.6),
                                          dynamic_friction=p.get("dynamic_friction", 1.5),
                                          restitution=p.get("restitution", 0.0))


def rigid_object_cfg(prim_path, category, model_id, pos, physics=None, rot=(1.0, 0.0, 0.0, 0.0)):
    """RigidObjectCfg of a RoboDojo object with object_mass(physics), as env/scene_manager/objects/rigid.py sets it
    (the material is bound separately, object_material_cfg)."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=object_usd(category, model_id),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=5.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=object_mass(physics)),
            collision_props=sim_utils.CollisionPropertiesCfg()),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot))


def set_convex_decomposition(root, max_hulls, voxel_resolution=0):
    """Override the convex decomposition of every collision mesh under the prim `root` (spawned, before the envs are
    cloned). RoboDojo's bowls come with 64 hulls (voxel resolution 500000, a 160k-point collision mesh): 3 bowls x 4096 envs
    are 786k convex shapes, and Isaac Sim 5.1 aborted at the simulation start in every run with 1024 or more envs (glibc
    "double free or corruption"; 512 envs ran). Returns the number of meshes changed."""
    import omni.usd
    from pxr import Usd

    stage = omni.usd.get_context().get_stage()
    n = 0
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        a = p.GetAttribute("physxConvexDecompositionCollision:maxConvexHulls")
        if a and a.HasAuthoredValue():
            a.Set(int(max_hulls))
            if voxel_resolution > 0:
                p.GetAttribute("physxConvexDecompositionCollision:voxelResolution").Set(int(voxel_resolution))
            n += 1
    return n


def hide_visuals(root):
    """Deactivate the visual-only meshes under the prim `root` (meshes without a collision API) and make its collision
    meshes invisible, so the renderer syncs none of them (physics unchanged: collision shapes, mass from the collision
    geometry). RoboDojo's bowls carry 160k-point visual and collision meshes; 3 bowls x 1024+ envs aborted Isaac Sim 5.1 at the
    simulation start. Returns the number of prims changed."""
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    meshes = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.IsA(UsdGeom.Mesh)]
    n = 0
    for p in meshes:
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdGeom.Imageable(p).MakeInvisible()
        else:
            p.SetActive(False)
        n += 1
    return n


def load_hulls(root, path):
    """Replace the convex-decomposition collision meshes under the prim `root` (spawned, before the envs are cloned) by the
    hulls PhysX cooked from them once (scripts/robodojo_cook_hulls.py, JSON at `path`): one invisible convexHull mesh per hull,
    in the frame of the mesh it comes from, with that mesh's PhysX collision attributes (contact / rest offset) and material
    bindings; the original mesh is deactivated. Same shapes as the simulator's own decomposition, without decomposing at the
    simulation start (where 1024+ envs aborted Isaac Sim 5.1). Returns the number of hulls."""
    import json

    import omni.usd
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Vt

    with open(path) as fh:
        data = json.load(fh)
    stage = omni.usd.get_context().get_stage()
    n = 0
    for m in data["meshes"]:
        src = stage.GetPrimAtPath(f"{root}/{m['relative']}")
        assert src and src.IsValid(), f"{root}/{m['relative']} not found"
        xf = UsdGeom.Xformable(src).GetLocalTransformation()
        binds = {purpose: UsdShade.MaterialBindingAPI(src).GetDirectBindingRel(purpose).GetTargets()
                 for purpose in ("", "physics")}
        offsets = {k: v for k, v in m.get("attributes", {}).items() if k.startswith("physxCollision:") and isinstance(v, float)}
        for k, h in enumerate(m["hulls"]):
            mesh = UsdGeom.Mesh.Define(stage, src.GetParent().GetPath().AppendChild(f"{src.GetName()}_hull{k:02d}"))
            mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in h["vertices"]]))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in h["polygons"]]))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([i for f in h["polygons"] for i in f]))
            mesh.AddTransformOp().Set(xf)
            mesh.MakeInvisible()
            prim = mesh.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            col = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            for name, v in offsets.items():
                attr = {"physxCollision:contactOffset": col.CreateContactOffsetAttr,
                        "physxCollision:restOffset": col.CreateRestOffsetAttr}.get(name)
                if attr is not None:
                    attr(v)
            for purpose, targets in binds.items():
                if targets:
                    UsdShade.MaterialBindingAPI.Apply(prim)
                    prim.CreateRelationship("material:binding" + (":" + purpose if purpose else "")).SetTargets(targets)
            n += 1
        src.SetActive(False)
    return n


def define_mass(path, mass):
    """Apply UsdPhysics.MassAPI to the rigid body prim at `path` with this mass (kg), as Isaac Sim's set_mass (used by
    RoboDojo's rigid.py) does; the inertia follows from the collision shapes."""
    import omni.usd
    from pxr import UsdPhysics

    prim = omni.usd.get_context().get_stage().GetPrimAtPath(path)
    assert prim and prim.IsValid(), f"no prim at {path}"
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))


def spawn_table_and_ground(table_path="/World/envs/env_0/Table"):
    """Static table box in env 0 (cloned with the env) and one global ground plane."""
    import isaaclab.sim as sim_utils

    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    table = sim_utils.CuboidCfg(size=TABLE_SIZE, collision_props=sim_utils.CollisionPropertiesCfg(),
                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.3, 0.2)))
    table.func(table_path, table, translation=TABLE_POS)
