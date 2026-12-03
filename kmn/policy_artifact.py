"""Compatibility adapter for shared-base policy checkpoints and fixer records.

The legacy Meta-World fit and the newer joint fit use the same underlying
LowRankMLP but spell some metadata differently.  This module is the single
place that resolves those differences.  It does not change a policy, action
scale, or split.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import torch

from kmn import unify
from kmn.lowrank import _prefix


SCHEMA_VERSION = 1
LEGACY_RECORD_HORIZON = 200
MS_PEG_ZERO_TAIL_SCHEMA = "ms_peg_proprio18_zero_tail3_v1"


def ms_peg_zero_tail_schema(task="ms__PegInsertionSide-v1"):
    """Deployable Peg p18 padded to a p21 carrier before normalisation."""
    return {
        "id": MS_PEG_ZERO_TAIL_SCHEMA,
        "task": task,
        "source_p_dim": 18,
        "model_p_dim": 21,
        "raw_zero_tail": 3,
        "rel_goal": False,
    }


def task_input_schema(checkpoint, task):
    schema = checkpoint.get("input_schema")
    if schema is None:
        return None
    if not isinstance(schema, Mapping):
        raise ValueError("input_schema must be a mapping")
    if schema.get("task") != task:
        return None
    expected = ms_peg_zero_tail_schema(task)
    if _json_identity(schema) != _json_identity(expected):
        raise ValueError(f"unknown or malformed input schema for {task!r}")
    if int(checkpoint["p_max"]) != expected["model_p_dim"]:
        raise ValueError("input schema model_p_dim differs from checkpoint p_max")
    return schema


def maniskill_rel_goal(checkpoint, task):
    schema = task_input_schema(checkpoint, task)
    return bool(schema["rel_goal"]) if schema is not None else int(checkpoint["p_max"]) >= 21


def maniskill_task_proprio(checkpoint, task, proprio):
    """Apply a task's explicit raw-input adapter before policy normalisation."""
    schema = task_input_schema(checkpoint, task)
    if schema is None:
        return pad_proprio(proprio, int(checkpoint["p_max"]))
    if proprio.shape[-1] != schema["source_p_dim"]:
        raise ValueError(f"{schema['id']} requires raw p{schema['source_p_dim']}, got p{proprio.shape[-1]}")
    padded = torch.nn.functional.pad(proprio, (0, schema["raw_zero_tail"]))
    if padded.shape[-1] != schema["model_p_dim"]:
        raise ValueError("input schema failed to produce its raw-zero tail")
    return padded


def _names(value):
    if value is None:
        return []
    if isinstance(value, Mapping):
        return list(value)
    if isinstance(value, (list, tuple, set)):
        return list(value)
    raise TypeError(f"hold-out metadata must be a mapping or sequence, got {type(value).__name__}")


def holdout_tasks(checkpoint):
    """All tasks excluded from the shared base, in checkpoint task order.

    Legacy fits use report.held_out and also have report.hold metrics; joint
    fits use report.hold.  Taking their union is fail-closed when both exist.
    """
    report = checkpoint.get("report", {})
    held = set(_names(report.get("held_out"))) | set(_names(report.get("hold")))
    held |= set(_names(checkpoint.get("holdout")))
    tasks = list(checkpoint.get("tasks", []))
    return tuple([name for name in tasks if name in held] + sorted(held - set(tasks)))


def resolve_holdout(checkpoint, requested=None):
    """Checkpoint hold-outs plus optional additional CLI exclusions.

    A CLI list can only add exclusions; it can never reintroduce a task that
    the checkpoint held out of its base.
    """
    held = set(holdout_tasks(checkpoint))
    requested = [] if requested is None else list(requested)
    unknown = set(requested) - set(checkpoint.get("tasks", []))
    if unknown:
        raise ValueError(f"hold-out tasks not present in checkpoint: {sorted(unknown)}")
    held.update(requested)
    tasks = list(checkpoint.get("tasks", []))
    return tuple([name for name in tasks if name in held] + sorted(held - set(tasks)))


def training_tasks(checkpoint, requested_holdout=None, plain_only=True):
    held = set(resolve_holdout(checkpoint, requested_holdout))
    return tuple(name for name in checkpoint["tasks"] if name not in held and (not plain_only or "|" not in name))


def collector_tasks(checkpoint, requested, family_act_dim, collector_name):
    """Tasks a family-specific collector may send to its environment.

    Defaults remain training-only. Explicit task lists may include held-out
    tasks for test records, but can never cross the environment's action
    family.
    """
    if requested is None:
        # A joint checkpoint's statistics legitimately span both families, but
        # an environment collector must only receive tasks it can instantiate.
        return tuple(
            task for task in training_tasks(checkpoint)
            if native_action_dim(checkpoint, task) == family_act_dim
        )
    tasks = list(requested)
    unknown = set(tasks) - set(checkpoint.get("tasks", []))
    if unknown:
        raise ValueError(f"collector tasks not present in checkpoint: {sorted(unknown)}")
    wrong = [(task, native_action_dim(checkpoint, task)) for task in tasks if native_action_dim(checkpoint, task) != family_act_dim]
    if wrong:
        detail = ", ".join(f"{task} ({dim}-D)" for task, dim in wrong)
        route = "the LIBERO failure collector" if family_act_dim == 4 and any(dim == 7 for _, dim in wrong) else "a matching-family collector"
        raise ValueError(f"{collector_name} cannot collect {detail}; use {route}")
    return tuple(tasks)


def encoder_spec(checkpoint):
    """Encoder identity in the joint (top-level) or legacy (report.enc) schema."""
    if "encoder" in checkpoint:
        return checkpoint["encoder"]
    return checkpoint.get("report", {}).get("enc")


def output_action_dim(checkpoint):
    d_out = int(checkpoint["config"]["d_out"])
    if d_out % unify.CHUNK:
        raise ValueError(f"policy output {d_out} is not {unify.CHUNK} equal action steps")
    return d_out // unify.CHUNK


def native_action_dim(checkpoint, task=None):
    act_in = checkpoint["config"].get("act_in")
    if isinstance(act_in, Mapping):
        if task is None:
            values = {int(value) for value in act_in.values()}
            if len(values) != 1:
                raise ValueError("task is required for a multi-family action schema")
            return values.pop()
        if task not in act_in:
            raise KeyError(f"no native action dimension for task {task!r}")
        return int(act_in[task])
    if act_in is not None:
        return int(act_in)
    return output_action_dim(checkpoint)


def native_action(policy_output, checkpoint, task=None, family_act=None):
    """First policy action in the environment's native space.

    The joint policy emits 7-D steps.  Meta-World is projected with
    unify.native_action, which selects indices (0, 1, 2, 6); taking [:4]
    would incorrectly execute the first rotation value as gripper.
    """
    output_dim = output_action_dim(checkpoint)
    family_act = native_action_dim(checkpoint, task) if family_act is None else int(family_act)
    if output_dim == family_act:
        return policy_output[..., :family_act]
    if output_dim == unify.ACT:
        return unify.native_action(policy_output, family_act)
    raise ValueError(f"cannot project {output_dim}-D policy steps to {family_act}-D native actions")


def canonical_record_actions(actions, checkpoint, task=None):
    """Executed native commands -> the policy's per-step action schema."""
    output_dim = output_action_dim(checkpoint)
    native_dim = actions.shape[-1]
    expected_native = native_action_dim(checkpoint, task)
    if native_dim != expected_native:
        raise ValueError(f"record has {native_dim}-D actions, expected {expected_native} for {task!r}")
    if native_dim == output_dim:
        return actions
    if native_dim == 4 and output_dim == unify.ACT:
        out = actions.new_zeros(*actions.shape[:-1], unify.ACT)
        out[..., list(unify.MW_ACT_INDEX)] = actions
        return out
    raise ValueError(f"cannot lift {native_dim}-D record actions to {output_dim}-D policy actions")


def pad_proprio(proprio, p_max):
    """Raw zero padding used by the policy input; legacy-width inputs stay unchanged."""
    width = proprio.shape[-1]
    if width > p_max:
        raise ValueError(f"record proprio width {width} exceeds checkpoint p_max {p_max}")
    if width == p_max:
        return proprio
    return torch.nn.functional.pad(proprio, (0, p_max - width))


def canonical_action_chunks(chunks, checkpoint):
    """Expert chunks -> exactly the policy checkpoint's output layout."""
    expected = int(checkpoint["config"]["d_out"])
    if chunks.shape[-1] == expected:
        return chunks
    if chunks.shape[-1] % unify.CHUNK:
        raise ValueError(f"expert chunk width {chunks.shape[-1]} is not divisible by {unify.CHUNK}")
    source_dim = chunks.shape[-1] // unify.CHUNK
    if output_action_dim(checkpoint) == unify.ACT:
        chunks = unify.unify_y(chunks, source_dim)
    if chunks.shape[-1] != expected:
        raise ValueError(f"cannot map {source_dim}-D expert steps to policy output width {expected}")
    return chunks


def apply_xyz_calibration(prediction, gain, offset):
    """Apply xyz calibration to every action step, preserving other axes."""
    step_dim = prediction.shape[-1] // unify.CHUNK
    if prediction.shape[-1] != unify.CHUNK * step_dim or step_dim not in (4, unify.ACT):
        raise ValueError(f"unsupported chunk shape {tuple(prediction.shape)}")
    shape = prediction.shape
    steps = prediction.reshape(*shape[:-1], unify.CHUNK, step_dim)
    calibrated = torch.cat(
        [gain.unsqueeze(-2) * steps[..., :3] + offset.unsqueeze(-2), steps[..., 3:]],
        dim=-1,
    )
    return calibrated.reshape(shape)


def record_horizon(record):
    schema = record.get("record_schema", {})
    horizon = schema.get("horizon", record.get("horizon", LEGACY_RECORD_HORIZON))
    horizon = int(horizon)
    if horizon <= 0:
        raise ValueError(f"record horizon must be positive, got {horizon}")
    return horizon


def record_schema(
    family,
    horizon,
    native_act_dim,
    policy_act_dim,
    action_layout,
    proprio,
    action_translation_unit,
    displacement_unit,
    meters_per_action_unit=None,
):
    action = {
        "stored": "executed_native_command",
        "native_dim": int(native_act_dim),
        "policy_dim": int(policy_act_dim),
        "layout": list(action_layout),
        "range": [-1.0, 1.0],
        "chunk": unify.CHUNK,
        "translation_unit": action_translation_unit,
    }
    if meters_per_action_unit is not None:
        action["meters_per_translation_unit"] = float(meters_per_action_unit)
    return {
        "version": SCHEMA_VERSION,
        "family": family,
        "horizon": int(horizon),
        "features": "frozen_encoder_output",
        "proprio": proprio,
        "action": action,
        "realized_displacement": {"stored": "rec.dp", "layout": ["dx", "dy", "dz"], "unit": displacement_unit},
    }


def load_feature_task(path, checkpoint, val_frac=0.1, seed=0):
    """Load legacy multi-encoder or current single-encoder cached frames."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    cached_name = data.get("task")
    name = cached_name if cached_name in checkpoint.get("tasks", []) else Path(path).stem
    episode = data["ep"]
    if "fs" in data:  # scripts/collect_features.py / fit_lowrank.py
        requested = checkpoint.get("report", {}).get("enc")
        if requested is not None and requested not in data["fs"]:
            raise ValueError(f"legacy feature cache lacks checkpoint encoder {requested!r} for {name}")
        key = requested if requested is not None else next(iter(data["fs"]))
        episodes = episode.unique()
        perm = episodes[torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed))]
        val = torch.isin(episode, perm[: max(1, int(len(episodes) * val_frac))])
        feature = data["fs"][key].float()
        source = data.get("src")
        encoder = key
        encoder_from = data.get("enc_paths", {}).get(key)
    elif "f" in data:  # scripts/mw_dino_features.py / scripts/libero_features.py
        val = episode % 10 == 9
        feature = data["f"].float()
        source = data.get("src")
        encoder = data.get("encoder")
        encoder_from = None
        expected = encoder_spec(checkpoint)
        if expected is not None and encoder is not None and _json_identity(expected) != _json_identity(encoder):
            raise ValueError(f"feature encoder does not match policy artifact for {name}")
    else:
        raise ValueError(f"unknown feature cache schema in {path}")

    target = data["y"].float().flatten(1)
    target = canonical_action_chunks(target, checkpoint)
    return {
        "name": name,
        "f": feature,
        "p": data["p"].float(),
        "y": target,
        "val": val,
        "src": source,
        "enc": encoder,
        "encoder_from": encoder_from,
    }


def delta_layout(checkpoint):
    config = checkpoint["config"]
    dims = [
        (int(config["d_in"]), int(config["hidden"])),
        (int(config["hidden"]), int(config["hidden"])),
        (int(config["hidden"]), int(config["d_out"])),
    ]
    rank = int(config["rank"])
    bias = bool(config["bias_delta"])
    share_b = bool(config.get("share_b", False))
    numel = sum(out * rank + (0 if share_b else rank * inp) + (out if bias else 0) for inp, out in dims)
    return {"dims": dims, "rank": rank, "bias_delta": bias, "share_b": share_b, "numel": numel}


def require_fixer_layout(checkpoint):
    layout = delta_layout(checkpoint)
    if not layout["share_b"]:
        raise ValueError("fixer requires share_b=True so task deltas share one coordinate system")
    return layout


def _json_identity(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _update_tensor(digest, name, tensor):
    tensor = tensor.detach().cpu().contiguous()
    digest.update(name.encode())
    digest.update(str(tensor.dtype).encode())
    digest.update(str(tuple(tensor.shape)).encode())
    digest.update(tensor.view(torch.uint8).numpy().tobytes())


def _checkpoint_digest(checkpoint, model_keys):
    digest = hashlib.sha256()
    core = {
        "config": checkpoint["config"],
        "p_max": checkpoint["p_max"],
        "encoder": encoder_spec(checkpoint),
        "layout": delta_layout(checkpoint),
    }
    # Preserve historical IDs while making an explicit input adapter part of
    # the policy identity.
    if checkpoint.get("input_schema") is not None:
        core["input_schema"] = checkpoint["input_schema"]
    digest.update(_json_identity(core).encode())
    for name in ("mean", "std"):
        _update_tensor(digest, f"norm.{name}", checkpoint["norm"][name])
    for name in sorted(model_keys):
        _update_tensor(digest, name, checkpoint["model"][name])
    return digest.hexdigest()


def base_identity(checkpoint):
    keys = [name for name in checkpoint["model"] if name.startswith("base.") or name.startswith("B.")]
    return _checkpoint_digest(checkpoint, keys)


def artifact_identity(checkpoint):
    return _checkpoint_digest(checkpoint, checkpoint["model"].keys())


def assert_compatible_parent(parent, candidate, allow_input_schema_transition=False):
    if base_identity(parent) != base_identity(candidate):
        compatible_transition = False
        if allow_input_schema_transition and parent.get("input_schema") is None and candidate.get("input_schema") is not None:
            without_schema = dict(candidate)
            without_schema.pop("input_schema", None)
            compatible_transition = base_identity(parent) == base_identity(without_schema)
        if not compatible_transition:
            raise ValueError("policy base / encoder / normalisation / input-schema identity differs from parent")
    if delta_layout(parent) != delta_layout(candidate):
        raise ValueError("policy delta layout differs from parent")


def assert_only_task_delta_changed(parent, candidate, task):
    """A written/repaired child may alter only `task`'s delta parameters."""
    parent_state, candidate_state = parent["model"], candidate["model"]
    if set(parent_state) != set(candidate_state):
        raise ValueError("child model state keys differ from parent")
    target_prefix = "delta." + _prefix(task)
    target_keys = [name for name in parent_state if name.startswith(target_prefix)]
    if not target_keys:
        raise ValueError(f"target task {task!r} has no delta slot")
    changed_other = [
        name
        for name in parent_state
        if not name.startswith(target_prefix) and not torch.equal(parent_state[name].detach().cpu(), candidate_state[name].detach().cpu())
    ]
    if changed_other:
        raise ValueError(f"child changed non-target policy parameters: {changed_other[:5]}")


def replace_task_delta_state(parent, candidate_state, task):
    """Copy one task slot into the actual source state, preserving all others."""
    source_state = parent["model"]
    if set(source_state) != set(candidate_state):
        raise ValueError("candidate model state keys differ from source parent")
    target_prefix = "delta." + _prefix(task)
    target_keys = [name for name in source_state if name.startswith(target_prefix)]
    if not target_keys:
        raise ValueError(f"target task {task!r} has no delta slot")
    out = {name: tensor.detach().cpu().clone() for name, tensor in source_state.items()}
    for name in target_keys:
        if source_state[name].shape != candidate_state[name].shape:
            raise ValueError(f"candidate target slot shape differs for {name}")
        out[name] = candidate_state[name].detach().cpu().clone()
    return out


def make_child_checkpoint(parent, model_state, parent_path, task, kind, extra=None, parent_ref=None, allow_input_schema_transition=False):
    """Copy a checkpoint, replace its model, and stamp parent/base/layout IDs."""
    child = dict(parent)
    child["model"] = model_state
    if extra:
        child.update(extra)
    assert_compatible_parent(parent, child, allow_input_schema_transition)
    assert_only_task_delta_changed(parent, child, task)
    default_parent_ref = {
        "artifact_id": artifact_identity(parent),
        "base_id": base_identity(parent),
        "delta_layout": delta_layout(parent),
    }
    parent_ref = default_parent_ref if parent_ref is None else dict(parent_ref)
    if (
        parent_ref.get("artifact_id") != default_parent_ref["artifact_id"]
        or parent_ref.get("base_id") != default_parent_ref["base_id"]
        or parent_ref.get("delta_layout") != default_parent_ref["delta_layout"]
    ):
        raise ValueError("recorded parent reference does not identify the actual source checkpoint state")
    child["policy_artifact"] = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "task": task,
        "artifact_id": artifact_identity(child),
        "base_id": base_identity(child),
        "delta_layout": delta_layout(child),
        "parent": {
            "path": str(parent_path),
            "artifact_id": parent_ref["artifact_id"],
            "base_id": parent_ref["base_id"],
            "delta_layout": parent_ref["delta_layout"],
        },
    }
    if allow_input_schema_transition:
        child["policy_artifact"]["input_schema_transition"] = {
            "from": parent.get("input_schema"),
            "to": child.get("input_schema"),
        }
    return child


def save_child_checkpoint(path, parent, model_state, parent_path, task, kind, extra=None, parent_ref=None, allow_input_schema_transition=False):
    child = make_child_checkpoint(
        parent, model_state, parent_path, task, kind, extra, parent_ref,
        allow_input_schema_transition=allow_input_schema_transition,
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(child, path)
    return child
