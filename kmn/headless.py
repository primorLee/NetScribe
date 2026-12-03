"""Run ManiSkill3 without any Vulkan device (state observations only).

In a container with NVIDIA_DRIVER_CAPABILITIES=compute,utility,video (no graphics capability), the NVIDIA
Vulkan ICD refuses to create an instance (same failure as SAPIEN issue #250). With
render_backend="none", ManiSkill already skips render components, lights and
cameras: every build path checks scene.can_render(). What still breaks is the eager
creation of render *resources*: sapien.render.RenderMaterial() / RenderTexture2D()
in SAPIEN's builders, its URDF loader, and task code. These objects are only consumed
by render components, which are never built in this mode, so placeholders are enough.

Call install() before creating any ManiSkill env.
"""

import sapien
import sapien.pysapien
import sapien.render
import sapien.wrapper.urdf_loader


def _noop(*args, **kwargs):
    return None


class _Placeholder:
    """Accepts any constructor arguments, attribute writes and method calls."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return _noop


class RenderMaterial(_Placeholder):
    pass


class RenderTexture2D(_Placeholder):
    pass


class RenderTexture(_Placeholder):
    pass


_PATCHED = {
    "RenderMaterial": RenderMaterial,
    "RenderTexture2D": RenderTexture2D,
    "RenderTexture": RenderTexture,
}


def install():
    """Swap render resources for placeholders and force render_backend="none"."""
    # SAPIEN's Python builders reach these classes through the compiled module
    # (`from .. import pysapien as sapien`), and the URDF loader imports the names
    # directly, so patch both places as well as the public sapien.render.
    for module in (sapien.render, sapien.pysapien.render):
        for name, cls in _PATCHED.items():
            setattr(module, name, cls)
    for name, cls in _PATCHED.items():
        if hasattr(sapien.wrapper.urdf_loader, name):
            setattr(sapien.wrapper.urdf_loader, name, cls)

    import mani_skill.envs.sapien_env as sapien_env

    if getattr(sapien_env.BaseEnv.__init__, "_kmn_headless", False):
        return
    orig_init = sapien_env.BaseEnv.__init__

    def init_without_render(self, *args, **kwargs):
        kwargs["render_backend"] = "none"
        orig_init(self, *args, **kwargs)

    init_without_render._kmn_headless = True
    sapien_env.BaseEnv.__init__ = init_without_render
