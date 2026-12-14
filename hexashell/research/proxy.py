"""Compose only requested cell tools, keeping the benchmark's native Robot base."""


def extend(base, modules):
    mixins = [AdaptiveMixin] if "adaptive" in modules else []
    if "openvl" in modules:
        from .openvl.proxy import OpenVLMixin
        mixins.append(OpenVLMixin)
    if "gaph" in modules:
        from .gaph.proxy import GaphMixin
        mixins.append(GaphMixin)
    return type("Robot", (*mixins, base), {"__doc__": base.__doc__}) if mixins else base


class AdaptiveMixin:
    """Object references are Scene IDs. Focus records intent only."""

    def focus(self, target=None, *, reference=None, operation="grasp", arm=None):
        """Bind future attempts to a measured Thing. Call without arguments to clear."""
        from .gaph.proxy import _id
        return self._call("adaptive_focus", (_id(target),),
                          dict(reference=_id(reference), operation=operation, arm=arm))

    def object_memory(self, target=None):
        """Read one object's history or a summary of tracked objects."""
        from .gaph.proxy import _id
        return self._call("adaptive_memory", (_id(target),), {})
