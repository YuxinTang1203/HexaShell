"""Compose only requested cell tools, keeping the benchmark's native Robot base."""


def extend(base, modules):
    mixins = []
    if "openvl" in modules:
        from .openvl.proxy import OpenVLMixin
        mixins.append(OpenVLMixin)
    if "gaph" in modules:
        from .gaph.proxy import GaphMixin
        mixins.append(GaphMixin)
    return type("Robot", (*mixins, base), {"__doc__": base.__doc__}) if mixins else base
