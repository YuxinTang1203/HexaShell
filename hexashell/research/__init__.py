"""Optional RoboDojo extensions. Keep this module free of host-only imports."""


def modules(profile: str) -> frozenset[str]:
    available = frozenset({"pos", "openvl", "gaph"})
    profile = profile.lower().strip()
    if profile in ("", "off"):
        return frozenset()
    if profile == "adaptive":
        return available | {"adaptive"}
    if profile == "full":
        return available
    selected = frozenset(part.strip() for part in profile.split(","))
    if selected - available:
        raise ValueError("research must be off, full, adaptive, or a comma-separated subset of pos,openvl,gaph")
    return selected
