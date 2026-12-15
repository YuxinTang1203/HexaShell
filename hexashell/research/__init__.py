"""Optional RoboDojo extensions. Keep this module free of host-only imports."""


def modules(profile: str) -> frozenset[str]:
    available = frozenset({"pos", "openvl", "gaph"})
    profile = profile.lower().strip()
    if profile in ("", "off"):
        return frozenset()
    if profile.startswith("adaptive_no_") and profile[12:] in available:
        return (available - {profile[12:]}) | {"adaptive"}
    if profile == "minimal_native":
        return available | {"minimal", "minimal_native"}
    if profile in ("minimal", "adaptive"):
        return available | {profile}
    if profile == "full":
        return available
    selected = frozenset(part.strip() for part in profile.split(","))
    if selected - available:
        raise ValueError("research must be off, minimal, minimal_native, full, adaptive, adaptive_no_{pos,openvl,gaph}, or a comma-separated subset of pos,openvl,gaph")
    return selected
