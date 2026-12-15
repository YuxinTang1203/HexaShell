"""Optional RoboDojo extensions. Keep this module free of host-only imports."""


def modules(profile: str) -> frozenset[str]:
    available = frozenset({"pos", "openvl", "gaph"})
    profile = profile.lower().strip()
    if profile in ("", "off"):
        return frozenset()
    if profile == "adaptive_no_agp":
        return available | {"adaptive", "no_agp"}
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
        raise ValueError("research must be off, minimal, minimal_native, full, adaptive, adaptive_no_{pos,openvl,gaph,agp}, or a comma-separated subset of pos,openvl,gaph")
    return selected


def request_limit(paired: int, research: int, *, enabled: bool) -> int:
    """Resolve HTTP attempts identically for live execution and archived trials."""
    for name, value in (("paired_request_limit", paired), ("research_max_requests", research)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    return paired or (research if enabled else 0)
