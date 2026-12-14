"""Worker-side OpenVL helpers. Bindings, scene, archives and camera state stay on the host."""
from ...robot.proxy import RobotError


class PerceptionChoiceRequired(RobotError):
    """The scene has multiple competitive proposals. Read the numbered picture first."""


class PerceptionRoutingError(RobotError):
    """Grounding failed before a text measurement could choose an instance."""


class ProjectionResult(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class OpenVLMixin:
    def remeasure(self, instance_id, *, cams="auto"):
        """Refresh a previously measured Thing ID, never a candidate number or list index."""
        return self._call("openvl_remeasure", (instance_id,), {"cams": cams})

    def measure(self, target, *, cams="auto"):
        """Measure current words, Mask, pixel, masks or previous Thing. Ambiguous words need a choice."""
        try:
            return super().measure(target, cams=cams)
        except RobotError as exc:
            if str(exc).startswith("PerceptionChoiceRequired:"):
                raise PerceptionChoiceRequired(str(exc)) from None
            if str(exc).startswith("PerceptionRoutingError:"):
                raise PerceptionRoutingError(str(exc)) from None
            raise

    def locate_candidate(self, binding_id, candidate_number, *, cams="auto"):
        """Measure this current original Grounding mask, preserving its choice. Returns a Thing."""
        return self._call("openvl_locate_candidate", (binding_id, candidate_number), {"cams": cams})

    def visual_candidate(self, binding_id, candidate_number):
        """An interior (row, col) pixel of a current selected mask, not a world point."""
        return self._call("openvl_visual_candidate", (binding_id, candidate_number), {})

    def visual_data(self, binding_id):
        """Copy the native binding including raw pred_masks and original capture context."""
        return self._call("openvl_visual_data", (binding_id,), {})

    def visual_project(self, image_id, row, col, plane_z, *, pixel_sigma_px=1.0, plane_sigma_m=None):
        """Project a current camera pixel onto a hypothesized horizontal plane, in metres."""
        return ProjectionResult(self._call("openvl_visual_project", (image_id, row, col, plane_z),
                                           dict(pixel_sigma_px=pixel_sigma_px, plane_sigma_m=plane_sigma_m)))

    def visual_find(self, *, kind=None, tool=None, cell=None, call_index=None, limit=10):
        """Find matching public historical records, newest first."""
        return self._call("openvl_visual_find", (), dict(kind=kind, tool=tool, cell=cell,
                                                        call_index=call_index, limit=limit))

    def visual_context(self, reference, *, limit=10):
        """Read a history, binding or image reference and linked historical observations."""
        return self._call("openvl_visual_context", (reference,), dict(limit=limit))
