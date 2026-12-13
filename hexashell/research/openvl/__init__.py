"""Native OpenVL visual evidence for RoboDojo. The kernel imports only the proxy."""

GUIDE = """
OpenVL visual evidence
* Call Visual_Grounding_Tool(query, camera or image_id) to get a binding_id and
  numbered candidate masks sorted left to right. Zoom_In_Tool(binding_id,
  candidate_number) shows detail. Recall_Images(image_ids) compares up to four
  archived pictures. Crops, annotations and recalled pixels retain capture time.
* robot.measure(text) checks candidate ambiguity first. On PerceptionChoiceRequired
  inspect the numbered image, then use o = robot.locate_candidate(binding_id, n)
  with its one-based number. This measures that mask and returns a native Thing.
  robot.find returns a native score-ordered list. Its indices are NOT OpenVL numbers.
  A mask is a hypothesis. Inspect found, geometry and uncertainty before acting.
  Never replay earlier actions in a stopped cell.
* robot.visual_candidate(binding_id, n) returns an interior pixel in the original
  current view. Use robot.to_world(p['camera'], (p['col'], p['row'])) and check
  the surface. robot.visual_project(image_id, row, col, plane_z) returns xyz_m and
  uncertainty conditional on a supplied height. A crop is not a calibrated view.
  Reacquire after motion. No image, projection or motion proves contact or success.
* robot.visual_data(binding_id) copies raw pred_boxes, pred_scores and COCO
  pred_masks. robot.visual_find(kind=None, tool=None, cell=None, call_index=None,
  limit=10) and robot.visual_context(reference, limit=10) query public history.
  Historical links identify provenance only. They never refresh geometry.
"""


def __getattr__(name):
    if name == "OpenVL":
        from .adapter import OpenVL
        return OpenVL
    raise AttributeError(name)
