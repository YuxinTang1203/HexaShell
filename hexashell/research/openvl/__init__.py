"""Native OpenVL visual evidence for RoboDojo. The kernel imports only the proxy."""

GUIDE = """
OpenVL visual evidence
* Call Visual_Grounding_Tool(query, camera or image_id) to get a binding_id and
  numbered candidate masks sorted left to right. Zoom_In_Tool(binding_id,
  candidate_number) shows detail. Recall_Images(image_ids) compares up to four
  archived pictures. Crops, annotations and recalled pixels retain capture time.
* After grounding, select the intended mask with robot.locate_candidate(binding_id, n).
  Repeating its text query can choose a different object. robot.measure(text)
  checks candidate ambiguity first. On PerceptionChoiceRequired
  inspect the numbered image, then use o = robot.locate_candidate(binding_id, n)
  with its one-based number. This measures that mask and returns a native Thing.
  For masks = robot.find(cam, text), inspect the score-ordered list and use
  robot.measure(masks[i]) on the chosen mask before moving. The zero-based
  list index i, Mask.id, one-based OpenVL number and Thing.id are distinct.
  A mask is a hypothesis. Inspect found, geometry and uncertainty before acting.
  Never replay earlier actions in a stopped cell.
* Keep the returned Thing o. After a viewpoint change, refresh with
  o = robot.measure(o, cams='auto') and check o.found and o.views. Pass a Thing,
  not an integer id. With a previously saved Thing.id use robot.remeasure(saved_id),
  even with multiple objects. Never pass a candidate number or list index as a Thing.id.
  A refresh may revise the geometry. If the match is uncertain, inspect the
  new masks. An old binding or a shared label cannot prove current identity.
* robot.visual_candidate(binding_id, n) returns an interior pixel in the original
  current view. Use robot.to_world(p['camera'], (p['col'], p['row'])) and check
  the surface. robot.visual_project(image_id, row, col, plane_z) returns xyz_m and
  uncertainty conditional on a supplied height. A crop is not a calibrated view.
  Reacquire after motion. No image, projection or motion proves contact or success.
* robot.visual_data(binding_id) copies raw pred_boxes, pred_scores and COCO
  pred_masks. robot.visual_find(kind=None, tool=None, cell=None, call_index=None,
  limit=10) and robot.visual_context(reference, limit=10) query public history,
  including measurement_id and prior_measurement_id links.
  Historical links identify provenance only. They never refresh geometry.
"""


def __getattr__(name):
    if name == "OpenVL":
        from .adapter import OpenVL
        return OpenVL
    raise AttributeError(name)
