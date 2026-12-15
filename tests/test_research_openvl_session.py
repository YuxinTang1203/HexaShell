"""Session boundaries for OpenVL capture, selection and measurement provenance."""

import pytest

pytest.importorskip("openvlharness")
pytest.importorskip("pycocotools")

from test_research_openvl import native, scene_and_table  # noqa: F401

from hexashell.kernel.host import CallFailed


def test_cell_reset_keeps_the_identity_but_not_previous_evidence(native):  # noqa: F811
    visual, robot = native.v, native.robot
    visual.before_tool()
    robot.camera("head")
    red = robot.measure("red block")
    source = visual.measurement_source(red)
    packet = visual.after_tool()
    assert source["binding_id"] and packet["visual_geometry_context"]
    assert packet["measurement_evidence"] == [dict(source, current_eligible=True)]

    visual.before_tool()
    assert visual.measurement_source(red) == {}
    assert visual.after_tool() == {}

    visual.before_tool()
    renewed = robot.remeasure(red.id)
    link = visual.measurement_source(renewed)
    assert link["prior_measurement_id"] == source["measurement_id"]
    assert link["binding_id"] is None
    robot.camera("head")
    assert visual.measurement_source(renewed) == {}
    assert visual.after_tool()["measurement_evidence"] == [dict(link, current_eligible=True)]


def test_scene_hook_is_restored_on_success_and_choice_boundary(native):  # noqa: F811
    def previous(*args):
        pytest.fail("the host's original hook must stay suspended during routing")

    native.scene.text_proposals = previous
    native.v.before_tool()
    assert native.robot.measure("red block").found
    assert native.scene.text_proposals is previous
    with pytest.raises(CallFailed, match="PerceptionChoiceRequired"):
        native.robot.measure("block")
    assert native.scene.text_proposals is previous
    packet = native.v.after_tool()
    assert len(packet["measurement_evidence"]) == 1
    assert packet["routed_perception"][0]["route_status"] == "choice_required"
