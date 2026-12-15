# Copyright 2026 PyRUA-Lean Contributors. Adapted for HexaShell, Apache-2.0.
"""Offline RoboDojo integration using real HexaShell cameras, mask registration, geometry and kernel."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("openvlharness")
pytest.importorskip("pycocotools")

from test_vision import scene_and_table  # noqa: F401

from hexashell.kernel.host import CallFailed, Kernel
from hexashell.research.openvl import OpenVL
from hexashell.research.openvl.routing import assess_ambiguity
from hexashell.research.proxy import extend
from hexashell.robot.host import RobotHost
from hexashell.robot.proxy import Robot
from hexashell.robot.results import Thing
from hexashell.state import parse_obs


@pytest.fixture
def native(scene_and_table, tmp_path):  # noqa: F811
    scene, table = scene_and_table

    def act(action):
        table.apply(action)
        return table.step + 1, table.obs()

    pictures, events, measured = [], [], []
    host = RobotHost(SimpleNamespace(over=False, act=act), parse_obs(table.obs(), 1), scene=scene,
                     attach=lambda *args: pictures.append(args))
    v = OpenVL(host, events.append, root=tmp_path / "visual", initial_images=host.snap.images,
               measured=measured.append)
    return SimpleNamespace(v=v, robot=extend(Robot, {"openvl"})(v.dispatch), pictures=pictures,
                           events=events, measured=measured, table=table, host=host, scene=scene)


def ground(v, query="block", **kwargs):
    v.before_tool("Visual_Grounding_Tool")
    result = v.invoke("Visual_Grounding_Tool", dict(query=query, **kwargs))
    packet = v.after_tool(result)
    assert packet["images"] == result["images"]
    assert packet["binding_ids"] == result["binding_ids"]
    assert "pred_masks" not in json.dumps(packet)
    assert "pred_masks" not in json.dumps(result)
    return result


def test_three_capabilities_and_original_bindings(native):
    v, r = native.v, native.robot
    assert {s["function"]["name"] for s in v.tools()} == {
        "Visual_Grounding_Tool", "Zoom_In_Tool", "Recall_Images"}
    assert "frame_0001" in v.prompt()
    result = ground(v, camera="cam_head")
    binding = result["binding_ids"][0]
    assert len(result["candidates"]) == 2
    assert result["candidates"][0]["box_px"][0] < result["candidates"][1]["box_px"][0]
    assert result["images"][0] == result["data"]["rendered_image"]
    raw = r.visual_data(binding)
    assert len(raw["data"]["pred_masks"]) == 2
    raw["data"]["pred_masks"].clear()
    assert len(r.visual_data(binding)["data"]["pred_masks"]) == 2
    v.before_tool("Zoom_In_Tool")
    zoom = v.invoke("Zoom_In_Tool", dict(binding_id=binding, candidate_number=2, padding=10))
    packet = v.after_tool(zoom)
    assert zoom["argument_adjustment"]["effective_padding"] == 50
    assert zoom["images"] == packet["images"]
    crop = zoom["images"][0]
    assert v.frame_context(crop)["parent_image_id"] == result["source"]["image_id"]
    assert not v.frame_context(crop)["current_camera_pixels"]
    assert not np.array_equal(native.pictures[-1][1], native.host.snap.images["head"])
    v.before_tool("Recall_Images")
    recall = v.invoke("Recall_Images", dict(image_ids=[crop, "frame_0001"]))
    assert np.array_equal(native.pictures[-1][1], native.host.snap.images["head"])
    assert v.after_tool(recall)["images"] == [crop, "frame_0001"]
    assert native.table.step == 0
    assert v.summary()["trace_error_count"] == 0
    assert json.loads((v.root / "manifest.json").read_text())["groundings"][binding]["query"] == "block"


def test_ambiguous_text_stops_cell_selected_mask_to_native_thing(native, tmp_path):
    v = native.v
    kernel = Kernel(tmp_path / "work", v.dispatch, research="openvl")
    kernel.start()
    try:
        v.before_tool()
        result = kernel.run("prior=17\nrobot.measure('block')\nrobot.wait(1)")
        assert "PerceptionChoiceRequired" in result.error
        packet = v.after_tool(dict(error=result.error))
        route = packet["routed_perception"][0]
        assert route["route_status"] == "choice_required"
        assert route["images"] == packet["images"]
        assert not native.scene.things() and native.table.step == 0
        # Only the native multi-view calls. No extra text segmentation to make the annotation.
        assert len([c for c in native.scene.sam.calls if c["text"] == "block"]) == 3
        binding = route["binding_ids"][0]
        v.before_tool()
        result = kernel.run(f"""
p = visual_candidate({binding!r}, 2)
xyz = robot.visual_project(p["source"]["image_id"], p['row'], p['col'], 0.81)
assert xyz.status == "ok" and xyz.xyz_m == xyz["xyz_m"]
o = robot.locate_candidate({binding!r}, 2)
assert o.found and o.center[0] > 0
print(prior, o.id)
""")
        assert not result.error and "17 1" in result.output
        selected = v.after_tool()
        assert set(selected) == {"measurement_evidence"}
        link, = selected["measurement_evidence"]
        assert link["binding_id"] == binding and link["candidate_number"] == 2
        assert link["selection"] == "explicit" and link["instance_id"] == native.measured[-1].id
        assert link["source_image_id"] == route["source"]["image_id"] and link["current_eligible"]
        assert isinstance(native.measured[-1], Thing)
        assert native.scene.things()[0] is native.measured[-1]
        assert not native.table.step
        evidence = native.robot.visual_find(kind="selected_mask_geometry")[0]
        record = native.robot.visual_context(evidence["reference"])["record"]
        assert record["result"]["binding_id"] == binding
        assert record["result"]["candidate_number"] == 2
        assert v.summary()["trace_error_count"] == 0
    finally:
        kernel.close()


def test_find_and_single_measure_preserve_native_types_and_mask_identity(native):
    v, r = native.v, native.robot
    v.before_tool()
    masks = r.find("head", "block")
    packet = v.after_tool()
    assert len(masks) == 2 and packet["routed_perception"][0]["route_status"] == "explicit_mask_list"
    v.before_tool()
    first = r.measure(masks[0])
    assert isinstance(first, Thing)
    second = r.measure("red block")
    assert second.found
    assert r.find("head", at=masks[0].centroid)
    delivery = v.after_tool()
    assert set(delivery) == {"measurement_evidence"}
    by_mask, automatic = delivery["measurement_evidence"]
    assert by_mask["selection"] == "mask" and by_mask["instance_id"] == first.id
    assert by_mask["binding_id"] == packet["routed_perception"][0]["binding_ids"][0]
    assert by_mask["candidate_number"] == 2  # first native mask is the rightmost, not OpenVL #1
    assert automatic["selection"] == "automatic" and automatic["instance_id"] == second.id
    assert automatic["current_eligible"] and automatic["candidate_number"] == 2  # weak blue proposal remains #1
    assert by_mask["current_eligible"] == (first.id != second.id)
    assert automatic["source_image_id"] == v.groundings[automatic["binding_id"]]["source_image_id"]
    assert automatic["source_step"] == native.table.step
    assert automatic["source_seq"] == native.host.snap.seq
    assert len(json.dumps(delivery)) < 800
    assert v.summary()["automatic_grounding_calls"] == 2
    assert native.scene.text_proposals is None
    v.before_tool()
    assert not r.measure("not-a-real-colour").found
    absent, = v.after_tool()["measurement_evidence"]
    assert not absent["found"] and not absent["current_eligible"]
    assert absent["instance_id"] is None and absent["candidate_number"] is None
    archived = [e for e in native.events if e["kind"] == "openvl_automatic_perception_result"][-1]
    assert archived["payload"]["route_status"] == "no_usable_instance"
    assert not archived["payload"]["candidates"]


def test_measurement_handoff_rechecks_motion_and_remeasurement(native):
    v, r = native.v, native.robot
    binding = ground(v)["binding_ids"][0]
    v.before_tool()
    r.locate_candidate(binding, 2)
    r.wait(1)
    current = r.measure("red block")
    packet = v.after_tool()
    previous, latest = packet["measurement_evidence"]
    assert previous["source_step"] == 0 and not previous["current_eligible"]
    assert latest["source_step"] == 1 and latest["current_eligible"]
    assert previous["action_revision"] < latest["action_revision"]
    assert not any(k in json.dumps(packet) for k in ("pred_masks", "image_contexts", "boxes", "candidates"))
    assert len(native.pictures) == 1  # only explicit Grounding delivered pixels
    v.before_tool()
    assert not v.after_tool()
    assert current.found
    v.before_tool()
    item = r.measure("red block")
    assert r.measure(item).found
    link, renewed = v.after_tool()["measurement_evidence"]
    assert not link["current_eligible"]  # same-step native refresh replaced its measurement
    assert renewed["current_eligible"] and renewed["selection"] == "remeasure"
    assert renewed["prior_measurement_id"] == link["measurement_id"]
    assert renewed["binding_id"] is None and renewed["candidate_number"] is None


def test_measurement_handoff_handles_stale_mask_and_lagged_camera(native):
    v, r = native.v, native.robot
    v.before_tool()
    mask = r.find("head", "red block")[0]
    r.wait(1)
    assert r.measure(mask).found
    old, = v.after_tool()["measurement_evidence"]
    assert not old["current_eligible"] and old["source_step"] == 0
    v.before_tool()
    native.host.snap.pictures_behind = 1
    assert r.measure("red block").found
    delayed, = v.after_tool()["measurement_evidence"]
    assert not delayed["current_eligible"]


def test_compact_handoff_is_bounded_and_does_not_claim_edited_masks(native):
    from copy import deepcopy

    v, r = native.v, native.robot
    v.before_tool()
    first = r.find("head", "red block")[0]
    changed = deepcopy(first)
    changed.pixels = np.roll(first.pixels, 10, axis=1)
    r.measure(changed, cams=["head"])
    assert not v.after_tool().get("measurement_evidence")
    v.before_tool()
    for _ in range(10):
        assert r.measure(first, cams=["head"]).found
    links = v.after_tool()["measurement_evidence"]
    assert len(links) == 8 and len({r["measurement_id"] for r in links}) == 8
    assert [r["current_eligible"] for r in links] == [False] * 7 + [True]


def test_frame_epoch_history_and_caught_ambiguity(native):
    v, r = native.v, native.robot
    v.before_tool()
    r.look("head")
    r.camera("head")
    r.camera("head")
    with pytest.raises(CallFailed, match="PerceptionChoiceRequired"):
        r.measure("block")
    r.wait(1)
    packet = v.after_tool()
    route = packet["routed_perception"][0]
    assert route["source"]["source_step"] == 0 and not route["source"]["current_camera_pixels"]
    assert len(packet["visual_geometry_context"]) == 1
    assert packet["visual_geometry_context"][0]["status"] == "historical"
    assert not packet["visual_images"][0]["current_camera_pixels"]
    binding = route["binding_ids"][0]
    with pytest.raises(CallFailed, match="current original"):
        r.locate_candidate(binding, 2)
    with pytest.raises(CallFailed, match="current original"):
        r.visual_candidate(binding, 1)
    assert not r.visual_data(binding)["source"]["current_camera_pixels"]
    action = r.visual_find(kind="action")[0]
    context = r.visual_context(action["reference"])
    assert context["historical"] and not context["current_target"]
    assert context["record"]["environment_steps"] == 1
    assert context["record"]["environment_steps_before"] == 0
    assert r.visual_context(binding)["record"]["kind"] == "grounding"
    assert r.visual_find(kind="exception")
    fresh = ground(v)
    assert fresh["source"]["current_camera_pixels"]
    assert fresh["source"]["image_id"] != route["source"]["image_id"]
    historic = ground(v, image_id=route["source"]["image_id"])
    assert historic["source"]["source_step"] == 0 and not historic["source"]["current_camera_pixels"]
    assert not r.visual_data(binding)["source"]["current_camera_pixels"]
    assert v.summary()["trace_error_count"] == 0


def test_projection_lineage_and_source_pixel_checks(native):
    v, r = native.v, native.robot
    result = ground(v)
    source, annotation = result["source"]["image_id"], result["images"][0]
    assert r.visual_project(annotation, 160, 273, .8)["source"]["image_id"] == source
    zoom = v.invoke("Zoom_In_Tool", dict(image_id=source, coord_space="pixels", coords=[234, 120, 375, 240]))
    crop = zoom["images"][0]
    with pytest.raises(CallFailed, match="current original"):
        r.visual_project(crop, 30, 60, .8)
    r.look("head", grid=True)
    assert not v.frame_context(v._delivered[-1])["current_camera_pixels"]
    native.host.snap.images["head"][0, 0, 0] ^= 1
    with pytest.raises(CallFailed, match="pixels differ"):
        r.visual_project(source, 160, 273, .8)
    with pytest.raises(CallFailed, match="pixels differ"):
        r.visual_candidate(result["binding_ids"][0], 1)


def test_lagged_pixels_ineligible_and_dry_run_keeps_capture(native):
    v, r = native.v, native.robot
    r.goto("right", (.22, -.13, .91), pitch=90, dry_run=True)
    assert v.frame_context("frame_0001")["current_camera_pixels"]
    native.host.snap.pictures_behind = 1
    assert not v.frame_context("frame_0001")["current_camera_pixels"]
    with pytest.raises(CallFailed, match="current original"):
        r.visual_project("frame_0001", 160, 273, .8)


def test_missing_delivery_never_claims_visual_evidence(native):
    v, r = native.v, native.robot
    def limit(*_):
        raise CallFailed("RobotError", "picture limit")
    v._attach = limit
    for call in (lambda: r.measure("block"), lambda: r.look("head"),
                 lambda: v.invoke("Recall_Images", dict(image_ids=["frame_0001"]))):
        v.before_tool()
        with pytest.raises(CallFailed, match="picture limit"):
            call()
        assert not v.after_tool().get("images")


def test_failed_grounding_has_no_implicit_geometry(native, monkeypatch):
    def bad(*_):
        raise ValueError("invalid proposals")
    monkeypatch.setattr(native.v, "_invoke", bad)
    with pytest.raises(CallFailed, match="PerceptionRoutingError"):
        native.robot.measure("block")
    assert not native.scene.things() and native.scene.text_proposals is None
    assert native.v.after_tool()["routed_perception"][0]["route_status"] == "grounding_error"


@pytest.mark.parametrize("name,args", [
    ("Recall_Images", dict(image_ids=[])),
    ("Recall_Images", dict(image_ids=["frame_0001"] * 5)),
    ("Visual_Grounding_Tool", dict(query="red", camera="head", image_id="frame_0001")),
    ("Zoom_In_Tool", dict(image_id="frame_0001", coords=[0, 0, 642, 480], coord_space="pixels")),
    ("Zoom_In_Tool", dict(image_id="frame_0001", coords=[[5, 10, 35, 100]])),
])
def test_validation(native, name, args):
    with pytest.raises(ValueError):
        native.v.invoke(name, args)


def canonical(scores, masks):
    from pycocotools import mask as mask_utils
    return {"boxes": [[0, 0, m.shape[1], m.shape[0]] for m in masks],
            "scores": list(scores), "size": list(masks[0].shape) if masks else [30, 40],
            "masks": [mask_utils.encode(np.asfortranarray(m, dtype=np.uint8))["counts"].decode() for m in masks]}


def distinct_masks():
    a = np.zeros((30, 40), dtype=bool)
    b = a.copy()
    a[5:15, 5:15] = True
    b[5:15, 25:35] = True
    return a, b


def test_same_score_distinct_masks_require_selection_and_preserve_numbers():
    a, b = distinct_masks()
    data = canonical([.97265625, .97265625], [a, b])
    out = assess_ambiguity(data)
    assert out["choice_required"] and out["competitive_candidate_numbers"] == [1, 2]
    assert out["hypothesis_groups"] == [
        {"representative_number": 1, "candidate_numbers": [1]},
        {"representative_number": 2, "candidate_numbers": [2]}]
    assert len(data["masks"]) == 2 and data["scores"] == [.97265625, .97265625]


def test_duplicate_masks_do_not_create_false_instance_choice():
    a, _ = distinct_masks()
    data = canonical([.94, .95], [a, a])
    out = assess_ambiguity(data)
    assert not out["choice_required"]
    assert out["hypothesis_groups"] == [{"representative_number": 2, "candidate_numbers": [2, 1]}]
    assert len(data["masks"]) == 2  # No renumbering or data deletion.


def test_score_margin_is_inclusive_and_configurable():
    a, b = distinct_masks()
    assert assess_ambiguity(canonical([.9, .8], [a, b]))["choice_required"]
    assert not assess_ambiguity(canonical([.9, .799], [a, b]))["choice_required"]
    assert assess_ambiguity(canonical([.9, .75], [a, b]), score_margin=.2)["choice_required"]


def test_iou_margin_is_inclusive_and_configurable():
    a, _ = distinct_masks()
    b = a.copy()
    b[5, 5:15] = False  # Exactly 90 shared pixels over 100 union pixels.
    data = canonical([.9, .9], [a, b])
    assert not assess_ambiguity(data)["choice_required"]
    assert assess_ambiguity(data, duplicate_mask_iou=.91)["choice_required"]


def test_empty_masks_mean_no_effective_candidates():
    out = assess_ambiguity(canonical([.9], [np.zeros((30, 40), dtype=bool)]))
    assert not out["choice_required"] and out["reason"] == "no_valid_candidates"
    assert out["empty_candidate_numbers"] == [1]

def test_missing_mask_or_score_fails_assessment_explicitly():
    a, b = distinct_masks()
    data = canonical([.9, .9], [a, b])
    data["masks"] = None
    with pytest.raises(ValueError, match="aligned"):
        assess_ambiguity(data)
    data = canonical([.9, .9], [a, b])
    data["scores"] = [float("nan"), .9]
    with pytest.raises(ValueError, match="finite"):
        assess_ambiguity(data)


def test_plain_look_is_current_but_overlays_and_crops_are_derived(native):
    v, r = native.v, native.robot
    v.before_tool()
    r.look("head", note="original")
    r.look("head", grid=True)
    r.look("head", crop=(0, 0, 120, 100))
    r.look(["head", "left_wrist"], tile=True)
    packet = v.after_tool()
    assert [f["current_camera_pixels"] for f in packet["visual_images"]] == [True, False, False, False]
    assert [f["camera"] for f in packet["visual_images"]] == ["head", None, None, None]
    assert np.array_equal(native.pictures[0][1], native.host.snap.images["head"])
    raw = packet["images"][0]
    binding = ground(v, image_id=raw)["binding_ids"][0]
    assert r.visual_candidate(binding, 2)["source"]["image_id"] == raw


def test_no_masks_no_annotation_and_no_false_choice(native):
    v, r = native.v, native.robot
    v.before_tool()
    assert not r.find("head", "unknown")
    assert not v.after_tool()
    v.before_tool("Visual_Grounding_Tool")
    result = v.invoke("Visual_Grounding_Tool", {"query": "unknown"})
    packet = v.after_tool(result)
    assert not result["images"] and not result["candidates"]
    assert not packet.get("images") and not native.pictures
    assert not v.choice_boundaries


def test_optional_archiving_errors_dont_change_measurements(native, monkeypatch):
    v, r = native.v, native.robot
    def broken(*_):
        raise OSError("archive not writable")
    monkeypatch.setattr(v, "_persist", broken)
    monkeypatch.setattr(v.history, "frame", broken)
    result = ground(v)
    assert r.locate_candidate(result["binding_ids"][0], 2).found
    assert v.summary()["trace_error_count"] > 0
    assert not native.table.step


def test_old_candidate_cannot_be_revived_by_identical_new_frame(native):
    v, r = native.v, native.robot
    first = ground(v)
    r.wait(1)
    second = ground(v)
    assert first["binding_ids"] != second["binding_ids"]
    assert first["source"]["native_image_id"] == second["source"]["native_image_id"]
    assert r.visual_candidate(second["binding_ids"][0], 1)["source"]["current_camera_pixels"]
    with pytest.raises(CallFailed, match="current original"):
        r.locate_candidate(first["binding_ids"][0], 1)


def test_remeasure_after_motion_registers_actual_views_without_promoting_old_binding(native):
    v, r = native.v, native.robot
    first = ground(v, query="red block")
    binding = first["binding_ids"][0]
    v.before_tool()
    original = r.locate_candidate(binding, 2, cams=["head"])
    assert original.found and original.views == ["head"]
    previous, = v.after_tool()["measurement_evidence"]
    v.before_tool()
    r.wait(1)
    step = native.table.step
    fresh = r.measure(original)
    assert fresh.found and len(fresh.views) > 1 and fresh.id == original.id
    calls = len(native.scene.sam.calls)
    packet = v.after_tool()
    assert set(packet) == {"measurement_evidence"} and len(native.pictures) == 1
    link, = packet["measurement_evidence"]
    assert link["selection"] == "remeasure" and link["instance_id"] == original.id
    assert link["prior_measurement_id"] == previous["measurement_id"]
    assert link["binding_id"] is None and link["candidate_number"] is None
    assert link["current_eligible"] and link["source_step"] == step
    assert set(link["view_image_ids"]) == set(fresh.views)
    for cam, ref in link["view_image_ids"].items():
        source = v.frame_context(ref)
        assert source["camera"] == cam and source["source_step"] == step
        assert source["current_camera_pixels"] and source["phase"] == "native_measurement"
        assert ref != previous["source_image_id"]
    with pytest.raises(CallFailed, match="current original"):
        r.locate_candidate(binding, 2)
    context = r.visual_context(link["measurement_id"])
    assert context["historical"] and not context["current_target"]
    assert previous["measurement_id"] in context["record"]["links"]
    assert r.visual_context(previous["measurement_id"])["record"]["result"]["binding_id"] == binding
    assert native.table.step == step and calls == len(native.scene.sam.calls)


def test_failed_native_refresh_cannot_reuse_prior_geometry(native):
    v, r = native.v, native.robot
    v.before_tool()
    original = r.measure("red block")
    assert original.found
    native.table.boxes.clear()
    r.wait(1)
    lost = r.measure(original)
    assert not lost.found and lost.id == original.id
    old, latest = v.after_tool()["measurement_evidence"]
    assert not old["current_eligible"] and not latest["current_eligible"]
    assert latest["prior_measurement_id"] == old["measurement_id"]
    assert not latest["found"] and latest["binding_id"] is None
    assert not latest["view_image_ids"] and latest["source_image_id"] is None
    assert latest["instance_id"] == old["instance_id"]


def test_pixel_and_native_mask_retain_their_source_without_guessing_a_binding(native):
    v, r = native.v, native.robot
    view = native.scene.view("head")
    xy = view.camera.pixel(native.table.boxes[0].center)
    v.before_tool()
    measured = r.measure(("head", xy))
    assert measured.found
    pixel, = v.after_tool()["measurement_evidence"]
    assert pixel["selection"] == "pixel" and pixel["current_eligible"]
    assert pixel["binding_id"] is None and pixel["camera"] == "head"
    v.before_tool()
    mask = r.find("head", at=xy)[0]
    assert r.measure(mask).found
    current, = v.after_tool()["measurement_evidence"]
    assert current["selection"] == "native_mask" and current["current_eligible"]
    v.before_tool()
    r.wait(1)
    old = r.measure([mask])
    assert old.found
    stale, = v.after_tool()["measurement_evidence"]
    assert not stale["current_eligible"] and stale["source_image_id"] is None
    assert stale["view_image_ids"]["head"] is None


def test_grounding_and_ambiguous_measure_offer_specific_current_binding(native):
    v, r = native.v, native.robot
    prompt = v.prompt()
    assert "robot.measure(o" in prompt and "not an integer id" in prompt
    raw = ground(v)
    assert f"robot.locate_candidate('{raw['binding_ids'][0]}', n)" in raw["selection_hint"]
    v.before_tool()
    with pytest.raises(CallFailed, match="PerceptionChoiceRequired"):
        r.measure("block")
    route, = v.after_tool()["routed_perception"]
    assert "data" not in route and "evidence" not in route
    assert route["binding_ids"][0] in route["selection_hint"]
    assert route["binding_ids"] != raw["binding_ids"]
    assert len(route["candidates"]) == 2 and len(route["images"]) == 1
    v.before_tool()
    with pytest.raises(CallFailed, match="PerceptionChoiceRequired"):
        r.measure("block")
    r.wait(1)
    stale, = v.after_tool()["routed_perception"]
    assert "locate_candidate" not in stale["selection_hint"]
    assert not stale["source"]["current_camera_pixels"]
    historical = ground(v, image_id=raw["source"]["image_id"])
    assert "locate_candidate" not in historical["selection_hint"]


def test_mixed_current_and_stale_mask_views_invalidate_entire_measurement(native):
    v, r = native.v, native.robot
    earlier = r.find("left_wrist", "red block")[0]
    r.wait(1)
    current = r.find("head", "red block")[0]
    v.before_tool()
    item = r.measure([current, earlier])
    assert item.found and len(item.views) == 2
    link, = v.after_tool()["measurement_evidence"]
    assert link["source_image_id"] and v.frame_context(link["source_image_id"])["current_camera_pixels"]
    assert link["view_image_ids"]["left_wrist"] is None
    assert not link["current_eligible"]


def test_integer_refresh_uses_fresh_native_measurement_only_for_unique_instance(native):
    v, r = native.v, native.robot
    with pytest.raises(CallFailed, match="numbered mask"):
        r.measure(1)
    v.before_tool()
    original = r.measure("red block")
    first, = v.after_tool()["measurement_evidence"]
    r.wait(1)
    v.before_tool()
    refresh = r.measure(original.id)
    link, = v.after_tool()["measurement_evidence"]
    assert refresh.id == original.id and refresh.seq != original.seq and refresh.found
    assert link["selection"] == "remeasure" and link["current_eligible"]
    assert link["prior_measurement_id"] == first["measurement_id"]
    assert link["candidate_number"] is None and link["binding_id"] is None
    assert any(e["kind"] == "openvl_instance_id_resolved" for e in native.events)
    with pytest.raises(CallFailed, match="numbered mask"):
        r.measure(original.id + 1)
    ground(v)
    with pytest.raises(CallFailed, match="numbered mask"):
        r.measure(original.id)
    assert r.measure(refresh).id == original.id


def test_integer_refresh_rejects_multiple_instances(native):
    r = native.robot
    first = r.measure("red block")
    second = r.measure("blue block")
    assert first.id != second.id
    with pytest.raises(CallFailed, match="numbered mask"):
        r.measure(second.id)
    assert r.measure(second).id == second.id


def test_explicit_refresh_uses_saved_identity_and_current_pixels(native):
    v, r = native.v, native.robot
    v.before_tool()
    red = r.measure("red block")
    blue = r.measure("blue block")
    links = v.after_tool()["measurement_evidence"]
    prior = next(m for m in links if m["instance_id"] == red.id)
    r.wait(1)
    v.before_tool()
    refreshed = r.remeasure(red.id)
    link, = v.after_tool()["measurement_evidence"]
    assert refreshed.id == red.id != blue.id and refreshed.seq > red.seq
    assert link["current_eligible"] and link["prior_measurement_id"] == prior["measurement_id"]
    assert link["selection"] == "remeasure" and link["binding_id"] is None
    for invalid in (True, str(red.id), 99999):
        with pytest.raises(CallFailed, match="Thing.id"):
            r.remeasure(invalid)


def test_find_native_indices_are_separate_and_retire_after_motion(native):
    v, robot = native.v, native.robot
    v.before_tool()
    masks = robot.find("head", "block")
    before = [(m.id, m.score, m.pixels.copy()) for m in masks]
    calls = len(native.scene.sam.calls)
    route, = v.after_tool()["routed_perception"]
    assert route["native_masks"] == [
        {"index": 0, "mask_id": masks[0].id, "candidate_number": 2},
        {"index": 1, "mask_id": masks[1].id, "candidate_number": 1},
    ]
    assert "robot.measure(masks[i])" in route["selection_hint"]
    assert len(native.scene.sam.calls) == calls and not native.scene.things()
    for m, (identity, score, pixels) in zip(masks, before):
        assert (m.id, m.score) == (identity, score) and np.array_equal(m.pixels, pixels)
    v.before_tool()
    first = robot.measure(masks[0], cams=["head"])
    link, = v.after_tool()["measurement_evidence"]
    assert first.found and first.masks["head"].id == masks[0].id
    assert link["candidate_number"] == 2 and link["instance_id"] == first.id
    v.before_tool()
    robot.find("head", "block")
    robot.wait(1)
    stale, = v.after_tool()["routed_perception"]
    assert "native_masks" not in stale and "robot.measure" not in stale["selection_hint"]


@pytest.mark.parametrize("failure", ["picture_limit", "grounding"])
def test_optional_annotation_failure_preserves_native_find_only(native, monkeypatch, failure):
    v, robot = native.v, native.robot

    def fail(*args):
        raise CallFailed("RobotError", failure)

    monkeypatch.setattr(v, "_attach" if failure == "picture_limit" else "_invoke", fail)
    v.before_tool()
    masks = robot.find("head", "block")
    packet = v.after_tool()
    assert not packet.get("images")
    assert len(masks) == 2 and masks[0].score >= masks[1].score
    assert not native.scene.things() and not native.table.step
    assert native.scene.text_proposals is None
    assert not packet["routed_perception"][0].get("images")
    if failure == "picture_limit":
        assert any(e["kind"] == "openvl_annotation_unavailable" for e in native.events)
    else:
        assert packet["routed_perception"][0]["route_status"] == "grounding_error"
    v.before_tool()
    absent = robot.measure("not-a-real-colour")
    assert not absent.found and absent.id == 0
    with pytest.raises(CallFailed, match=failure):
        robot.measure("block")
    assert not native.scene.things()
    assert robot.measure(masks[0], cams=["head"]).found


def test_optional_find_annotation_does_not_suppress_episode_end(native, monkeypatch):
    from hexashell.kernel.host import Stop

    def end(*args):
        raise Stop("episode over")

    monkeypatch.setattr(native.v, "_invoke", end)
    with pytest.raises(Stop, match="episode over"):
        native.robot.find("head", "block")
    assert native.scene.text_proposals is None
