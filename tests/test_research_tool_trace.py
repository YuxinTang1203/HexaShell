"""The same snapshot rules must govern receipts, candidate choices and delivered images."""

from types import SimpleNamespace

import pytest

from hexashell.research.adaptive_guidance import current_choices
from hexashell.research.tool_trace import (
    current_measurement,
    delivered_images,
    picture_sources,
)


@pytest.mark.parametrize(
    "lag,mask_seq,step,eligible", [(0, 2, 4, True), (1, 2, 4, False), (0, 1, 4, False), (0, 2, 3, False)]
)
def test_candidate_and_receipt_use_the_same_snapshot(lag, mask_seq, step, eligible):
    snap = SimpleNamespace(pictures_behind=lag, seq=2, step=4)
    thing = SimpleNamespace(
        id=1,
        found=True,
        seq=2,
        step=step,
        views=["head"],
        warning=None,
        masks={"head": SimpleNamespace(seq=mask_seq)},
    )
    host = SimpleNamespace(snap=snap, scene=SimpleNamespace(things=lambda: [thing]))
    row = {"instance_id": 1, "current": True, "label": "cube", "source": {"measurement_id": "m1"}}
    objects = SimpleNamespace(query=lambda: {"objects": [row]})
    assert current_measurement(thing, snap) is eligible
    assert bool(current_choices(host, objects, None)) is eligible


@pytest.mark.parametrize(
    "raw,current,lag,eligible",
    [(True, True, 0, True), (False, True, 0, False), (True, False, 0, False), (True, True, 1, False)],
)
def test_alias_cannot_promote_stale_or_annotated_pixels(raw, current, lag, eligible):
    picture = SimpleNamespace(number=12, caption="camera", data=b"image")
    sources = dict(picture_sources([picture], 3, raw=raw, cameras=["head"]))
    visual = SimpleNamespace(
        frame_context=lambda _: {"current_camera_pixels": current, "pictures_behind": lag}
    )
    ((_, _, source),) = delivered_images([picture], sources, visual, ["alias"])
    assert source["current_at_delivery"] is eligible
    assert (source["call"], source["picture"], source["image_id"]) == (3, 12, "alias")
    assert "image_id" not in sources[12]
