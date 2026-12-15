# HexaShell scripted camera check. Supply with HEXASHELL_SCRIPT; only dry runs.
print(robot.task)
robot.look("head")
# %%
objects = robot.find("head", "dark grey rectangular hub adapter with cable")
print(objects)
if objects:
    obj = robot.measure(objects[0])
    print(obj)
    if obj.found:
        plan = robot.fast_grasp(obj)
        print(plan)
        w = robot.agp(obj)
        cam = w.cameras[0]
        print(cam, w.pairs, w.on_plane(cam, w.pixels(cam), obj.top)["valid"].sum())
        if hasattr(w, "grip_section"):
            print("Conditional mask section", w.grip_section())
        if plan:
            print(robot.goto(**plan["pregrasp"], dry_run=True))
        refreshed = robot.measure(obj.id)  # exercise the single-instance compatibility path
        print("Same-instance remeasurement", refreshed)
        if refreshed.found:
            assert refreshed.id == obj.id
            try:
                w.mask(cam)
            except ValueError as exc:
                print("Retired geometry", exc)
            else:
                raise AssertionError("Old workspace still usable after remeasurement")
            current = robot.agp(refreshed)
            print("New cameras", current.cameras)
            if hasattr(current, "grip_section"):
                print("New section", current.grip_section())
