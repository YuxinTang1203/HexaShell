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
        if plan:
            print(robot.goto(**plan["pregrasp"], dry_run=True))
