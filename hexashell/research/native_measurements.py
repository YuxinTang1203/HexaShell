"""Expose current Scene estimates without a visual archive, image comparison or identity inference."""


class NativeMeasurements:
    def __init__(self, scene):
        self.scene = scene
        self._versions = {}
        self._counter = 0
        self._current = set()

    def observe(self, thing, *, current, source):
        if not thing.id:
            return dict(instance_id=None, current=False, status="unknown")
        new_info = current and thing.id not in self._current
        self._counter += 1
        self._versions[thing.id] = self._counter
        self._current.discard(thing.id)
        if current:
            self._current.add(thing.id)
        return dict(self.query(thing.id), new_info=bool(new_info))

    def query(self, instance_id=None):
        if instance_id is None:
            return dict(objects=[self.query(i) for i in sorted(self._current)])
        thing = next((o for o in self.scene.things() if o.id == instance_id), None)
        if thing is None or instance_id not in self._versions:
            return dict(instance_id=instance_id, current=False, status="unknown")
        snap = self.scene.host.snap
        current = (instance_id in self._current and not snap.pictures_behind
                   and (thing.seq, thing.step) == (snap.seq, snap.step))
        version = self._versions[instance_id]
        return dict(instance_id=thing.id, current=current, label=thing.label[:120], version=version,
                    status="measured" if current else "stale", warning=thing.warning, views=list(thing.views),
                    source=dict(measurement_id=f"native_{version}"), step=thing.step)

    def single_candidate(self, row):
        if not row["current"] or sum(o["current"] for o in self.query()["objects"]) != 1:
            return None
        return dict(instance_id=row["instance_id"], label=row["label"], provisional=True,
                    measurement_id=row["source"]["measurement_id"])

    def motion(self, **kwargs):
        self._current.clear()

    def suggest(self, instance_id, **kwargs):
        if not self.query(instance_id)["current"]:
            return dict(action="remeasure", reason="Refresh the intended Thing with robot.measure(thing).")
        return dict(action="reuse")
