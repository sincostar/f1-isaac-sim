"""Attached to the carton for interactive Isaac Sim timeline playback."""

import importlib.util
from pathlib import Path
from secrets import randbits

import omni.physx
import omni.physics.tensors as tensors
import omni.usd
from omni.behavior.scripting.core import BehaviorScript


class CartonBehavior(BehaviorScript):
    def on_init(self):
        self.subscription = self.hinges = self.sim = None

    def on_play(self):
        if self.subscription is None:
            self.subscription = (
                omni.physx.get_physx_interface().subscribe_physics_step_events(
                    self._step
                )
            )

    def _step(self, dt):
        if self.hinges is None:
            prim = self.stage.GetPrimAtPath(self.prim_path)
            script = prim.GetAttribute("omni:scripting:scripts").Get()[0].resolvedPath
            spec = importlib.util.spec_from_file_location(
                "carton_hinges", Path(script).with_name("hinges.py")
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.sim = tensors.create_simulation_view(
                "numpy", omni.usd.get_context().get_stage_id()
            )
            self.sim.set_subspace_roots("/")
            view = self.sim.create_articulation_view(
                str(self.prim_path) + "/CartonBody"
            )
            if view.count != 1:
                return
            self.hinges = module.CartonHinges(prim, view, randbits(64))
        self.hinges.step()

    def on_stop(self):
        self.subscription = self.hinges = self.sim = None

    def on_destroy(self):
        self.on_stop()
