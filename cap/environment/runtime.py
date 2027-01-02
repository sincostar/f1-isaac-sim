"""Wire the simulated robot and carton together on a single 120 Hz clock."""
import omni.physx
import omni.physics.tensors as tensors
import omni.timeline
import omni.usd
from pxr import Gf, PhysicsSchemaTools

from .carton import IsaacCarton
from .cartons import DEFAULT_CARTON, canonical_carton
from .scene import load_scene
from ..robot.profiles import get_profile
from ..robot.isaac import IsaacRobot

DT = 1 / 120


class Workcell:
    def __init__(self, app, emit, threshold, profile=None):
        self.profile = profile or get_profile("g2")
        self.app, self.emit, self.threshold = app, emit, threshold
        self.ctx = omni.usd.get_context()
        self.timeline = omni.timeline.get_timeline_interface()
        self.physx = omni.physx.get_physx_interface()
        self.sub = None

    def reset(
        self,
        carton=DEFAULT_CARTON,
        carton_seed=7,
        torso_pitch=None,
        box_offset=(0.0, 0.0, 0.0),
        visual_stress="none",
        carton_physics="fixed", table_friction=.35, carton_mass_scale=1., box_yaw_deg=0.,
        stage_setup=None,
        carton_appearance=None, carton_contact=None,
        carton_contents=None, lighting="legacy", lighting_seed=0,
        custom_carton=None, table_model="legacy", torso_posture=None, camera_rig="nominal",
    ):
        self.close()
        carton = canonical_carton(carton)
        self.box_offset = tuple(float(v) for v in box_offset)
        stage = load_scene(self.ctx, carton, box_offset=self.box_offset, profile=self.profile,
                           visual_stress=visual_stress, carton_physics=carton_physics,
                           table_friction=table_friction, carton_mass_scale=carton_mass_scale,
                           box_yaw_deg=box_yaw_deg, carton_appearance=carton_appearance,
                           carton_contact=carton_contact, carton_contents=carton_contents,
                           lighting=lighting, lighting_seed=lighting_seed,
                           custom_carton=custom_carton, table_model=table_model, camera_rig=camera_rig)
        if stage_setup is not None:
            stage_setup(stage)
        IsaacRobot.prepare_stage(stage, self.profile)
        self.actors = {}
        self.body_touches = {}
        self.table_contacts = {}
        self.worktable_path = self.profile.workcell_root + "/Workcell/Worktable"
        self.tick = 0
        self.phase = "reset"
        # Contacts may arrive on Kit's first update, before articulation views exist.
        self.robot = self.carton = None
        self.pending_contacts = []
        self.sub = (
            omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
                self._contact
            )
        )
        if getattr(self, "gui", False):
            from omni.kit.viewport.utility import get_active_viewport
            from omni.kit.viewport.utility.camera_state import ViewportCameraState

            vp = get_active_viewport()
            vp.camera_path = "/OmniverseKit_Persp"
            camera = ViewportCameraState(viewport=vp)
            camera.set_position_world(Gf.Vec3d(1.73, -1.22, 1.87), True)
            camera.set_target_world(Gf.Vec3d(0.68, 0.11, 1.05), True)
        self.timeline.play()
        self.timeline.commit()
        self.app.update()
        self.timeline.set_auto_update(False)
        self.view = tensors.create_simulation_view("numpy", self.ctx.get_stage_id())
        self.view.set_subspace_roots("/")
        self.robot = IsaacRobot(stage, self.view, torso_pitch, self.step, self.profile,
                                torso_posture=torso_posture)
        self.carton = IsaacCarton(stage, self.view, carton, carton_seed, self.threshold,
                                  self.profile, custom_carton=custom_carton)
        for pair in self.pending_contacts:
            self._dispatch_contact(pair)
        self.pending_contacts.clear()
        self.step(90)

    def close(self):
        self.sub = None
        if self.timeline.is_playing():
            self.timeline.set_auto_update(True)
            self.timeline.stop()
            self.timeline.commit()
            self.app.update()

    def _contact(self, headers, data):
        for h in headers:
            if not h.num_contact_data:
                continue
            pair = []
            for actor in (h.actor0, h.actor1):
                if actor not in self.actors:
                    self.actors[actor] = str(PhysicsSchemaTools.intToSdfPath(actor))
                pair.append(self.actors[actor])
            if self.carton is None:
                self.pending_contacts.append(pair)
            else:
                self._dispatch_contact(pair)
            # CartonBody owns the rigid rim and walls. Keep this evidence
            # separate from the flap touches that qualify an opening.
            for i, actor in enumerate(pair):
                other = pair[1-i]
                if not other.startswith(self.profile.robot_root + "/Bodies/"):
                    continue
                collider = h.collider0 if i == 0 else h.collider1
                if collider not in self.actors:
                    self.actors[collider] = str(PhysicsSchemaTools.intToSdfPath(collider))
                shape = self.actors[collider]
                if actor == self.profile.box_path + "/CartonBody":
                    part = shape.rsplit("/", 1)[1]
                    self.body_touches[part, other.rsplit("/", 1)[1]] = self.tick
                if shape.startswith(self.worktable_path + "/"):
                    self.table_contacts.setdefault((other, shape), self.tick)

    def recent_carton_body_contacts(self):
        recent = {}
        for (part, link), tick in self.body_touches.items():
            if self.tick - tick <= 12:
                recent.setdefault(part, []).append(link)
        return {part: sorted(links) for part, links in recent.items()}

    def _dispatch_contact(self, pair):
        self.robot.contact(pair, self.tick)
        for flap, body in (pair, reversed(pair)):
            if flap.startswith(self.profile.box_path + "/") and body.startswith(self.profile.robot_root + "/Bodies/"):
                self.carton.contact(flap.rsplit("/", 1)[1], body.rsplit("/", 1)[1], self.tick)

    def step(self, count, phase=""):
        if phase:
            self.phase = phase
        for _ in range(count):
            self.tick += 1
            self.robot.before_step()
            self.carton.before_step()
            self.physx.update_simulation(DT, self.tick * DT)
            self.robot.after_step(self.tick)
            # Run the geometric audit independently of PhysX contact reporting,
            # including reset ticks and the tick that triggers a safety stop.
            panels = self.carton.panel_envelopes() if self.robot.check_reach else {}
            self.robot.check_envelopes(panels, self.tick, self.phase, external=self.robot.check_reach)
            if self.robot.safety_stop:
                self.phase = "safety.robot_collision"
                self.emit(self.snapshot())
                raise RuntimeError(f"Robot self-collision safety stop at physics tick {self.tick}")
            self.carton.after_step(self.tick)
            if getattr(self, "gui", False) and self.tick % 8 == 0:
                self.physx.update_transformations(True, True, False)
                self.app.update()
                if not self.app.is_running():
                    raise RuntimeError("Isaac Sim window closed")
            if self.tick % 12 == 0:
                self.emit(self.snapshot())

    def snapshot(self):
        return dict(
            step=self.tick,
            sim_s=round(self.tick * DT, 2),
            phase=self.phase,
            box_offset_m=list(self.box_offset),
            table_contacts=[dict(robot_link=link, collider=shape, first_tick=tick)
                            for (link, shape), tick in self.table_contacts.items()],
            **self.carton.telemetry(self.tick),
            **self.robot.telemetry(),
        )
