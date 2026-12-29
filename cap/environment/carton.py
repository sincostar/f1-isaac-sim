"""Simulated hinged carton and contact-based opening feedback."""
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from ..robot.clearance import world_boxes

from asset.carton_rebound.hinges import CartonHinges
from .feedback import FLAPS
from .scene import carton_dimensions, carton_uses_rebound, footprint_center, tabletop_bounds
from scipy.spatial.transform import Rotation
from ..robot.profiles import get_profile


class IsaacCarton:
    def __init__(self, stage, view, variant, seed, threshold, profile=None, *, custom_carton=None):
        self.profile = profile or get_profile("g2")
        box_path = self.profile.box_path
        self.threshold = threshold
        self.box = view.create_articulation_view(box_path + "/CartonBody")
        if self.box.count != 1:
            raise RuntimeError("Carton articulation missing")
        box = stage.GetPrimAtPath(box_path)
        self.rebound = carton_uses_rebound(box, variant, custom_carton)
        self.hinges_model = (
            CartonHinges(box, self.box, seed) if self.rebound else None
        )
        self.center_local = np.array(footprint_center(box, body_frame=True))
        tabletop = tabletop_bounds(stage, self.profile)
        self.table_z = float(tabletop.GetMax()[2])
        # Preserve the center-to-edge margins used by the legacy worktable.
        xy_margin = np.array([.10, .05])
        self.table_xy_min = np.asarray(tabletop.GetMin())[:2] + xy_margin
        self.table_xy_max = np.asarray(tabletop.GetMax())[:2] - xy_margin
        self.dimensions = carton_dimensions(box) if custom_carton is not None else None
        self.initial_root_pose = None
        self.max_drift = self.max_yaw = self.max_tilt = 0.
        self.on_table = True
        self.motion = {}
        self.last_touch = {}
        self.invalid = set()
        self.bad_contacts = {}
        self.peaks = dict.fromkeys(FLAPS, 0.0)
        self.qualified = {}
        self.streak = dict.fromkeys(FLAPS, 0)
        self.last_links = {}
        self.flap_idx = [
            list(self.box.shared_metatype.dof_names).index(n) for n in FLAPS
        ]
        cache = UsdGeom.XformCache()
        self.panel_bounds = {}
        self.panel_names = {}
        link_names = list(self.box.shared_metatype.link_names)
        for name in FLAPS:
            index = link_names.index(name)
            prim = stage.GetPrimAtPath(box_path + "/" + name)
            body_from_world = cache.GetLocalToWorldTransform(prim).GetInverse()
            # ComputeUntransformedBound can reproject an already world-aligned
            # box. Transform the collider's vertices into the rigid-body frame.
            points = []
            for child in Usd.PrimRange(prim):
                if not child.IsA(UsdGeom.Mesh) or not child.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                body_from_mesh = cache.GetLocalToWorldTransform(child) * body_from_world
                points.extend(body_from_mesh.Transform(Gf.Vec3d(v))
                              for v in UsdGeom.Mesh(child).GetPointsAttr().Get())
            if not points:
                raise RuntimeError(f"Missing panel collision mesh for {name}")
            local = np.asarray(points)
            lower, upper = local.min(axis=0), local.max(axis=0)
            if not np.isfinite([lower, upper]).all() or np.any(upper <= lower):
                raise RuntimeError(f"Missing panel envelope for {name}")
            self.panel_bounds[index] = ((lower + upper) / 2, (upper - lower) / 2)
            self.panel_names[index] = name
        self.hinges = {}
        for n in FLAPS:
            joint = UsdPhysics.RevoluteJoint.Get(stage, box_path + "/Hinges/" + n)
            parent = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
            w = cache.GetLocalToWorldTransform(parent)
            self.hinges[n] = np.array(
                w.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
            )


    def panel_envelopes(self):
        return {self.panel_names[index]: box for index, box in
                world_boxes(self.box.get_link_transforms()[0], self.panel_bounds).items()}

    def hinge_position(self, flap):
        return self.hinges[flap].copy()

    def is_qualified(self, flap):
        return flap in self.qualified

    def is_holding(self, flap):
        return self.rebound and self.hinges_model.modes.get(flap) == "hold"

    def before_step(self):
        if self.hinges_model is not None:
            self.hinges_model.step()

    def contact(self, name, link, tick):
        if name not in FLAPS:
            return
        if self.profile.is_valid_flap_contact_link(link):
            self.last_touch[name] = tick
            self.last_links[name] = link
        else:
            self.invalid.add(name)
            self.bad_contacts[name] = (link, tick)

    def angles(self):
        return np.rad2deg(self.box.get_dof_positions()[0, self.flap_idx])

    def measure_motion(self, tick):
        root = self.box.get_root_transforms()[0].astype(float)
        basis = Rotation.from_quat(root[3:]).as_matrix()
        center = root[:3] + basis @ self.center_local
        yaw = np.arctan2(basis[1, 0], basis[0, 0])
        tilt = float(np.degrees(np.arccos(np.clip(basis[2, 2], -1, 1))))
        if tick == 90:
            self.initial_root_pose = root.tolist()
            self.start_xy, self.start_yaw = center[:2], yaw
        if self.initial_root_pose is None:
            return
        drift = float(1000 * np.linalg.norm(center[:2] - self.start_xy))
        turn = float((np.degrees(yaw - self.start_yaw) + 180) % 360 - 180)
        self.max_drift = max(self.max_drift, drift)
        self.max_yaw = max(self.max_yaw, abs(turn))
        self.max_tilt = max(self.max_tilt, tilt)
        self.on_table = bool(self.on_table and self.max_tilt < 10 and abs(center[2] - self.table_z) < .015
                             and np.all(center[:2] >= self.table_xy_min)
                             and np.all(center[:2] <= self.table_xy_max))
        self.motion = dict(initial_root_pose=self.initial_root_pose, box_center_xy_m=center[:2].tolist(),
                           box_world_yaw_deg=float(np.degrees(yaw)), box_xy_drift_mm=drift,
                           box_yaw_deg=turn, box_tilt_deg=tilt, max_box_xy_drift_mm=self.max_drift,
                           max_box_yaw_deg=self.max_yaw, max_box_tilt_deg=self.max_tilt,
                           final_box_xy_drift_mm=drift, final_box_yaw_deg=turn, box_on_table_ok=self.on_table)

    def after_step(self, tick):
        self.measure_motion(tick)
        angles = self.angles()
        if not np.isfinite(angles).all():
            raise RuntimeError("Non-finite carton state")
        for n, a in zip(FLAPS, angles):
            self.peaks[n] = max(self.peaks[n], float(a))
            touched = tick - self.last_touch.get(n, -10000) <= 12
            good = a >= self.threshold and touched and n not in self.invalid
            self.streak[n] = self.streak[n] + 1 if good else 0
            if self.streak[n] >= 6 and n not in self.qualified:
                self.qualified[n] = {
                    "tick": tick,
                    "degrees": round(float(a), 1),
                    "finger": self.last_links[n],
                }

    def telemetry(self, tick):
        return dict(
            **self.motion,
            rebound=self.hinges_model.modes.copy() if self.hinges_model else {},
            angles={name: round(float(a), 1) for name, a in zip(FLAPS, self.angles())},
            peaks={k: round(v, 1) for k, v in self.peaks.items()},
            qualified=self.qualified.copy(),
            invalid=sorted(self.invalid),
            bad_contacts=self.bad_contacts.copy(),
            contacts={
                n: k
                for n, k in self.last_links.items()
                if tick - self.last_touch[n] <= 12
            },
        )
