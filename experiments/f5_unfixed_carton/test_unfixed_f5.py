"""Run with the Isaac Sim python.bat from the workspace root."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def test_geometry():
    from cap.robot.flap_vision import VisualCarton, FLAPS, estimate_angle, localize_se2
    from cap.robot.clearance import flap_panel_box
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(72)
    x, y = np.meshgrid(np.linspace(-0.20, 0.20, 130), np.linspace(-0.15, 0.15, 110))
    z = 1.0355 + 0.17 * (0.1518 - abs(y))
    closed = np.stack((x, y, z), -1).reshape(-1, 3)
    origin = np.array([0.68, 0.24, 0.0])
    n = 900
    front = np.column_stack((rng.uniform(-0.13, 0.17, n), np.full(n, -0.15), rng.uniform(0.75, 0.99, n)))
    side = np.column_stack((np.full(n, 0.20), rng.uniform(-0.11, 0.11, n), rng.uniform(0.75, 0.99, n)))
    walls = np.vstack((front, side))
    initial = {"head": np.vstack((walls, closed)) + origin}
    current = {}
    worst = np.zeros(2)
    for dx in (-0.04, 0.0, 0.04):
        for dy in (-0.04, 0.0, 0.04):
            for angle in (-12.0, -5.0, 0.0, 5.0, 12.0):
                r = Rotation.from_euler("z", angle, degrees=True)
                center = origin + [dx, dy, 0.0]
                _, xy, yaw = localize_se2(r.apply(initial["head"] - origin) + center)
                assert np.linalg.norm(xy - center[:2]) < 0.0015 and abs(np.rad2deg(yaw) - angle) < 0.6, (
                    xy,
                    center,
                    yaw,
                    angle,
                )
                visual = VisualCarton(lambda: current, True, initial=initial)
                # Raised flaps, stray points below the rim and a missing side.
                opened = closed + [0.0, -0.20, 0.06]
                clutter = rng.uniform([-0.3, -0.25, 0.78], [0.3, 0.25, 0.99], (220, 3))
                noisy = walls + rng.normal(0.0, 0.00065, walls.shape)
                current["head"] = r.apply(np.vstack((noisy[:n], opened, clutter))) + center
                current["right"] = r.apply(noisy[n:]) + center
                result = visual.refresh_pose()
                assert result["updated"], result
                errors = [
                    1000 * np.linalg.norm(np.array(visual.center) - center[:2]),
                    abs(result["yaw_deg"] - angle),
                ]
                worst = np.maximum(worst, errors)
                assert errors[0] < 1.5 and errors[1] < 0.6, errors
                current.clear()
                current["head"] = front + origin
                assert not visual.refresh_pose()["updated"] and visual.center == result["center_xy_m"]
    # Large discontinuities are not plausible between successive captures.
    for rot_deg, dx in ((0.0, 0.18), (29.0, 0.0)):
        visual = VisualCarton(lambda: current, True, initial=initial)
        previous = np.array(visual.center)
        current["head"] = (
            Rotation.from_euler("z", rot_deg, degrees=True).apply(walls) + origin + [dx, 0.0, 0.0]
        )
        assert not visual.refresh_pose()["updated"]
        np.testing.assert_array_equal(visual.center, previous)
    visual.consistency["right"] = dict(flagged=True)
    current["head"], current["right"] = front + origin, side + origin
    assert not visual.refresh_pose()["updated"]
    for i, leaf in enumerate(FLAPS):
        yaw = 0.24
        r = Rotation.from_euler("z", yaw)
        axis = "y" if i < 2 else "x"
        sign = (-1) ** i
        hinge = np.array([0.46, 0.21, 1.022])
        for angle in (50.0, (24.0, 65.0), None):
            c, b, e = flap_panel_box(hinge, angle, sign, axis)
            c1, b1, e1 = flap_panel_box(r.apply(hinge), angle, sign, axis, yaw=yaw)
            np.testing.assert_allclose(c1, r.apply(c))
            np.testing.assert_allclose(b1, r.as_matrix() @ b)
            np.testing.assert_allclose(e1, e)
        along, rad = np.meshgrid(np.linspace(-0.038, 0.038, 50), np.linspace(0.055, 0.14, 60))
        radial = sign * rad * np.cos(np.deg2rad(63))
        coords = (along, radial) if i < 2 else (radial, along)
        cloud = r.apply(np.stack((*coords, rad * np.sin(np.deg2rad(63))), -1).reshape(-1, 3)) + hinge
        assert abs(estimate_angle({"head": cloud}, hinge, leaf, yaw=yaw) - 63.0) < 0.1
        if i >= 2:
            # A centered tool can obscure the standard narrow voting strip.
            ends = cloud.copy()
            ends += r.apply([0.0, 0.088, 0.0])
            assert estimate_angle({"head": ends}, hinge, leaf, yaw=yaw) is None
            assert abs(estimate_angle({"head": ends}, hinge, leaf, yaw=yaw, wide_inner=True) - 63.0) < 0.1
    print("45 SE(2) fits, worst error in mm and deg", worst, "rotated geometry passed", flush=True)


def test_physics():
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "sync_loads": False})
    import carb
    import omni.physx
    from pxr import PhysicsSchemaTools, Sdf, UsdShade, UsdPhysics, PhysxSchema
    from cap.environment.runtime import Workcell, DT
    from cap.robot.profiles import get_profile

    env = Workcell(app, lambda _: None, 85.0, get_profile("f1"))
    try:
        for friction in (0.35, 0.25, 0.50):
            env.reset(carton_physics="free", table_friction=friction, box_yaw_deg=5)
            view = env.carton.box
            start = env.carton.motion
            np.testing.assert_allclose(start["box_center_xy_m"], [0.68, 0.24], atol=0.0001)
            assert abs(start["box_world_yaw_deg"] - 5) < 0.01
            assert abs(view.get_masses().sum() - 0.455) < 0.001
            stage = env.ctx.get_stage()
            assert not stage.GetCompositionErrors()
            assert not stage.GetPrimAtPath(env.profile.box_path + "/CartonAnchor").IsActive()
            table = stage.GetPrimAtPath(env.profile.workcell_root + "/Workcell/Worktable/TableTop")
            material, _ = UsdShade.MaterialBindingAPI(table).ComputeBoundMaterial("physics")
            props = UsdPhysics.MaterialAPI(material.GetPrim())
            np.testing.assert_allclose(
                [
                    props.GetStaticFrictionAttr().Get(),
                    props.GetDynamicFrictionAttr().Get(),
                    props.GetRestitutionAttr().Get(),
                ],
                [friction, 0.85 * friction, 0.0],
            )
            assert (
                PhysxSchema.PhysxMaterialAPI(material.GetPrim()).GetFrictionCombineModeAttr().Get()
                == "min"
            )
            assert abs(view.get_root_transforms()[0, 2] - 0.722) < 0.003
            rows = np.array([0], np.int32)
            view.set_root_velocities(np.array([[0.4, 0, 0, 0, 0, 0]], np.float32), rows)
            speeds = []
            for _ in range(28):
                env.step(1)
                speeds.append(float(view.get_root_velocities()[0, 0]))
            # A velocity jump is an instantaneous impulse of mass * delta-v.
            # Estimate mu from the first six sliding ticks before stiction.
            mu = (0.4 - speeds[5]) / (6 * DT * 9.81)
            slide = env.carton.motion
            assert abs(mu - friction) < 0.025, mu
            assert slide["box_xy_drift_mm"] > 10 and abs(speeds[-1]) < 0.01
            # Deliver an off-center physical impulse to the floating articulation.
            path = Sdf.Path(env.profile.box_path + "/CartonBody")
            x, y = slide["box_center_xy_m"]
            omni.physx.get_physx_simulation_interface().apply_force_at_pos(
                env.ctx.get_stage_id(),
                PhysicsSchemaTools.sdfPathToInt(path),
                carb.Float3(0.115, 0.0, 0.0),
                carb.Float3(x, y - 0.135, 0.845),
                "Impulse",
            )
            env.step(120)
            turn = env.carton.motion["box_yaw_deg"] - slide["box_yaw_deg"]
            assert abs(turn) > 1 and env.carton.motion["box_on_table_ok"]
            print(
                "PHYSICS",
                friction,
                "z",
                start["initial_root_pose"][2],
                "mu_eff",
                mu,
                "slide_mm",
                slide["box_xy_drift_mm"],
                "turn_deg",
                turn,
                flush=True,
            )
        env.reset(carton_physics="free", carton_mass_scale=1.5)
        assert abs(env.carton.box.get_masses()[0, 0] - 0.525) < 0.001
        env.reset(carton_physics="fixed", box_yaw_deg=5, box_offset=(0.025, -0.02, 0))
        np.testing.assert_allclose(env.carton.motion["box_center_xy_m"], [0.705, 0.22], atol=0.0005)
        assert abs(env.carton.motion["box_world_yaw_deg"] - 5) < 0.1
        print("Fixed center pivot passed", flush=True)
    finally:
        env.close()
        app.close()


if __name__ == "__main__":
    test_geometry()
    test_physics()
