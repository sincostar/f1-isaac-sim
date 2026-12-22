"""Run from the workspace root using the Isaac Sim Python launcher."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cap.robot.flap_vision import CATALOG, FLAPS, TABLE_Z, VisualCarton, localize_se2

CASES = (("f4_rebound", CATALOG[1], .364), ("f2s_rebound", CATALOG[2], .143))


def test_geometry():
    from cap.robot.clearance import flap_panel_box
    from cap.robot.flap_vision import estimate_angle
    from cap.robot.policy_f1_free import CartonFrame

    rng = np.random.default_rng(72)
    origin = np.array([.68, .24, 0.])
    for name, model, _ in CASES:
        length, width, height, outer_depth, _ = model
        rim = TABLE_Z + height
        x, y = np.meshgrid(np.linspace(-length/2, length/2, 130),
                           np.linspace(-width/2, width/2, 110))
        z = rim + .0135 + .17*(width/2 + .0018 - abs(y))
        lid = np.stack((x, y, z), -1).reshape(-1, 3)

        def wall(axis, span, count=900):
            points = rng.uniform(-span/2, span/2, (count, 3))
            points[:, axis] = -width/2 if axis == 1 else length/2
            points[:, 2] = rng.uniform(TABLE_Z+.026, rim-.032, count)
            return points

        front, right = wall(1, .8*length), wall(0, .80*width)
        initial = {"head": np.vstack((front, right, lid)) + origin}
        # Compact walls can be occluded to a span below 65 mm on both axes.
        visible = .067 if width == .2 else .11
        short_front, short_right = wall(1, visible), wall(0, visible)
        views = {}
        worst = np.zeros(2)
        for dx in (-.04, 0., .04):
            for dy in (-.04, 0., .04):
                for heading in (-12., -5., 0., 5., 12.):
                    rotation = Rotation.from_euler("z", heading, degrees=True)
                    center = origin + [dx, dy, 0.]

                    def world(points):
                        return rotation.apply(points) + center

                    selected, xy, yaw = localize_se2(world(initial["head"] - origin))
                    assert selected == model
                    assert np.linalg.norm(xy - center[:2]) < .0015, (name, xy, center)
                    assert abs(np.degrees(yaw) - heading) < .6
                    visual = VisualCarton(lambda: views, True, initial=initial)
                    noise = rng.normal(0., .0005, short_front.shape)
                    clutter = rng.uniform([-.24, -.19, TABLE_Z+.026],
                                          [.24, .19, rim-.032], (220, 3))
                    views["head"] = world(np.vstack((short_front + noise, lid + [0., -.1, .05], clutter)))
                    views["right"] = world(short_right - noise)
                    result = visual.refresh_pose()
                    assert result["updated"], (name, result)
                    errors = [1000*np.linalg.norm(np.asarray(visual.center)-center[:2]),
                              abs(result["yaw_deg"]-heading)]
                    worst = np.maximum(worst, errors)
                    assert errors[0] < 1.5 and errors[1] < .6, (name, errors)
                    del views["right"]
                    views["head"] = world(short_front)
                    assert not visual.refresh_pose()["updated"]
                    np.testing.assert_array_equal(visual.center, result["center_xy_m"])

        # Both wrists can hide the perpendicular walls. The head-only
        # fallback needs the full visible silhouette and rejects a truncated
        # wall even if a few isolated returns extend its apparent span.
        front_full = wall(1, length, 2400)
        eye = {"head": center + rotation.apply([0., -.45, 1.25])}
        visual = VisualCarton(lambda: views, True, initial=initial, camera_origins=eye)
        views["head"] = world(front_full)
        result = visual.refresh_pose()
        assert result["updated"], (name, result)
        assert np.linalg.norm(np.asarray(visual.center) - center[:2]) < .0015
        assert abs(result["yaw_deg"] - heading) < .6
        incomplete = front_full[abs(front_full[:, 0]) < .30*length]
        ends = np.array([[-length/2, -width/2, TABLE_Z+.06],
                         [length/2, -width/2, TABLE_Z+.06]])
        views["head"] = world(np.vstack((incomplete, ends)))
        assert not visual.refresh_pose()["updated"]

        # When the two outer flaps obscure the low walls, the head camera
        # can recover both hinge lines and the full width of one leaf.
        along, radial = np.meshgrid(np.linspace(-length/2, length/2, 125),
                                    np.linspace(.02, outer_depth, 60))
        angle = np.deg2rad(30.)
        open_lid = [
            np.stack((along, sign*(width/2+.0018+radial*np.cos(angle)),
                      rim+.0075+radial*np.sin(angle)), -1).reshape(-1, 3)
            for sign in (-1, 1)
        ]
        views["head"] = world(np.vstack(open_lid))
        result = visual.refresh_pose()
        assert result["updated"], (name, result)
        assert np.linalg.norm(np.asarray(visual.center)-center[:2]) < .0015
        assert abs(result["yaw_deg"]-heading) < .6
        views["head"] = world(open_lid[0])
        assert not visual.refresh_pose()["updated"]
        # A partial front wall confirms the location of a complete
        # opened lid while both side walls are occluded.
        views["head"] = world(np.vstack((open_lid[0], short_front)))
        result = visual.refresh_pose()
        assert result["pose_source"] == "front_flap", result
        assert np.linalg.norm(np.asarray(visual.center)-center[:2]) < .0015
        views["head"] = world(np.vstack((open_lid[0], short_front+[0., .012, 0.])))
        assert not visual.refresh_pose()["updated"]

        frame = CartonFrame(visual)
        for i, flap in enumerate(FLAPS):
            half, depth = visual.panel_dimensions(flap)
            inward, tangent = visual.panel_axes(flap)
            hinge = visual.hinge_position(flap)
            local_hinge = frame.hinge_position(flap)
            np.testing.assert_allclose(hinge, frame.origin + frame.rotation.apply(local_hinge))
            for angle in (63., (24., 65.), None):
                axis = "y" if i < 2 else "x"
                sign = (-1)**i
                c, b, e = flap_panel_box(local_hinge, angle, sign, axis, half, depth)
                wc, wb, we = flap_panel_box(hinge, angle, sign, axis, half, depth, yaw=visual.yaw)
                np.testing.assert_allclose(wc, frame.origin + frame.rotation.apply(c))
                np.testing.assert_allclose(wb, frame.rotation.as_matrix() @ b)
                np.testing.assert_allclose(we, e)
            along, rad = np.meshgrid(np.linspace(-.035, .035, 50), np.linspace(.045, .9*depth, 50))
            rad, along = rad.ravel()[:, None], along.ravel()[:, None]
            a = np.deg2rad(63.)
            points = hinge + along*tangent + rad*(np.cos(a)*inward + [0., 0., np.sin(a)])
            assert abs(estimate_angle({"head": points}, hinge, flap, half, depth, visual.yaw) - 63.) < .1
        print(name, "45 SE(2) fits and rotated geometry passed. Worst mm/deg", worst, flush=True)


def test_physics():
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "sync_loads": False})
    import carb
    import omni.physx
    from pxr import PhysicsSchemaTools, PhysxSchema, Sdf, UsdPhysics, UsdShade
    from cap.environment.cameras import CameraRecorder
    from cap.environment.runtime import DT, Workcell
    from cap.robot.profiles import get_profile

    env = Workcell(app, lambda _: None, 85., get_profile("f1"))
    exit_code = 1
    try:
        for carton, model, mass in CASES:
            frictions = (.35, .50, .65) if carton == "f2s_rebound" else (.25, .35, .50)
            for friction in frictions:
                env.reset(carton, carton_physics="free", table_friction=friction, box_yaw_deg=5.)
                stage = env.ctx.get_stage()
                view = env.carton.box
                start = env.carton.motion
                np.testing.assert_allclose(start["box_center_xy_m"], [.68, .24], atol=.0001)
                assert abs(start["box_world_yaw_deg"] - 5.) < .01
                assert abs(view.get_root_transforms()[0, 2] - TABLE_Z) < .0005
                assert abs(view.get_masses().sum() - mass) < .001
                assert not stage.GetCompositionErrors()
                assert not stage.GetPrimAtPath(env.profile.box_path + "/CartonAnchor").IsActive()
                table = stage.GetPrimAtPath(env.profile.workcell_root + "/Workcell/Worktable/TableTop")
                material, _ = UsdShade.MaterialBindingAPI(table).ComputeBoundMaterial("physics")
                props = UsdPhysics.MaterialAPI(material.GetPrim())
                np.testing.assert_allclose([props.GetStaticFrictionAttr().Get(),
                                            props.GetDynamicFrictionAttr().Get(),
                                            props.GetRestitutionAttr().Get()],
                                           [friction, .85*friction, 0.])
                assert PhysxSchema.PhysxMaterialAPI(material.GetPrim()).GetFrictionCombineModeAttr().Get() == "min"

                def slide():
                    # A velocity jump applies a lateral impulse of mass times delta-v.
                    view.set_root_velocities(np.array([[.4, 0., 0., 0., 0., 0.]], np.float32),
                                             np.array([0], np.int32))
                    env.step(6)
                    mu_eff = (.4-float(view.get_root_velocities()[0, 0]))/(6*DT*9.81)
                    env.step(40)
                    drift = env.carton.motion["box_xy_drift_mm"]
                    if friction == .65:
                        # The table has separate static and dynamic coefficients.
                        # Check the transient slide against that bracket.
                        assert .85*friction < mu_eff <= friction+.015, (carton, friction, mu_eff)
                    else:
                        assert abs(mu_eff-friction) < .035, (carton, friction, mu_eff)
                    assert drift > 10., (carton, friction, drift)
                    assert abs(view.get_root_velocities()[0, 0]) < .01
                    return mu_eff

                if carton == "f2s_rebound" and friction == .35:
                    with TemporaryDirectory() as folder:
                        camera = CameraRecorder(stage, Path(folder), 1, profile=env.profile, perception="seg")
                        try:
                            def clouds():
                                return camera.mounted_clouds(app, env.physx, env.robot)

                            initial = clouds()
                            visual = VisualCarton(clouds, True, initial=initial,
                                                  table_z=camera.estimated_table_z_m,
                                                  camera_origins=camera.camera_origins)
                            assert visual.dimensions == model[:3]
                            assert camera.segmenter.detail is not None
                            mu_eff = slide()
                            assert env.carton.motion["box_xy_drift_mm"] > 20.
                            result = visual.refresh_pose()
                            truth = env.carton.motion
                            mm = 1000*np.linalg.norm(np.array(visual.center)-truth["box_center_xy_m"])
                            deg = abs(result["yaw_deg"]-truth["box_world_yaw_deg"])
                            assert result["updated"] and mm <= 3. and deg <= 1.5, (result, mm, deg)
                            print("F2S detail crop after live slide", truth["box_xy_drift_mm"],
                                  "mm. RGB-D error in mm/deg", mm, deg, flush=True)
                        finally:
                            camera.close(app)
                else:
                    mu_eff = slide()

                settled = env.carton.motion
                x, y = settled["box_center_xy_m"]
                path = Sdf.Path(env.profile.box_path + "/CartonBody")
                omni.physx.get_physx_simulation_interface().apply_force_at_pos(
                    env.ctx.get_stage_id(), PhysicsSchemaTools.sdfPathToInt(path),
                    carb.Float3(.33*mass, 0., 0.), carb.Float3(x, y-.45*model[1], TABLE_Z+.55*model[2]),
                    "Impulse",
                )
                env.step(120)
                rotated = env.carton.motion
                turn = rotated["box_yaw_deg"] - settled["box_yaw_deg"]
                assert abs(turn) > .5 and rotated["box_on_table_ok"], (carton, friction, turn, rotated)
                print(carton, "mu", friction, "mass", float(view.get_masses().sum()),
                      "z", start["initial_root_pose"][2], "mu_eff", mu_eff,
                      "slide_mm", settled["box_xy_drift_mm"], "turn_deg", turn, flush=True)
        exit_code = 0
    except Exception:
        # Kit can exit the process during app.close(). Preserve the failure.
        traceback.print_exc()
        raise
    finally:
        env.close()
        app.close(exit_code=exit_code)


if __name__ == "__main__":
    test_geometry()
    test_physics()
