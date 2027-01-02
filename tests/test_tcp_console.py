"""SE(3) TCP planning and console state checks without Isaac Sim or ROS."""
from collections import deque
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from cap.robot.profiles import get_profile
from cap.tcp.motion import errors, pack, plan, solve, targets, tcp, unpack

ROOT = Path(__file__).resolve().parents[1]
PROFILE = get_profile('f1')
DEPLOY_CALIBRATION = ROOT/'f1_ros2_deploy/config/f1_link_bounds.json'
BUNDLED_CALIBRATION = ROOT/'cap/tcp/f1_wrist_camera.json'


def calibration(path):
    return json.loads(path.read_text(encoding='utf8'))['cameras']


CAMERAS = calibration(DEPLOY_CALIBRATION if DEPLOY_CALIBRATION.exists() else BUNDLED_CALIBRATION)
OPTICAL = {name[0]: np.asarray(CAMERAS[name]['link7_T_optical']) for name in ('left', 'right')}
FRAMES = {side: (matrix[:3, 3], R.from_matrix(matrix[:3, :3])) for side, matrix in OPTICAL.items()}
IDENTITY = [0, 0, 0, 1]


def matrix(pose):
    position, rotation = pose
    result = np.eye(4)
    result[:3, :3] = rotation.as_matrix()
    result[:3, 3] = position
    return result


class Robot:
    """Seven revolute joints per arm with full-rank spatial Jacobians near rest."""

    links = ['base_link', PROFILE.wrist_link_name('l'), PROFILE.wrist_link_name('r')]
    wrist = {'l': 1, 'r': 2}
    arm = {'l': np.arange(7), 'r': np.arange(7, 14)}
    arm_indices = np.arange(14)
    grip = {'l': 14, 'r': 15}
    names = [f'joint_{i}' for i in range(16)] + [f'body_joint_{i}' for i in range(1, 6)]
    limits = np.tile([-2., 2.], (21, 1))
    tips = PROFILE.wrist_to_tip_m

    def __init__(self):
        self.transforms = np.array([
            pack((np.array([.19, -.56, .24]), R.from_euler('xyz', [21, 12, -29], degrees=True))),
            pack((np.array([.57, .35, 1.04]), R.from_euler('xyz', [13, 24, 41], degrees=True))),
            pack((np.array([.54, -.38, 1.02]), R.from_euler('xyz', [-16, 12, -31], degrees=True))),
        ])
        self.q = np.zeros(len(self.names))
        self.target = self.q[None, :].copy()

    def joint_positions(self):
        return self.q.copy()

    def _state_at(self, side, q, ref, links):
        wrist = self.wrist[side]
        origin, basis = unpack(links[wrist])
        rest_axes = basis.apply(np.eye(3)[[0, 1, 2, 0, 1, 2, 0]])
        rest_pivots = origin + basis.apply(.3 * np.vstack((np.zeros((3, 3)), np.eye(3)[[1, 2, 0, 2]])))
        axes, pivots = [], []
        shift, rotation = np.zeros(3), R.identity()
        for axis, pivot, angle in zip(rest_axes, rest_pivots, q[self.arm[side]] - ref[self.arm[side]]):
            axes.append(rotation.apply(axis))
            pivots.append(rotation.apply(pivot) + shift)
            turn = R.from_rotvec(axis * angle)
            shift = shift + rotation.apply(pivot - turn.apply(pivot))
            rotation = rotation * turn
        return {wrist: rotation.apply(origin) + shift}, {wrist: rotation * basis}, axes, pivots, None, None

    def _planned_boxes(self, side, q, ref, links):
        points, rots, *_ = self._state_at(side, q, ref, links)
        wrist = self.wrist[side]
        return {wrist: (points[wrist], rots[wrist].as_matrix(), np.full(3, .03))}

    def optical_pose(self, side, q):
        points, rots, *_ = self._state_at(side, q, self.q, self.transforms)
        wrist = self.wrist[side]
        return unpack_matrix(matrix((points[wrist], rots[wrist])) @ OPTICAL[side])


def unpack_matrix(transform):
    return transform[:3, 3], R.from_matrix(transform[:3, :3])


@pytest.mark.parametrize('side', 'lr')
def test_tcp_and_targets_use_optical_frame(side):
    robot = Robot()
    wrist_tf = robot.transforms[robot.wrist[side]]
    start = {side: tcp(wrist_tf, FRAMES[side])}
    base = unpack(robot.transforms[0])
    world = matrix(unpack(wrist_tf)) @ OPTICAL[side]
    in_base = np.linalg.inv(matrix(base)) @ world
    np.testing.assert_allclose(matrix(start[side]), world, atol=1e-12)
    plain_offset = OPTICAL[side][:3, 3]
    expected_legacy = world.copy()
    expected_legacy[:3, :3] = matrix(unpack(wrist_tf))[:3, :3]
    np.testing.assert_allclose(matrix(tcp(wrist_tf, plain_offset)), expected_legacy, atol=1e-12)

    command = dict(arm=side, frame='tool', relative=True, part='all', poses={side: [0, 0, .014, *IDENTITY]})
    moved = targets(command, start, base)[side]
    np.testing.assert_allclose(moved[0] - world[:3, 3], .014 * world[:3, 2], atol=1e-12)
    np.testing.assert_allclose(errors(moved, start[side]), [14, 0], atol=1e-12)
    for frame, transform in [('world', world), ('base', in_base)]:
        command.update(frame=frame, relative=False, poses={side: pack(unpack_matrix(transform))})
        restored = targets(command, start, base)[side]
        np.testing.assert_allclose(matrix(restored), world, atol=1e-12)
        np.testing.assert_allclose(np.linalg.inv(matrix(base)) @ matrix(restored), in_base, atol=1e-12)


@pytest.mark.parametrize('side', 'lr')
def test_solve_converges_to_full_optical_pose(side):
    robot = Robot()
    known_q = robot.q.copy()
    known_q[robot.arm[side]] = [.016, -.023, .054, .019, -.032, .031, .004]
    goal = robot.optical_pose(side, known_q)
    q = robot.q.copy()
    solve(robot, side, goal, q, robot.q, robot.transforms, FRAMES[side], 0)
    mm, deg = errors(robot.optical_pose(side, q), goal)
    assert mm < .1 and deg < .05, (mm, deg)


@pytest.mark.parametrize('motion', ['MoveL', 'MoveJ'])
def test_plan_both_camera_frames(motion):
    robot = Robot()
    delta = pack((np.array([0, 0, .021]), R.from_euler('xyz', [2, 1, -3], degrees=True)))
    command = dict(arm='pair', frame='tool', relative=True, part='all', motion=motion, poses=dict(l=delta, r=delta))
    qs, goals, paths, clearance, _ = plan(robot, robot.transforms, robot.q, FRAMES, command, [], lambda: False)
    assert clearance > .002
    for side in 'lr':
        start = robot.optical_pose(side, robot.q)
        np.testing.assert_allclose(matrix(goals[side]), matrix(start) @ matrix(unpack(delta)), atol=1e-12)
        achieved = robot.optical_pose(side, qs[-1])
        mm, deg = errors(achieved, goals[side])
        assert mm < .1 and deg < .05, (mm, deg)
        np.testing.assert_allclose(paths[side][0], start[0], atol=1e-12)
        if motion == 'MoveL':
            fractions = np.linspace(0, 1, len(paths[side]))[:, None]
            np.testing.assert_allclose(paths[side], start[0] + fractions * (goals[side][0] - start[0]), atol=1e-12)
        else:
            np.testing.assert_allclose(paths[side][-1], achieved[0], atol=1e-12)


@pytest.fixture
def console_module(monkeypatch):
    """Replace Kit runtime and recording only. Use actual USD when available."""
    modules = {
        'cap.environment.runtime': {'DT': 1/120, 'Workcell': object},
        'cap.tcp.display': {'Display': object},
        'cap.tcp.teach': {'Teach': object},
    }
    if importlib.util.find_spec('pxr') is None:
        modules['pxr'] = dict(Usd=None, UsdGeom=None, UsdPhysics=None, Gf=None)
    for name, attrs in modules.items():
        stub = ModuleType(name)
        vars(stub).update(attrs)
        monkeypatch.setitem(sys.modules, name, stub)
    spec = importlib.util.spec_from_file_location('cap.tcp._test_server', ROOT/'cap/tcp/server.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def console(console_module):
    robot = Robot()
    robot.robot = SimpleNamespace(get_link_transforms=lambda: robot.transforms[None, :])
    instance = console_module.Console.__new__(console_module.Console)
    instance.robot = robot
    instance.hub = SimpleNamespace(estop=False, frames={}, images={}, mesh=b'')
    instance.env = SimpleNamespace(profile=PROFILE, tick=12, recent_carton_body_contacts=dict)
    instance.teach = SimpleNamespace(recording=False, points=[], samples=[])
    instance.display = SimpleNamespace(mark=lambda *_: None, close=lambda: None)
    instance.body = list(range(16, 21))
    instance.scene, instance.physics = 'f5', 'fixed'
    instance.serial, instance.fault, instance.activity = 0, False, None
    instance.status, instance.playback = '就绪', deque()
    instance.camera_frames = FRAMES
    instance.selected, instance.custom_offset = 'policy', None
    instance.frames = instance.tcp_frames('policy')
    instance.mark({}, {}, None)
    return instance


CUSTOM = [.042, -.013, .015]


@pytest.mark.parametrize('selected', ['camera', 'policy', 'link7', 'flange', 'contact', 'custom'])
def test_command_and_state(console, selected):
    command = dict(op='tcp', key=selected)
    if selected == 'custom':
        command['offset'] = CUSTOM
    console.command(command)
    state = console.state()
    assert state['tcp'] == selected
    assert state['tcp_convention'] == ('optical_z_forward_x_right_y_down' if selected == 'camera' else 'link7_aligned')
    for side in 'lr':
        tip = PROFILE.wrist_to_tip_m[side]
        offset, rot = {
            'camera': FRAMES[side],
            'policy': (tip, R.identity()),
            'link7': ([0, 0, 0], R.identity()),
            'flange': ([0, 0, .1105], R.identity()),
            'contact': (PROFILE.wrist_to_contact_m[side], R.identity()),
            'custom': ([CUSTOM[0], CUSTOM[1] if side == 'l' else -CUSTOM[1], CUSTOM[2]], R.identity()),
        }[selected]
        np.testing.assert_allclose(state['offsets'][side], offset)
        np.testing.assert_allclose(state['tcp_rotations'][side], rot.as_quat())
        wrist = unpack(console.robot.transforms[console.robot.wrist[side]])
        np.testing.assert_allclose(matrix(unpack(state['tips'][side])), matrix(wrist) @ matrix((offset, rot)), atol=1e-12)


@pytest.mark.parametrize('command', [
    {'key': 'unknown'}, {'key': 'custom'}, {'key': 'custom', 'offset': [1, 2]},
    {'key': 'custom', 'offset': [0, float('nan'), 0]}, {'key': 'custom', 'offset': [1, 0, .1]},
])
def test_invalid_tcp_command_keeps_selected_frame(console, command):
    console.command({'op': 'tcp', 'key': 'camera'})
    with pytest.raises(ValueError):
        console.command(dict(op='tcp', **command))
    assert console.state()['tcp'] == 'camera'
    assert console.frames is FRAMES


def test_deploy_fallback_calibration_matches_source():
    if not DEPLOY_CALIBRATION.exists():
        pytest.skip('F1 ROS deployment calibration is not installed')
    bundled = calibration(BUNDLED_CALIBRATION)
    for side in ('left', 'right'):
        for key in ('local', 'link7_T_optical'):
            np.testing.assert_array_equal(bundled[side][key], CAMERAS[side][key])


@pytest.fixture
def stage(console_module):
    if console_module.Usd is None:
        pytest.skip('OpenUSD is required for the live stage test')
    return console_module.Usd.Stage.Open(str(PROFILE.stage_path))


def test_live_usd_camera_basis_and_mount_fallback(console_module, stage):
    usd_geom = console_module.UsdGeom
    stage.SetEditTarget(stage.GetSessionLayer())
    initial = console_module.wrist_camera_frames(stage, PROFILE)
    body_path = PROFILE.robot_root + '/Bodies/'
    for name in ('left', 'right'):
        side = name[0]
        camera = stage.GetPrimAtPath(PROFILE.camera_specs[name][0])
        wrist = stage.GetPrimAtPath(body_path + PROFILE.wrist_link_name(side))
        mount = camera.GetParent()
        cache = usd_geom.XformCache()
        wrist_inverse = cache.GetLocalToWorldTransform(wrist).GetInverse()
        usd_pose = np.asarray(cache.GetLocalToWorldTransform(camera) * wrist_inverse).T
        expected = usd_pose @ np.diag([1, -1, -1, 1])
        np.testing.assert_allclose(matrix(initial[side]), expected, atol=1e-12)
        np.testing.assert_allclose(expected, OPTICAL[side], rtol=0, atol=1e-7)
        local = np.asarray(usd_geom.Camera(camera).GetLocalTransformation()).T
        np.testing.assert_allclose(local, CAMERAS[name]['local'], rtol=0, atol=1e-7)

        camera.SetActive(False)
        usd_geom.Xformable(mount).AddRotateZOp(opSuffix='test').Set(11.)
        mount_pose = np.asarray(usd_geom.XformCache().GetLocalToWorldTransform(mount) * wrist_inverse).T
        fallback = console_module.wrist_camera_frames(stage, PROFILE)
        expected = mount_pose @ np.asarray(CAMERAS[name]['local']) @ np.diag([1, -1, -1, 1])
        np.testing.assert_allclose(matrix(fallback[side]), expected, atol=1e-12)
        mount.SetActive(False)
        fallback = console_module.wrist_camera_frames(stage, PROFILE)
        np.testing.assert_allclose(matrix(fallback[side]), OPTICAL[side], atol=1e-12)


@pytest.mark.parametrize('selected', ['camera', 'custom'])
def test_reload_refreshes_stage_frames_and_preserves_selection(console, console_module, stage, monkeypatch, selected):
    robot = console.robot
    robot.robot.get_dof_stiffnesses = robot.robot.get_dof_dampings = lambda: np.zeros((1, len(robot.names)))
    robot.robot.set_dof_stiffnesses = robot.robot.set_dof_dampings = lambda *_: None
    box = SimpleNamespace(get_dof_positions=lambda: np.zeros((1, 4)), get_root_transforms=lambda: np.zeros((1, 7)))
    console.env.profile = PROFILE
    console.env.robot = robot
    console.env.carton = SimpleNamespace(box=box)
    console.env.ctx = SimpleNamespace(get_stage=lambda: stage)
    console.env.reset = lambda **kwargs: None
    console.args = SimpleNamespace(gui=False, camera_hz=0)
    monkeypatch.setattr(console_module, 'Display', lambda *_: console.display)
    console.command(dict(op='tcp', key=selected, offset=CUSTOM))

    stage.SetEditTarget(stage.GetSessionLayer())
    camera = stage.GetPrimAtPath(PROFILE.camera_specs['left'][0])
    console_module.UsdGeom.Xformable(camera).AddRotateZOp(opSuffix='test').Set(13.)
    expected = console_module.wrist_camera_frames(stage, PROFILE)
    console.load('f4', 'fixed')

    assert console.selected == selected
    np.testing.assert_allclose(matrix(console.camera_frames['l']), matrix(expected['l']), atol=1e-12)
    if selected == 'camera':
        assert console.frames is console.camera_frames
    else:
        np.testing.assert_allclose(console.state()['offsets']['l'], CUSTOM)
