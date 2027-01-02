"""Measured-frame planning. Lengths in metres, rotations in XYZW, joints in SI."""
import math
import numpy as np
from scipy.spatial.transform import Rotation as R

from cap.robot.clearance import TCP_CLEARANCE, arm_body_gaps, oriented_box_gaps


def vector(values, size):
    a = np.asarray(values, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError("坐标格式错误")
    return a


def unpack(values):
    a = vector(values, 7)
    return a[:3], R.from_quat(a[3:])


def pack(pose):
    p, r = pose
    return [*p.tolist(), *r.as_quat().tolist()]


def tcp_frame(spec):
    """Accept a link7-local translation or a (translation, Rotation) frame."""
    if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[1], R):
        offset, local_rot = spec
        return vector(offset, 3), local_rot
    return vector(spec, 3), R.identity()


def tcp(tf, frame):
    p, r = unpack(tf)
    offset, local_rot = tcp_frame(frame)
    return p + r.apply(offset), r * local_rot


def interpolate(a, b, t):
    p, r = a
    x, y = b
    return p + (x-p)*t, R.from_rotvec((y*r.inv()).as_rotvec()*t)*r


def follow(a, b, other, rigid):
    """Apply the leader's displacement, optionally rotating about the leader."""
    p, r = a
    x, y = b
    d = y*r.inv()
    v = other[0]-p
    return x + (d.apply(v) if rigid else v), d*other[1]


def errors(actual, goal):
    return [float(np.linalg.norm(actual[0]-goal[0])*1000),
            float(np.degrees((actual[1]*goal[1].inv()).magnitude()))]


def targets(cmd, start, base):
    mode = cmd['arm']
    sides = {'l':'l', 'r':'r', 'pair':'lr', 'sync':'l', 'rigid':'l'}[mode]
    result = {}
    for s in sides:
        x, y = unpack(cmd['poses'][s])
        p, r = start[s]
        origin, axes = {'world':(np.zeros(3), R.identity()), 'base':base, 'tool':start[s]}[cmd['frame']]
        if cmd['relative']:
            point, rot = p + axes.apply(x), axes*y*axes.inv()*r
        else:
            point, rot = origin + axes.apply(x), axes*y
        if cmd['part'] == 'position':
            rot = r
        elif cmd['part'] == 'rotation':
            point = p
        if np.linalg.norm(point-p) > 2:
            raise ValueError("目标超出机械臂工作范围")
        result[s] = point, rot
    if mode in ('sync','rigid'):
        result['r'] = follow(start['l'], result['l'], start['r'], mode=='rigid')
    return result


def solve(robot, side, goal, q, ref, links, offset, elbow):
    """Damped spatial Jacobian with a weak J3 null-space preference."""
    offset, local_rot = tcp_frame(offset)
    arm = robot.arm[side]
    lo, hi = robot.limits[arm].T
    for k in range(32):
        points, rots, axes, pivots, _, _ = robot._state_at(side, q, ref, links)
        wrist = robot.wrist[side]
        rot = rots[wrist]
        tcp_rot = rot * local_rot
        tip = points[wrist]+rot.apply(offset)
        dp = goal[0]-tip
        dr = (goal[1]*tcp_rot.inv()).as_rotvec()
        if np.linalg.norm(dp)<.000022 and np.linalg.norm(dr)<.00015 and (not elbow or k>=3):
            return
        jac = np.vstack((np.cross(axes, tip-np.asarray(pivots)).T, .25*np.asarray(axes).T))
        bias = np.zeros(7)
        if elbow:
            bias[2] = np.clip(np.radians(elbow)-q[arm[2]]+ref[arm[2]], -.02, .02) if k<3 else 0
        delta = bias+jac.T@np.linalg.solve(jac@jac.T+.000012*np.eye(6), np.r_[dp,.25*dr]-jac@bias)
        q[arm] = np.clip(q[arm]+np.clip(delta,-.10,.10), lo, hi)
    raise ValueError(f"{'左' if side=='l' else '右'}臂 IK 未收敛，请缩小位移或调整姿态")


def gap(a, b):
    first = tuple(np.asarray(col)[:,None] for col in zip(*a))
    second = tuple(np.asarray(col)[None,:] for col in zip(*b))
    return float(oriented_box_gaps(first,second).min())


def guard(robot, q, ref, links, obstacles, body=None):
    if not np.isfinite(q).all() or np.any(q < robot.limits[:,0]-.0001) or np.any(q > robot.limits[:,1]+.0001):
        raise ValueError('超出关节限位')
    if body is not None:
        links = body
    arms = [list(robot._planned_boxes(s,q,ref,links).values()) for s in 'lr']
    clearance = gap(*arms)
    if obstacles:
        clearance = min(clearance, gap(arms[0]+arms[1], obstacles))
    if hasattr(robot, 'body_boxes'):
        body_boxes = robot.body_boxes(links)
        for side in 'lr':
            names, boxes = robot.planned_arm_body_boxes(side, q, ref, links)
            gaps = arm_body_gaps(robot.profile, names, boxes, body_boxes, nearest=True)
            if gaps.size:
                i, j = np.unravel_index(gaps.argmin(), gaps.shape)
                distance = float(gaps[i, j])
                if distance < TCP_CLEARANCE:
                    raise ValueError(f'机械臂与躯干碰撞预检未通过：{names[i]} 与 {body_boxes[0][j]} '
                                     f'间距 {distance * 1000:.1f} mm，不足 2 mm')
                clearance = min(clearance, distance)
    if clearance < TCP_CLEARANCE:
        raise ValueError('碰撞预检未通过，双臂或环境包络间距不足 2 mm')
    return clearance


def plan(robot, links, ref, offsets, cmd, obstacles, cancelled):
    frames = {s:tcp_frame(offsets[s]) for s in 'lr'}
    start = {s:tcp(links[robot.wrist[s]], frames[s]) for s in 'lr'}
    goal = targets(cmd,start,unpack(links[robot.links.index('base_link')]))
    linear = cmd['motion']=='MoveL' or cmd['arm']=='rigid'
    elbow = float(cmd.get('elbow',0))
    if not abs(elbow)<=45:
        raise ValueError('肘部偏好超出范围')
    distance = max(max(mm/1000, deg/180) for mm,deg in (errors(start[s],g) for s,g in goal.items()))
    n = max(1,math.ceil(distance/.008)) if linear else 1
    qs, paths, minimum = [ref.copy()], {s:[start[s][0].tolist()] for s in goal}, 10.
    for i in range(1,n+1):
        if cancelled():
            raise ValueError("规划已取消")
        q = qs[-1].copy()
        step = {s:interpolate(start[s],g,i/n) for s,g in goal.items()}
        if cmd['arm']=='rigid':
            step['r'] = follow(start['l'],step['l'],start['r'],True)
        for s in goal:
            solve(robot,s,step[s],q,ref,links,frames[s],elbow*i/n)
        prev = qs[-1]
        span = np.max(np.abs(q-prev))
        if span > (.35 if linear else np.pi/2):
            raise ValueError("关节变化过大，请增加中间点")
        samples = max(1,math.ceil(span/math.radians(1)))
        for fraction in np.linspace(1/samples,1,samples):
            sample = prev+(q-prev)*fraction
            minimum = min(minimum, guard(robot,sample,ref,links,obstacles))
            if not linear:
                for s in goal:
                    p,r,*_ = robot._state_at(s,sample,ref,links)
                    w = robot.wrist[s]
                    paths[s].append((p[w]+r[w].apply(frames[s][0])).tolist())
        qs.append(q)
        if linear:
            for s in goal:
                paths[s].append(step[s][0].tolist())
    return np.array(qs),goal,paths,minimum,distance


def trajectory(qs, speed, distance, velocity):
    """Shared smooth time law, bounded by the largest joint slope over all segments."""
    if not 1<=speed<=100:
        raise ValueError('速度倍率范围 1–100%')
    count = len(qs)-1
    travel = np.max(np.abs(np.diff(qs,axis=0))/velocity)*count
    ticks = max(4,math.ceil(120*1.5*max(travel,distance/.45)*100/speed))
    if ticks>120*300:
        raise ValueError('运动超过 5 分钟，请提高速度或缩短行程')
    for i in range(1,ticks+1):
        t = i/ticks
        u = t*t*(3-2*t)*count
        j = min(int(u),count-1)
        yield qs[j]+(u-j)*(qs[j+1]-qs[j])
