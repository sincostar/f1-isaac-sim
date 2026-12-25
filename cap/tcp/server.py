"""Only this thread may access PhysX, USD and Replicator."""
from collections import deque
import json
from pathlib import Path
from queue import Empty
import time
import traceback

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Gf
from scipy.spatial.transform import Rotation as R
from cap.environment.runtime import Workcell, DT
from cap.robot.profiles import get_profile, ROOT
from .display import Display
from .motion import plan, trajectory, tcp, tcp_frame, pack, errors, guard, vector
from .teach import Teach

ROWS = np.array([0],np.int32)
USD_FROM_OPTICAL = np.diag([1, -1, -1])
CAMERA_CALIBRATION = Path(__file__).with_name('f1_wrist_camera.json')


def wrist_camera_frames(stage, profile):
    """Read the optical frames in link7 coordinates from the current stage."""
    cache = UsdGeom.XformCache()
    bodies = profile.robot_root + '/Bodies/'
    frames = {}
    calibration = None
    for name in ('left', 'right'):
        side = name[0]
        wrist = stage.GetPrimAtPath(bodies + profile.wrist_link_name(side))
        camera_path = profile.camera_specs[name][0]
        camera = stage.GetPrimAtPath(camera_path)
        wrist_from_world = cache.GetLocalToWorldTransform(wrist).GetInverse()
        if camera and camera.IsActive() and camera.IsA(UsdGeom.Camera):
            # USD uses row vectors. Transpose before applying the optical basis change.
            matrix = np.asarray(cache.GetLocalToWorldTransform(camera) * wrist_from_world).T
        else:
            if calibration is None:
                calibration = json.loads(CAMERA_CALIBRATION.read_text(encoding='utf8'))['cameras']
            mount = stage.GetPrimAtPath(bodies + profile.camera_link_names(side)[0])
            if not mount or not mount.IsActive():
                matrix = np.asarray(calibration[name]['link7_T_optical'])
                frames[side] = matrix[:3, 3].copy(), R.from_matrix(matrix[:3, :3])
                continue
            wrist_from_mount = np.asarray(cache.GetLocalToWorldTransform(mount) * wrist_from_world).T
            matrix = wrist_from_mount @ np.asarray(calibration[name]['local'])
        frames[side] = matrix[:3, 3].copy(), R.from_matrix(matrix[:3, :3] @ USD_FROM_OPTICAL)
    return frames


class Console:
    def __init__(self,app,hub,args):
        self.app,self.hub,self.args = app,hub,args
        self.env = Workcell(app,lambda _:None,85.,profile=get_profile('f1'))
        self.teach = Teach()
        self.status = '就绪'
        self.serial = 0
        self.activity = None
        self.playback = deque()
        self.goal,self.paths = {},{}
        self.clearance = None
        self.selected = 'policy'
        self.custom_offset = None
        self.load('f5','fixed')

    def load(self,scene,physics):
        if scene not in ('empty','table','f5','f4','f2s') or physics not in ('fixed','free'):
            raise ValueError('无效场景')
        if self.teach.recording:
            raise ValueError('请先结束录制')
        self.hub.state = dict(phase='加载工位')
        self.hub.frames = {}
        self.hub.images.clear()
        if hasattr(self,'display'):
            self.display.close()
        self.scene = scene
        self.physics = physics if scene not in ('empty','table') else 'fixed'
        self.env.gui = self.args.gui
        profile = self.env.profile
        def configure(stage):
            hide = ['Box','Worktable'] if scene=='empty' else ['Box'] if scene=='table' else []
            for name in hide:
                prim = stage.GetPrimAtPath(profile.workcell_root+'/Workcell/'+name)
                UsdGeom.Imageable(prim).MakeInvisible()
                for child in Usd.PrimRange(prim):
                    if child.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Set(False)
        self.env.reset(carton=('f5' if scene in ('empty','table') else scene)+'_rebound',
                       carton_seed='7/1',carton_physics=self.physics,stage_setup=configure)
        self.env.gui = False
        self.robot = r = self.env.robot
        self.body = [r.names.index('body_joint_'+str(i)) for i in range(1,6)]
        self.home = r.joint_positions().copy()
        # Higher drive stiffness and damping reduce gravity sag during teleoperation.
        stiffness,damping = r.robot.get_dof_stiffnesses().copy(),r.robot.get_dof_dampings().copy()
        stiffness[:,r.arm_indices] = np.maximum(stiffness[:,r.arm_indices],50000.)
        damping[:,r.arm_indices] = np.maximum(damping[:,r.arm_indices],1000.)
        r.robot.set_dof_stiffnesses(stiffness,ROWS)
        r.robot.set_dof_dampings(damping,ROWS)
        r.target[0] = self.home
        self.settle = 0
        self.last_pick = None
        self.box_home = self.env.carton.box.get_dof_positions().copy()
        self.box_root = self.env.carton.box.get_root_transforms().copy()
        mapping = json.loads((ROOT/'asset/f1/joint_mapping.json').read_text(encoding='utf8'))
        rates = {j['usd_name']:j['limits']['velocity'] for j in mapping['joints'].values()}
        self.velocity = np.array([min(rates.get(n,1.),1.3) for n in r.names])
        stage = self.env.ctx.get_stage()
        self.camera_frames = wrist_camera_frames(stage, profile)
        self.frames = self.tcp_frames(self.selected, self.custom_offset)
        self.table = []
        if scene!='empty':
            top = stage.GetPrimAtPath(profile.workcell_root+'/Workcell/Worktable/TableTop')
            bounds = UsdGeom.BBoxCache(0,['default','render','proxy']).ComputeWorldBound(top).ComputeAlignedRange()
            if not bounds.IsEmpty():
                self.table = [(np.array(bounds.GetMidpoint()),np.eye(3),np.array(bounds.GetSize())/2)]
        self.display = Display(self.env,self.hub,self.args.camera_hz>0)
        self.goal,self.paths = {},{}
        self.clearance = None
        self.pick = None
        self.fault = False
        print('TCP ready',scene,self.physics,len(self.hub.mesh),flush=True)

    def tcp_frames(self, selected, custom=None):
        if selected == 'camera':
            return self.camera_frames
        if selected not in ('policy', 'link7', 'flange', 'contact', 'custom'):
            raise ValueError('未知 TCP 控制点')
        frames = {}
        for side in 'lr':
            tip = self.robot.tips[side]
            offset = dict(policy=tip, contact=[.052, tip[1], .2525], link7=[0, 0, 0],
                          flange=[0, 0, .1105], custom=custom)[selected]
            frames[side] = tcp_frame(offset)
        if selected == 'custom':
            offset = frames['l'][0]
            if np.linalg.norm(offset) > 1:
                raise ValueError('偏移上限 1 m')
            frames['r'] = tcp_frame([offset[0], abs(offset[1]), offset[2]])
        return frames

    def poses(self,links):
        return {s:tcp(links[self.robot.wrist[s]],self.frames[s]) for s in 'lr'}

    def state(self):
        r = self.robot
        q = r.joint_positions().astype(float)
        links = r.robot.get_link_transforms()[0].copy()
        poses = self.poses(links)
        return dict(ready=True,step=self.env.tick,sim_s=round(self.env.tick*DT,4),scene=self.scene,
            physics=self.physics,phase='故障' if self.fault else '执行中' if self.activity else '保持',
            status=self.status,serial=self.serial,active=bool(self.activity),fault=self.fault,
            q=q.tolist(),links=links.tolist(),base=links[r.links.index('base_link')].tolist(),
            names=r.names,arms=r.arm,body=self.body,limits=r.limits.tolist(),
            grip={s:float(np.clip(q[r.grip[s]]/r.limits[r.grip[s],1]*100,0,100)) for s in 'lr'},
            tcp=self.selected,offsets={s:f[0].tolist() for s,f in self.frames.items()},
            tcp_rotations={s:f[1].as_quat().tolist() for s,f in self.frames.items()},
            tcp_convention='optical_z_forward_x_right_y_down' if self.selected=='camera' else 'link7_aligned',
            cameras=list(self.hub.frames),
            tips={s:pack(p) for s,p in poses.items()},targets={s:pack(p) for s,p in self.goal.items()},
            paths=self.paths,errors={s:errors(poses[s],g) for s,g in self.goal.items()},
            clearance=self.clearance,recording=self.teach.recording,samples=len(self.teach.samples),
            points=[(x['name'],x['speed'],x['scene']) for x in self.teach.points],
            pick=getattr(self,'pick',None),contacts=self.env.recent_carton_body_contacts())

    def inform(self,msg):
        self.status = msg
        self.serial += 1
        print('TCP',msg,flush=True)

    def hold(self):
        r = self.robot
        self.activity = None
        self.playback.clear()
        q = r.joint_positions()
        r.target[0] = q
        r.locked_positions[:] = q[r.locked_idx]
        self.mark({},{},None)

    def mark(self,goal,paths,clearance):
        self.goal,self.paths = goal,paths
        self.clearance = None if clearance is None else round(clearance*1000,1)
        self.display.mark(goal,paths)

    def obstacles(self):
        return self.table + ([] if self.scene in ('empty','table') else list(self.env.carton.panel_envelopes().values()))

    def joint_move(self,q,end,speed,seconds=0):
        r = self.robot
        links = r.robot.get_link_transforms()[0].copy()
        n = max(1,int(np.ceil(np.max(np.abs(end-q))/.04)))
        obstacles = self.obstacles()
        for u in np.linspace(1/n,1,n):
            sample = q+(end-q)*u
            if self.hub.stop.is_set():
                raise ValueError('已取消')
            body = self.body_transform(links,sample-q) if np.max(abs((sample-q)[self.body]))>1e-5 else None
            guard(r,sample,q,links,obstacles,body)
        self.mark({},{},None)
        self.activity = trajectory(np.array([q,end]),speed,seconds*.45/1.5,self.velocity)

    def body_transform(self,links,delta):
        r = self.robot
        stage = self.env.ctx.get_stage()
        mat, shift = np.eye(3), np.zeros(3)
        for i in self.body:
            joint = UsdPhysics.RevoluteJoint.Get(stage,r.profile.robot_root+'/Joints/'+r.names[i])
            link = joint.GetBody1Rel().GetTargets()[0].name
            tf = links[r.links.index(link)]
            rot = R.from_quat(tf[3:])
            axis = Gf.Vec3f.Axis('XYZ'.index(joint.GetAxisAttr().Get()))
            axis = rot.apply(np.array(joint.GetLocalRot1Attr().Get().Transform(axis)))
            pivot = tf[:3]+rot.apply(np.array(joint.GetLocalPos1Attr().Get()))
            d = R.from_rotvec(axis*delta[i]).as_matrix()
            shift += mat@(pivot-d@pivot)
            mat = mat@d
        return mat,shift

    def command(self,c):
        op = c['op']
        r = self.robot
        if op=='unlock':
            self.hub.estop = False
            self.inform('已解除急停，保持当前位置')
            return
        if self.hub.estop:
            raise ValueError('请先解除急停')
        if self.fault and op!='scene':
            raise ValueError('请重置场景')
        q = r.joint_positions().astype(float)
        links = r.robot.get_link_transforms()[0].copy()
        speed = float(c.get('speed',20))
        if not 1<=speed<=100:
            raise ValueError('无效速度')
        if op=='pick':
            self.pick = [self.serial+1,self.display.pick(c)]
            self.inform('已读取深度，请预览后执行')
            return
        if op=='teach':
            self.teach.command(c,self.state(),self.hub,r.names)
            self.inform('示教数据已更新')
            return
        if self.activity and op!='drag':
            raise ValueError('运动中，请等待或停止')
        if self.playback:
            raise ValueError('正在回放')
        if op=='scene':
            self.load(c['scene'],c['physics'])
        elif op=='resetBox':
            box = self.env.carton.box
            if self.physics=='free':
                box.set_root_transforms(self.box_root,ROWS)
                box.set_root_velocities(np.zeros((1,6),np.float32),ROWS)
            box.set_dof_positions(self.box_home,ROWS)
            box.set_dof_velocities(np.zeros_like(self.box_home),ROWS)
            self.env.carton.hinges_model.hold.fill(False)
        elif op=='home':
            self.joint_move(q,self.home,speed)
        elif op=='tcp':
            selected = c.get('key')
            frames = self.tcp_frames(selected, c.get('offset'))
            if selected == 'custom':
                self.custom_offset = frames['l'][0].copy()
            self.selected, self.frames = selected, frames
            self.mark({},{},None)
        elif op in ('body','grip'):
            end = q.copy()
            if op=='body':
                end[self.body] = np.radians(vector(c['angles'],5))
            else:
                for s in {'l':'l','r':'r','pair':'lr','sync':'lr','rigid':'lr'}[c['arm']]:
                    i = r.grip[s]
                    end[i] = r.limits[i,1]*float(c['percent'])/100
            self.joint_move(q,end,speed)
        elif op=='play':
            if self.teach.recording:
                raise ValueError('请先结束录制')
            rows = self.teach.samples if c['track'] else self.teach.points
            if 'index' in c:
                rows = [rows[int(c['index'])]]
            if not rows or any(x['scene']!=self.scene for x in rows):
                raise ValueError('示教记录为空或场景不一致')
            for i,x in enumerate(rows):
                dt = x['t']-rows[i-1]['t'] if c['track'] and i else 0
                self.playback.append((np.array(x['q']),100 if dt else x['speed'],dt))
        elif op in ('move','preview','drag'):
            qs,goal,paths,minimum,distance = plan(r,links,q,self.frames,c,self.obstacles(),self.hub.stop.is_set)
            self.mark(goal,paths,minimum)
            self.settle = 0
            if op!='preview':
                self.activity = trajectory(qs,speed,distance,self.velocity)
            self.inform('IK 预览通过' if op=='preview' else '轨迹预检通过')
            return
        else:
            raise ValueError('未知指令')
        self.inform('已接受操作')

    def tick(self):
        h,r = self.hub,self.robot
        if h.stop.is_set():
            h.stop.clear()
            self.hold()
            self.inform('急停已锁止' if h.estop else '已停止并保持')
            if self.teach.recording:
                self.teach.recording = False
                self.teach.save(r.names)
        try:
            gen,c = h.commands.get_nowait()
            if gen==h.generation:
                self.command(c)
                r = self.robot
        except Empty:
            pass
        except Exception as exc:
            self.inform(str(exc))
            traceback.print_exc()
        if h.stop.is_set() or self.fault:
            return
        if not self.activity and self.playback:
            self.joint_move(r.joint_positions().astype(float),*self.playback.popleft())
        if self.activity:
            target = next(self.activity,None)
            if target is None:
                self.settle += 1
                if self.goal and self.settle>=18:
                    poses = self.poses(r.robot.get_link_transforms()[0])
                    errs = [errors(poses[s],g) for s,g in self.goal.items()]
                    if all(mm<=1 and deg<=.5 for mm,deg in errs):
                        self.activity = None
                        self.inform('已到位')
                    elif self.settle>=160:
                        self.activity = None
                        self.inform('未达到 1 mm / 0.5° 容差，请查看实测误差')
                elif not self.goal and (self.playback or self.settle>=20):
                    self.activity = None
                    if not self.playback:
                        self.inform('关节轨迹结束')
            else:
                self.settle = 0
                r.target[0] = target
                r.locked_positions[:] = target[r.locked_idx]
        self.env.step(1,'tcp.manual')

    def run(self):
        start = deadline = capture = publish = time.monotonic()
        h = self.hub
        while self.app.is_running():
            now = time.monotonic()
            if self.args.test_seconds and now-start>self.args.test_seconds:
                break
            if now<deadline:
                time.sleep(min(deadline-now,.005))
                continue
            deadline = max(deadline+DT,now-.12)
            try:
                self.tick()
            except Exception as exc:
                traceback.print_exc()
                self.hold()
                self.fault = self.robot.safety_stop
                self.inform(str(exc))
            if now>=capture and (deadline>=now-DT or now-capture>.25):
                capture = now+1/(self.args.camera_hz or 10)
                self.display.render(self.poses(self.robot.robot.get_link_transforms()[0]))
                capture = max(capture,time.monotonic()+.02)
                if self.teach.recording:
                    self.teach.samples.append(self.teach.sample(self.state(),h))
            if now>=publish:
                publish = now+.033
                h.state = self.state()
        if self.teach.recording:
            self.teach.save(self.robot.names)
