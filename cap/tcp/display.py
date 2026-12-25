"""Session-only USD overlays, link-local triangle buffers and calibrated camera frames."""
from collections import deque
import struct
import time
from types import SimpleNamespace

import cv2
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
import omni.replicator.core as rep
from cap.environment.cameras import CameraRecorder
from .web import DATA


def mesh_data(stage, robot):
    cache = UsdGeom.XformCache()
    output = bytearray()
    for i,name in enumerate(robot.links):
        prim = stage.GetPrimAtPath(robot.profile.robot_root+'/Bodies/'+name)
        inv = cache.GetLocalToWorldTransform(prim).GetInverse()
        meshes = [m for m in Usd.PrimRange(prim) if m.IsA(UsdGeom.Mesh)]
        for m in [m for m in meshes if not m.HasAPI(UsdPhysics.CollisionAPI)] or meshes:
            mesh = UsdGeom.Mesh(m)
            mat = np.asarray(cache.GetLocalToWorldTransform(m)*inv)
            points = np.asarray(mesh.GetPointsAttr().Get())@mat[:3,:3]+mat[3,:3]
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            if not np.all(counts==3):
                starts = counts.cumsum()-counts
                ids = np.concatenate([np.column_stack((ids[a],ids[a+k],ids[a+k+1])).ravel()
                                      for k in range(1,int(counts.max())-1) if len(a:=starts[counts>k+1])])
            output.extend(struct.pack('<III',i,len(points),len(ids)))
            output.extend(points.astype('<f4').tobytes())
            output.extend(ids.astype('<u4').tobytes())
    return bytes(output)


class Display:
    def __init__(self,env,hub,enabled):
        self.env, self.hub = env,hub
        stage = env.ctx.get_stage()
        if not hub.mesh:
            hub.mesh = mesh_data(stage,env.robot)
        self.rec = None
        if enabled:
            profile = env.profile
            specs = {}
            for name, spec in profile.camera_specs.items():
                prim = stage.GetPrimAtPath(spec[0])
                if prim and prim.IsActive() and prim.IsA(UsdGeom.Camera):
                    specs[name] = spec
            if specs != profile.camera_specs:
                # Missing cameras still have a calibrated TCP, but cannot stream RGB-D.
                profile = SimpleNamespace(camera_specs=specs, name=profile.name,
                    display_name=profile.display_name, workcell_root=profile.workcell_root,
                    monitor_camera_pose=profile.monitor_camera_pose)
            self.rec = CameraRecorder(stage,DATA,1,profile=profile)
        self.history = deque(maxlen=16)
        self.axes, self.goals, self.paths = {},{},{}
        for s in 'lr':
            path = env.profile.workcell_root+'/TCPConsole/'+s
            for i,c in enumerate(((1.,.04,.04),(.08,1.,.15),(.05,.35,1.))):
                self.axes[s,i] = self.curve(stage,path+'Axis'+str(i),c,.005)
            self.paths[s] = self.curve(stage,path+'Path',(.1,1.,.72),.003)
            ball = UsdGeom.Sphere.Define(stage,path+'Target')
            ball.CreateRadiusAttr(.018)
            ball.CreateDisplayColorAttr([(1.,.61,.14)])
            ball.CreateDisplayOpacityAttr([.42])
            self.goals[s] = ball, ball.AddTranslateOp()
        self.mark({},{})

    @staticmethod
    def curve(stage,path,color,width):
        curve = UsdGeom.BasisCurves.Define(stage,path)
        curve.CreateTypeAttr('linear')
        curve.CreateCurveVertexCountsAttr([2])
        curve.CreateWidthsAttr([width])
        curve.SetWidthsInterpolation('constant')
        curve.CreateDisplayColorAttr([color])
        return curve

    def mark(self,goal,paths):
        for s,(ball,op) in self.goals.items():
            curve = self.paths[s]
            if s in goal:
                op.Set(Gf.Vec3d(*goal[s][0].tolist()))
                ball.MakeVisible()
                curve.GetCurveVertexCountsAttr().Set([len(paths[s])])
                curve.GetPointsAttr().Set(paths[s])
                curve.MakeVisible()
            else:
                ball.MakeInvisible()
                curve.MakeInvisible()

    def render(self,tcp_poses):
        for (s,i),curve in self.axes.items():
            p,r = tcp_poses[s]
            curve.GetPointsAttr().Set([p.tolist(),(p+.075*r.as_matrix()[:,i]).tolist()])
        env = self.env
        env.physx.update_transformations(True,True,False)
        if not self.rec:
            env.app.update()
            return
        rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=False,wait_for_render=True)
        links = env.robot.robot.get_link_transforms()[0].copy()
        frames, depths = {},{}
        for name,(_,rgb,depth,size) in self.rec.streams.items():
            a = np.asarray(rgb.get_data())
            if a.shape[:2]!=size[::-1]:
                return
            frames[name] = cv2.imencode('.jpg',a[...,:3][...,::-1],[cv2.IMWRITE_JPEG_QUALITY,83])[1].tobytes()
            if depth:
                d = np.asarray(depth.get_data()).squeeze()
                if d.shape!=size[::-1]:
                    return
                depths[name] = (d.copy(),*self.rec.calibration(name,env.robot,links))
        self.hub.frames = frames
        self.hub.seq += 1
        self.hub.images[str(self.hub.seq)] = frames
        if len(self.hub.images)>16:
            self.hub.images.pop(next(iter(self.hub.images)))
        self.history.append((self.hub.seq,depths))

    def pick(self,cmd):
        data = dict(self.history).get(cmd['seq'])
        if not data or cmd['camera'] not in data:
            raise ValueError('深度画面不可用，请重新选点')
        d,(fx,fy,cx,cy),dist,tf = data[cmd['camera']]
        x,y = int(cmd['u']*d.shape[1]), int(cmd['v']*d.shape[0])
        if not (0<=x<d.shape[1] and 0<=y<d.shape[0] and .03<d[y,x]<6):
            raise ValueError('像素无有效深度')
        K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        a,b = cv2.undistortPoints(np.array([[[x+.5,y+.5]]]),K,np.asarray(dist)).ravel()
        return (tf[:3,3]+tf[:3,:3]@np.array([a,-b,-1])*d[y,x]).tolist()

    def close(self):
        if self.rec:
            self.rec.close(self.env.app)
