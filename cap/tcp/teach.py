"""Persist the currently selected take and named poses in the local runs directory."""
import csv
import json
from pathlib import Path
import time

import numpy as np

from .web import DATA


class Teach:
    def __init__(self):
        DATA.mkdir(parents=True,exist_ok=True)
        self.points, self.samples = [], []
        self.recording = False
        path = DATA/'teach.json'
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf8'))
            self.points, self.samples = saved['points'],saved['samples']

    def save(self,names):
        rows = self.points+self.samples
        keys = ['name','t','speed','scene','frame','images']
        headers = keys+names+[s+'_'+a for s in 'lr' for a in ('x','y','z','qx','qy','qz','qw','opening_pct')]
        for ext in ('csv','npz','json'):
            path = DATA/('teach.'+ext)
            tmp = path.with_suffix('.'+ext+'.tmp')
            if ext=='json':
                tmp.write_text(json.dumps(dict(joints=names,units='m, rad, XYZW, s',points=self.points,
                                               samples=self.samples),ensure_ascii=False),encoding='utf8')
            elif ext=='csv':
                with tmp.open('w',encoding='utf-8-sig',newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(headers)
                    for x in rows:
                        writer.writerow([x[k] for k in keys]+x['q']+sum([x['tips'][s]+[x['grip'][s]] for s in 'lr'],[]))
            else:
                with tmp.open('wb') as f:
                    np.savez_compressed(f,joints=names,q=[x['q'] for x in rows],time=[x['t'] for x in rows],
                                        tcp=[[x['tips'][s] for s in 'lr'] for x in rows],
                                        grip=[[x['grip'][s] for s in 'lr'] for x in rows],
                                        names=[x['name'] for x in rows],point_count=len(self.points),
                                        metadata=json.dumps([{k:x[k] for k in keys} for x in rows]))
            tmp.replace(path)

    def sample(self,state,hub,name='',speed=20):
        row = {k:state[k] for k in ('q','scene','tips','grip','offsets')}
        stamp = str(time.time_ns())
        images = {}
        for camera,data in hub.frames.items():
            path = DATA/'images'/f'{stamp}-{camera}.jpg'
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
            images[camera] = str(path.relative_to(DATA))
        return dict(row,name=name,t=state['sim_s'],speed=speed,frame=hub.seq,images=images)

    def command(self,c,state,hub,names):
        kind = c['kind']
        if kind=='record':
            if self.recording:
                raise ValueError('录制中')
            self.samples = []
            self.recording = True
            return
        if kind=='finish':
            self.recording = False
        elif kind in ('save','update'):
            row = self.sample(state,hub,str(c['name'])[:64],float(c['speed']))
            if kind=='save':
                self.points.append(row)
            else:
                self.points[int(c['index'])] = row
        elif kind=='delete':
            self.points.pop(int(c['index']))
        else:
            raise ValueError('无效示教命令')
        self.save(names)
