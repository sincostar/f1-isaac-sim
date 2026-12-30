import * as T from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';
import {TransformControls} from './vendor/TransformControls.js';

export function create(host, onDrag) {
  const renderer = new T.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(1.7,devicePixelRatio));
  const canvas=renderer.domElement;
  host.replaceChildren(canvas);
  const scene=new T.Scene(), camera=new T.PerspectiveCamera(42,1,.01,20);
  scene.background=new T.Color(0x141c20);
  camera.up.set(0,0,1);
  const grid=new T.GridHelper(6,60,0x4d7369,0x28363b);
  grid.rotation.x=Math.PI/2;
  scene.add(grid,new T.HemisphereLight(0xe4f6ff,0xd4e4e0,1.8));
  const light=new T.DirectionalLight(0xfff4e4,2.1);
  light.position.set(1,2,4);
  scene.add(light);
  const orbit=new OrbitControls(camera,canvas);
  const handle=new T.Object3D();
  const control=new TransformControls(camera,canvas);
  control.setSize(.75);
  scene.add(handle,control.getHelper());
  control.attach(handle);
  control.addEventListener('dragging-changed',e=>orbit.enabled=!e.value);
  const drag=final=>onDrag([...handle.position.toArray(),...handle.quaternion.toArray()],final);
  let prev=0;
  control.addEventListener('objectChange',()=>{
    if(control.dragging && performance.now()-prev>155){
      prev=performance.now();
      drag(false);
    }
  });
  control.addEventListener('mouseUp',()=>drag(true));
  function reset(){
    camera.position.set(2.38,1.07,1.78);
    orbit.target.set(.56,-.1,1);
    orbit.update();
  }
  reset();
  const groups=[];
  fetch('./mesh').then(r=>{if(!r.ok)throw Error('robot mesh '+r.status);return r.arrayBuffer()}).then(buf=>{
    const dv=new DataView(buf);
    for(let off=0;off<buf.byteLength;){
      const i=dv.getUint32(off,true),n=dv.getUint32(off+4,true),m=dv.getUint32(off+8,true);
      off+=12;
      const geo=new T.BufferGeometry();
      geo.setAttribute('position',new T.BufferAttribute(new Float32Array(buf,off,n*3),3));
      off+=n*12;
      geo.setIndex(new T.BufferAttribute(new Uint32Array(buf,off,m),1));
      off+=m*4;
      geo.computeVertexNormals();
      if(!groups[i]){groups[i]=new T.Group();scene.add(groups[i])}
      groups[i].add(new T.Mesh(geo,new T.MeshStandardMaterial({
        color:i%4===0?0x65818b:0xc2d5d4,metalness:.18,roughness:.65,side:T.DoubleSide
      })));
    }
    if(latest)update(...latest);
  }).catch(error=>onDrag?.error?.(error));
  const axes={},goals={},paths={};
  for(const s of 'lr'){
    axes[s]=new T.AxesHelper(.115);
    goals[s]=new T.Mesh(new T.SphereGeometry(.02),new T.MeshBasicMaterial({color:0xffb066,transparent:true,opacity:.6}));
    paths[s]=new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color:0x7fe4bd}));
    scene.add(axes[s],goals[s],paths[s]);
  }
  new ResizeObserver(()=>{
    const w=host.clientWidth,h=host.clientHeight;
    if(!h||!w)return;
    renderer.setSize(w,h);
    camera.aspect=w/h;
    camera.updateProjectionMatrix();
  }).observe(host);
  let key='';
  let latest;
  function pose(object,a){
    object.position.fromArray(a);
    object.quaternion.fromArray(a,3);
  }
  function update(data,side,mode,local){
    if(!data?.links || !data.tips)return;
    latest=[data,side,mode,local];
    if(!host.clientWidth)return;
    groups.forEach((g,i)=>pose(g,data.links[i]));
    for(const s of 'lr'){
      pose(axes[s],data.tips[s]);
      paths[s].visible=goals[s].visible=!!data.targets[s];
      if(data.targets[s]){
        pose(goals[s],data.targets[s]);
        if(key!==data.serial){
          paths[s].geometry.dispose();
          paths[s].geometry=new T.BufferGeometry().setFromPoints(data.paths[s].map(a=>new T.Vector3(...a)));
        }
      }
    }
    key=data.serial;
    if(!control.dragging){
      pose(handle,data.tips[side]);
      control.setMode(mode);
      control.setSpace(local?'local':'world');
    }
    renderer.render(scene,camera);
  }
  orbit.addEventListener('change',()=>renderer.render(scene,camera));
  control.addEventListener('change',()=>renderer.render(scene,camera));
  return {update,reset,focus(){
    orbit.target.copy(handle.position);
    camera.position.copy(handle.position).add(new T.Vector3(.58,.4,.32));
    orbit.update();
  }};
}
