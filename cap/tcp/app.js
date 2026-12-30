import {create} from './view.js';
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const BASE_URL = new URL('./', location.href);
const wsUrl = new URL('ws', BASE_URL);
wsUrl.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
const viaMonitor = location.pathname.startsWith('/tcp/');
if (viaMonitor) $('#auto').href = '/';
let ws,state,owner=false,view,pointSeq=-1,imageSeq=-1,recording=false,jogTimer=null;
function info(t){$('#log').textContent=new Date().toLocaleTimeString()+' · '+t+'\n'+$('#log').textContent.slice(0,700)}
function send(c){if(ws?.readyState!==WebSocket.OPEN){info('TCP 服务未连接');return false}if(!owner&&!['claim','estop'].includes(c.op)){info('请先取得控制权，再发送控制指令');return false}ws.send(JSON.stringify(c));return true}
function mul([ax, ay, az, aw], [bx, by, bz, bw]){
  return [
    aw*bx + ax*bw + ay*bz - az*by,
    aw*by - ax*bz + ay*bw + az*bx,
    aw*bz + ax*by - ay*bx + az*bw,
    aw*bw - ax*bx - ay*by - az*bz,
  ];
}
const inv=q=>[-q[0],-q[1],-q[2],q[3]],rotate=(q,v)=>mul(mul(q,[...v,0]),inv(q)).slice(0,3);
function euler(v){const h=Math.PI/360,a=v.map(x=>x*h),qx=[Math.sin(a[0]),0,0,Math.cos(a[0])],qy=[0,Math.sin(a[1]),0,Math.cos(a[1])],qz=[0,0,Math.sin(a[2]),Math.cos(a[2])];return mul(mul(qz,qy),qx)}
function rpy(q){const[x,y,z,w]=q;return[Math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),Math.asin(Math.max(-1,Math.min(1,2*(w*y-z*x)))),Math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))].map(a=>a*180/Math.PI)}
function rotvec(q){let a=2*Math.acos(Math.max(-1,Math.min(1,q[3])));if(a>Math.PI){a-=2*Math.PI}const s=Math.sqrt(1-q[3]*q[3]);return s<1e-8?[0,0,0]:q.slice(0,3).map(x=>x/s*a*180/Math.PI)}
function vectorQuat(v){const a=Math.hypot(...v),h=a*Math.PI/360;return a<1e-8?[0,0,0,1]:[...v.map(x=>x/a*Math.sin(h)),Math.cos(h)]}
function unitQuaternion(quaternion){
  const length = Math.hypot(...quaternion);
  if (!Number.isFinite(length) || length < 1e-12) throw Error('位姿四元数无效');
  return quaternion.map(value => value / length);
}

function matrix4(position, [x, y, z, w]){
  return [
    [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w), position[0]],
    [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w), position[1]],
    [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y), position[2]],
    [0, 0, 0, 1],
  ];
}

const exportMatrixButton = $('#exportMatrix');
function exportTcpMatrices(){
  const snapshot = state;
  if (exportMatrixButton.disabled || ws?.readyState !== WebSocket.OPEN || !snapshot?.ready) {
    info('等待 Isaac Sim TCP 位姿反馈');
    return;
  }
  try {
    const selection = $('#arm').value;
    const sides = selection === 'l' || selection === 'r' ? [selection] : ['l', 'r'];
    const base = snapshot.base;
    const baseInverse = inv(unitQuaternion(base.slice(3)));
    const arms = {};
    for (const side of sides) {
      const pose = snapshot.tips[side];
      const position = pose.slice(0, 3);
      if (!position.every(Number.isFinite) || !base.slice(0, 3).every(Number.isFinite)) {
        throw Error('位姿平移量无效');
      }
      const rotation = unitQuaternion(pose.slice(3));
      const basePosition = rotate(baseInverse, position.map((value, index) => value - base[index]));
      arms[side] = {
        world: matrix4(position, rotation),
        base: matrix4(basePosition, mul(baseInverse, rotation)),
      };
    }
    const payload = {
      format: 'row-major homogeneous transform',
      translation_unit: 'm',
      simulation_step: snapshot.step,
      simulation_time_s: snapshot.sim_s,
      scene: snapshot.scene,
      tcp: snapshot.tcp,
      tcp_convention: snapshot.tcp_convention ?? 'link7_aligned',
      tcp_offsets_m: snapshot.offsets,
      tcp_rotations_xyzw: snapshot.tcp_rotations ?? {l:[0,0,0,1],r:[0,0,0,1]},
      arms,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2) + '\n'], {type: 'application/json'});
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'f1_tcp_pose_step-' + snapshot.step + '.json';
    document.body.append(link);
    try {
      link.click();
    } finally {
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    info('已生成 TCP World / Base 4×4 JSON 下载');
  } catch (error) {
    info('TCP 矩阵导出失败：' + error.message);
  }
}

const poseIds = ['x', 'y', 'z'];
const rotationFields = {
  rpy: [['ra', 'Rx °'], ['rb', 'Ry °'], ['rc', 'Rz °']],
  rotvec: [['ra', 'Vx °'], ['rb', 'Vy °'], ['rc', 'Vz °']],
  quat: [['qx', 'Qx'], ['qy', 'Qy'], ['qz', 'Qz'], ['qw', 'Qw']],
};
const activeSide = () => $('#arm').value === 'r' ? 'r' : 'l';
const poseEdits = new Set();
const bodyEdits = new Set();
const tcpSelect = $('#tcp');
const cameraImages = $$('img[data-camera]');
let customDraft = false;
let modelVisible = false;
let pointsKey = '';
let repeatJog = false;

function shown(force = false) {
  if (force) poseEdits.clear();
  if (!state?.tips) return;
  const measured = state.tips[activeSide()];
  let p = measured.slice(0, 3), q = measured.slice(3);
  if ($('#frame').value === 'base') {
    const baseInverse = inv(unitQuaternion(state.base.slice(3)));
    p = rotate(baseInverse, p.map((value, i) => value - state.base[i]));
    q = mul(baseInverse, q);
  } else if ($('#frame').value === 'tool') {
    p = [0, 0, 0];
    q = [0, 0, 0, 1];
  }
  const type = $('#orient').value;
  const angles = type === 'quat' ? q : type === 'rotvec' ? rotvec(q) : rpy(q);
  function update(id, value, digits) {
    const input = $('#' + id);
    if (force || (!poseEdits.has(id) && !input.matches(':focus'))) input.value = value.toFixed(digits);
  }
  poseIds.forEach((id, i) => update(id, p[i] * 1000, 2));
  rotationFields[type].forEach(([id], i) => update(id, angles[i], type === 'quat' ? 5 : 2));
}

function build() {
  const type = $('#orient').value;
  const input = ([id, label], step) => `<label>${label}<input id="${id}" type="number" step="${step}"></label>`;
  $('#fields').innerHTML = `
    <div class="pose-row">${poseIds.map(id => input([id, id.toUpperCase() + ' mm'], '.1')).join('')}</div>
    <div class="pose-row ${type}">${rotationFields[type].map(field => input(field, type === 'quat' ? '.00001' : '.01')).join('')}</div>`;
  shown(true);
}

function read() {
  const position = poseIds.map(id => +$('#' + id).value / 1000);
  const type = $('#orient').value;
  const values = rotationFields[type].map(([id]) => +$('#' + id).value);
  const rotation = type === 'quat' ? unitQuaternion(values) : type === 'rpy' ? euler(values) : vectorQuat(values);
  return [...position, ...rotation];
}

function showTcpOptions() {
  $('#customRow').hidden = tcpSelect.value !== 'custom';
  $('#tcpHint').hidden = tcpSelect.value !== 'camera';
}

function syncTcp(s) {
  if (s.tcp && !tcpSelect.matches(':focus') && !customDraft) {
    if (s.tcp !== tcpSelect.value) {
      tcpSelect.value = s.tcp;
      poseEdits.clear();
    }
    if (s.tcp === 'custom' && s.offsets && !$('#custom').matches(':focus') && !$('#custom').dataset.edited) {
      $('#custom').value = s.offsets.l.map(value => +(value * 1000).toFixed(3)).join(',');
    }
    showTcpOptions();
  }
}

function showImage(img, loaded) {
  img.dataset.loaded = loaded ? 'true' : '';
  img.previousElementSibling.hidden = loaded;
  img.hidden = !loaded || (img.id === 'overview' && modelVisible);
}
for (const img of cameraImages) {
  img.onload = () => showImage(img, true);
  img.onerror = () => showImage(img, false);
}

function updateImages(s) {
  if (!s.ready) {
    imageSeq = -1;
    for (const img of cameraImages) {
      img.removeAttribute('src');
      showImage(img, false);
    }
    return;
  }
  if (!s.seq || imageSeq === s.seq || s.cameras?.length === 0) return;
  imageSeq = s.seq;
  for (const img of cameraImages) {
    const name = img.dataset.camera;
    if (!s.cameras || s.cameras.includes(name)) img.src = new URL(name + '.jpg?seq=' + s.seq, BASE_URL).href;
  }
}

function drawJoints(s) {
  $('#joints').replaceChildren(...Array.from('lr', side => {
    const column = document.createElement('article');
    const header = document.createElement('div');
    header.className = 'row joint-heading';
    const heading = document.createElement('h3');
    heading.textContent = side === 'l' ? '左臂' : '右臂';
    const grip = document.createElement('span');
    grip.className = 'badge num good';
    grip.textContent = '夹爪 ' + Math.round(s.grip[side]) + '%';
    header.append(heading, grip);
    column.append(header);
    s.arms[side].forEach((i, joint) => {
      const row = document.createElement('div');
      row.className = 'joint';
      const name = document.createElement('span');
      name.textContent = 'J' + (joint + 1);
      const meter = document.createElement('span');
      meter.className = 'meter';
      const fill = document.createElement('i');
      const [lo, hi] = s.limits[i];
      const fraction = hi > lo ? Math.max(0, Math.min(1, (s.q[i] - lo) / (hi - lo))) : 0;
      fill.style.width = (fraction * 100) + '%';
      meter.append(fill);
      const value = document.createElement('b');
      value.textContent = (s.q[i] * 180 / Math.PI).toFixed(1) + '°';
      row.append(name, meter, value);
      column.append(row);
    });
    return column;
  }));
}

function drawPoints(points) {
  const key = JSON.stringify(points);
  if (key === pointsKey) return;
  pointsKey = key;
  $('#points').replaceChildren(...points.map(([label, , scene], index) => {
    const row = document.createElement('div');
    const name = document.createElement('span');
    const play = document.createElement('button');
    const remove = document.createElement('button');
    row.className = 'point';
    name.textContent = (index + 1) + '. ' + label + ' · ' + scene;
    play.textContent = '回放';
    play.onclick = () => send({op:'play', track:false, index});
    remove.textContent = '删除';
    remove.onclick = () => send({op:'teach', kind:'delete', index});
    row.append(name, play, remove);
    return row;
  }));
}

function drawBody(s, force = false) {
  if (!s?.body) return;
  if (force) bodyEdits.clear();
  $$('.bodyangle').forEach((input, i) => {
    if (force || (!bodyEdits.has(input) && !input.matches(':focus'))) {
      input.value = (s.q[s.body[i]] * 180 / Math.PI).toFixed(1);
    }
  });
  $('#sys').textContent = '反馈 ' + (s.status || '保持') + ' · 序号 ' + s.serial + ' · 故障 ' + (s.fault ? '是' : '否');
}

function updateView() {
  view?.update(state, activeSide(), $('#gizmo').value, $('#frame').value === 'tool');
}

function renderState(s) {
  const wasReady = state?.ready;
  state = s;
  owner = !!s.owner;
  if (!owner) endJog();
  exportMatrixButton.disabled = !(s.ready && s.base && s.tips?.l && s.tips?.r);
  $('#dot').classList.toggle('on', !!s.ready && !s.estop && !s.fault);
  $('#dot').classList.toggle('fault', !!(s.estop || s.fault));
  $('#status').textContent = s.estop ? '急停已锁止' : s.fault ? '仿真故障' : !s.ready ? '正在加载仿真' :
    owner ? '本窗口拥有控制租约' : s.available ? '仿真在线' : '其他窗口拥有控制租约';
  $('#claim').disabled = !s.available && !owner;
  $('#unlock').hidden = !s.estop;
  $('#phase').textContent = s.phase;
  updateImages(s);
  if (!s.ready) {
    poseEdits.clear();
    bodyEdits.clear();
    pointSeq = -1;
    return;
  }
  $('#stage').textContent = s.scene.toUpperCase() + ' · ' + (s.scene === 'empty' || s.scene === 'table' ? '无纸箱' : s.physics === 'free' ? '自由纸箱' : '固定纸箱');
  $('#time').textContent = s.sim_s.toFixed(2) + ' s';
  $('#feedback').textContent = s.step + ' · ' + Object.keys(s.contacts || {}).length + ' 组接触';
  $('#clearance').textContent = s.clearance == null ? '等待 IK 预检' : '净距 ' + s.clearance + ' mm';
  $('#clearance').classList.toggle('good', s.clearance != null);
  $('#samples').textContent = (s.samples || 0) + ' 帧';
  $('#errors').replaceChildren(...Object.entries(s.errors || {}).map(([side, [mm, deg]]) => {
    const pill = document.createElement('span');
    pill.className = 'badge num ' + (mm <= 1 && deg <= .5 ? 'good' : 'warn');
    pill.textContent = (side === 'l' ? '左臂' : '右臂') + ' · ' + mm.toFixed(2) + ' mm · ' + deg.toFixed(2) + '°';
    return pill;
  }));
  syncTcp(s);
  shown();
  updateView();
  drawJoints(s);
  drawPoints(s.points || []);
  drawBody(s);
  if (s.status && (!wasReady || $('#log').dataset.serial !== String(s.serial))) {
    $('#log').dataset.serial = s.serial;
    info(s.status);
  }
  if (s.pick && s.pick[0] !== pointSeq) {
    pointSeq = s.pick[0];
    $('#frame').value = 'world';
    shown(true);
    poseIds.forEach((id, i) => {
      $('#' + id).value = (s.pick[1][i] * 1000).toFixed(1);
      poseEdits.add(id);
    });
    info('RGB-D 深度已转换至 World，请检查并预检目标');
  }
  if (recording !== s.recording) {
    recording = !!s.recording;
    $('#record').textContent = recording ? '结束录制' : '开始录制';
  }
}

function connect() {
  ws = new WebSocket(wsUrl);
  ws.onopen = () => info('Isaac Sim TCP WebSocket 已连接');
  ws.onclose = () => {
    owner = false;
    customDraft = false;
    delete $('#custom').dataset.edited;
    endJog();
    updateImages({ready:false});
    exportMatrixButton.disabled = true;
    $('#status').textContent = '断开，仿真会停止并保持';
    $('#dot').classList.remove('on', 'fault');
    setTimeout(connect, 1000);
  };
  ws.onmessage = event => {
    const s = JSON.parse(event.data);
    if (!viaMonitor && s.monitor) $('#auto').href = `${location.protocol}//${location.hostname}:${s.monitor}/`;
    if (s.notice) info(s.notice);
    else renderState(s);
  };
}

function command(op) {
  try {
    const arm = $('#arm').value, pose = read();
    const poses = arm === 'pair' ? {l:pose, r:pose} : {[activeSide()]:pose};
    if (send({op, arm, frame:$('#frame').value, relative:$('#mode').value === 'rel', part:$('#part').value,
      motion:$('#motion').value, speed:+$('#speed').value, elbow:+$('#elbow').value, poses})) {
      info(op === 'preview' ? '正在检查 IK、关节边界与碰撞' : '目标已提交，等待预检');
    }
  } catch (error) {
    info(error.message);
  }
}

function jog(axis, sign) {
  const arm = activeSide(), pose = [0, 0, 0, 0, 0, 0, 1];
  if (axis.length === 1) {
    pose['xyz'.indexOf(axis)] = sign * parseFloat($('#mm').value) / 1000;
  } else {
    const delta = sign * parseFloat($('#deg').value);
    pose.splice(3, 4, ...euler(Array.from('xyz', letter => letter === axis[1] ? delta : 0)));
  }
  return send({op:'move', arm, frame:$('#frame').value, relative:true, part:'all', motion:'MoveL',
    speed:+$('#speed').value, poses:{[arm]:pose}});
}

function endJog() {
  clearInterval(jogTimer);
  jogTimer = null;
  if (repeatJog && owner) send({op:'stop'});
  repeatJog = false;
}

for (const button of $$('.jogs button')) {
  const [axis, sign] = button.dataset.jog.split(',');
  button.onpointerdown = event => {
    if (event.button !== 0) return;
    endJog();
    if (!jog(axis, +sign)) return;
    jogTimer = setInterval(() => {
      repeatJog = true;
      jog(axis, +sign);
    }, 230);
  };
  button.onpointerleave = button.onlostpointercapture = endJog;
  button.onclick = event => { if (event.detail === 0) jog(axis, +sign); };
}
window.addEventListener('pointerup', endJog);
window.addEventListener('pointercancel', endJog);
window.addEventListener('blur', endJog);
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    endJog();
    send({op:'estop'});
    return;
  }
  if (event.target.closest('input, select, textarea, [contenteditable]') || event.altKey || event.ctrlKey || event.metaKey) return;
  const step = {a:['x',-1], d:['x',1], s:['y',-1], w:['y',1], q:['z',-1], e:['z',1]}[event.key.toLowerCase()];
  if (step && !event.repeat && owner) jog(...step);
});

function selectButton(button, selected) {
  button.classList.toggle('selected', selected);
  button.setAttribute('aria-pressed', String(selected));
}

function setView(model) {
  if (model && !view) {
    try {
      view = create($('#viewport'), (pose, finished) => {
        const arm = activeSide();
        if (owner) send({op:'drag', arm, frame:'world', relative:false, part:'all', motion:'MoveL',
          speed:+$('#speed').value, elbow:+$('#elbow').value, poses:{[arm]:pose}, finished});
      });
    } catch (error) {
      info('无法开启 3D 视图：' + error.message);
      return;
    }
  }
  modelVisible = model;
  selectButton($('#live'), !model);
  selectButton($('#model'), model);
  $('#viewport').hidden = $('#tools').hidden = !model;
  showImage($('#overview'), $('#overview').dataset.loaded === 'true');
  if (model) {
    view.reset();
    updateView();
  }
}

$('#fields').oninput = event => poseEdits.add(event.target.id);
$$('.bodyangle').forEach(input => input.oninput = () => bodyEdits.add(input));
$('#claim').onclick = () => send({op:'claim'});
$('#stop').onclick = () => send({op:'stop'});
$('#estop').onclick = () => send({op:'estop'});
$('#unlock').onclick = () => send({op:'unlock'});
$('#arm').onchange = $('#frame').onchange = () => { shown(true); updateView(); };
$('#orient').onchange = build;
$('#actual').onclick = () => shown(true);
$('#speed').oninput = event => $('#rate').textContent = event.target.value + '%';
exportMatrixButton.onclick = exportTcpMatrices;
$('#move').onclick = () => command('move');
$('#preview').onclick = () => command('preview');

tcpSelect.onchange = () => {
  const key = tcpSelect.value;
  customDraft = key === 'custom' && state?.tcp !== 'custom';
  showTcpOptions();
  if (key !== 'custom') {
    delete $('#custom').dataset.edited;
    if (send({op:'tcp', key})) poseEdits.clear();
  }
};
tcpSelect.closest('.control-section').addEventListener('focusout', event => {
  if (!customDraft || event.relatedTarget === tcpSelect || $('#customRow').contains(event.relatedTarget)) return;
  customDraft = false;
  delete $('#custom').dataset.edited;
  if (state) syncTcp(state);
});
$('#custom').oninput = () => $('#custom').dataset.edited = 'true';
$('#offset').onclick = () => {
  const raw = $('#custom').value.split(',');
  const values = raw.map(Number);
  if (raw.length !== 3 || raw.some(value => !value.trim()) || values.some(value => !Number.isFinite(value))) {
    info('请输入 x,y,z 三个偏移值');
    return;
  }
  if (send({op:'tcp', key:'custom', offset:values.map(value => value / 1000)})) {
    customDraft = false;
    delete $('#custom').dataset.edited;
    poseEdits.clear();
  }
};
$('#grip').oninput = event => $('#pct').textContent = event.target.value + '%';
$('#applyGrip').onclick = () => send({op:'grip', arm:$('#arm').value, percent:+$('#grip').value, speed:+$('#speed').value});

$('#gizmo').onchange = updateView;
$('#focus').onclick = () => view?.focus();
$('#resetView').onclick = () => view?.reset();
$('#live').onclick = () => setView(false);
$('#model').onclick = () => setView(true);
$('#reload').onclick = () => send({op:'scene', scene:$('#scene').value, physics:$('#physics').value});
$('#home').onclick = () => send({op:'home', speed:+$('#speed').value});
$('#box').onclick = () => send({op:'resetBox'});
$('#bodyRead').onclick = () => drawBody(state, true);
$('#bodyApply').onclick = () => {
  if (!state?.ready) return info('等待仿真关节反馈');
  const inputs = $$('.bodyangle');
  if (inputs.some(input => !input.value || !Number.isFinite(input.valueAsNumber))) return info('请输入五个躯干关节角度');
  if (send({op:'body', angles:inputs.map(input => input.valueAsNumber), speed:+$('#speed').value})) bodyEdits.clear();
};

$('#save').onclick = () => send({op:'teach', kind:'save', name:$('#name').value || '示教点', speed:+$('#speed').value, arm:$('#arm').value});
$('#record').onclick = () => send({op:'teach', kind:recording ? 'finish' : 'record'});
$('#play').onclick = () => send({op:'play', track:false});
$('#track').onclick = () => send({op:'play', track:true});
const tabs = $$('nav button[data-tab]');
for (const button of tabs) {
  button.onclick = () => tabs.forEach(tab => {
    selectButton(tab, tab === button);
    $('#' + tab.dataset.tab).hidden = tab !== button;
  });
}

for (const img of $$('.cameras img')) {
  img.onclick = event => {
    if (!owner) return info('先取得控制权');
    if (!img.naturalWidth) return;
    const box = img.getBoundingClientRect();
    const scale = Math.min(box.width / img.naturalWidth, box.height / img.naturalHeight);
    const width = img.naturalWidth * scale, height = img.naturalHeight * scale;
    const u = (event.clientX - box.left - (box.width - width) / 2) / width;
    const v = (event.clientY - box.top - (box.height - height) / 2) / height;
    if (u < 0 || u >= 1 || v < 0 || v >= 1) return;
    send({op:'pick', camera:img.dataset.camera, seq:+new URL(img.currentSrc).searchParams.get('seq'), u, v, side:activeSide()});
  };
}

if ($('#copylink')) $('#copylink').onclick = () => navigator.clipboard.writeText(location.href).then(() => info('本地地址已复制'));
build();
connect();
setInterval(() => { if (owner && ws?.readyState === WebSocket.OPEN) send({op:'ping'}); }, 400);
