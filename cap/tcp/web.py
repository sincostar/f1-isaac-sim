"""One controlling WebSocket. A disconnect invalidates queued commands immediately."""
import asyncio
import json
from pathlib import Path
import queue
import threading
import time

from aiohttp import web

HERE = Path(__file__).parent
DATA = HERE.parents[1]/'runs/tcp'


class Hub:
    def __init__(self, port, monitor, host='127.0.0.1'):
        self.host = host
        self.port = port
        self.monitor = monitor
        self.commands = queue.Queue(8)
        self.state = {'phase':'正在加载仿真'}
        self.generation = 0
        self.stop = threading.Event()
        self.estop = False
        self.owner = None
        self.frames = {}
        self.images = {}
        self.mesh = b''
        self.seq = 0
        self.last = 0
        self.lock = threading.RLock()

    def cancel(self, emergency=False):
        with self.lock:
            self.generation += 1
            self.estop |= emergency
            self.stop.set()

    async def socket(self, request):
        if self.host.lower() in ('127.0.0.1', 'localhost', '::1') and request.host not in (
            f'127.0.0.1:{self.port}', f'localhost:{self.port}'
        ):
            raise web.HTTPForbidden()
        if request.headers.get('Origin') not in (None, 'http://'+request.host, 'https://'+request.host):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=8192,heartbeat=4)
        await ws.prepare(request)

        async def send():
            while not ws.closed:
                if self.owner is ws and time.monotonic()-self.last>1.5:
                    self.owner = None
                    self.cancel()
                await ws.send_json(dict(self.state,owner=self.owner is ws,available=self.owner is None,
                                        estop=self.estop,seq=self.seq,monitor=self.monitor))
                await asyncio.sleep(.04)
        sender = asyncio.create_task(send())
        try:
            async for msg in ws:
                if msg.type != web.WSMsgType.TEXT:
                    break
                try:
                    cmd = json.loads(msg.data)
                    op = cmd['op']
                    if op=='estop':
                        self.cancel(True)
                    elif op=='claim' and self.owner is None:
                        self.owner = ws
                        self.last = time.monotonic()
                    elif self.owner is ws:
                        self.last = time.monotonic()
                        if op in ('stop','release'):
                            self.cancel()
                            if op=='release':
                                self.owner = None
                        elif op!='ping':
                            self.commands.put_nowait((self.generation,cmd))
                    elif op!='ping':
                        await ws.send_json({'notice':'请先取得控制权'})
                except queue.Full:
                    await ws.send_json({'notice':'控制队列繁忙'})
                except (KeyError,ValueError,TypeError):
                    await ws.send_json({'notice':'无效指令'})
        finally:
            sender.cancel()
            if self.owner is ws:
                self.owner = None
                self.cancel()
        return ws

    async def file(self,request):
        name = request.match_info.get('name','index.html')
        if name=='mesh':
            return web.Response(body=self.mesh)
        image = name[:-4] if name.endswith('.jpg') else None
        if image in self.frames:
            frames = self.images.get(request.query.get('seq',str(self.seq)))
            if not frames:
                raise web.HTTPGone()
            return web.Response(body=frames[image],content_type='image/jpeg',headers={'Cache-Control':'no-store'})
        if name in ('teach.json','teach.csv','teach.npz'):
            return web.FileResponse(DATA/name,headers={'Cache-Control':'no-store'})
        if name not in ('index.html','app.js','style.css','view.js'):
            raise web.HTTPNotFound()
        return web.FileResponse(HERE/name,headers={'Cache-Control':'no-store'})

    def application(self):
        app = web.Application()
        app.router.add_get('/ws',self.socket)
        app.router.add_static('/vendor',HERE/'vendor')
        app.router.add_get('/',self.file)
        app.router.add_get('/{name}',self.file)
        return app

    def run(self):
        web.run_app(self.application(),host=self.host,port=self.port,handle_signals=False,
                    access_log=None,loop=asyncio.new_event_loop())
