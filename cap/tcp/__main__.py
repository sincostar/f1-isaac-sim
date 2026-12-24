"""Launch with Isaac Sim python.bat -m cap.tcp"""
import argparse
import socket
import threading
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gui',action='store_true')
    parser.add_argument('--port',type=int,default=8012)
    parser.add_argument('--monitor-port',type=int,default=8765)
    parser.add_argument('--camera-hz',type=float,default=10)
    parser.add_argument('--test-seconds',type=float,default=0)
    args = parser.parse_args()
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',args.port))
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=not args.gui,width=1200,height=800,multi_gpu=False))
    console = None
    status = 0
    try:
        from http.server import ThreadingHTTPServer
        from monitor import Monitor
        from .web import Hub
        from .server import Console
        try:
            monitor = ThreadingHTTPServer(('127.0.0.1',args.monitor_port),Monitor)
            threading.Thread(target=monitor.serve_forever,daemon=True).start()
        except OSError:
            print('Monitor port in use, retaining existing monitor',flush=True)
        hub = Hub(args.port,args.monitor_port)
        threading.Thread(target=hub.run,daemon=True).start()
        console = Console(app,hub,args)
        console.run()
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc()
        status = 1
    finally:
        if console:
            console.display.close()
            console.env.close()
        app.close(exit_code=status)


if __name__=='__main__':
    main()
