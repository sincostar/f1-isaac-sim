"""Launch with Isaac Sim python.bat -m cap.tcp"""
import argparse
import socket
import threading
import traceback

import monitor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gui',action='store_true')
    parser.add_argument('--port',type=int,default=8012)
    parser.add_argument('--host', default='127.0.0.1', help='TCP hub bind address (unauthenticated)')
    parser.add_argument('--monitor-port',type=int,default=8765)
    monitor.add_access_options(parser, '--monitor-host')
    parser.add_argument('--camera-hz',type=float,default=10)
    parser.add_argument('--test-seconds',type=float,default=0)
    args = parser.parse_args()
    access = monitor.access_options(args, args.monitor_host)
    if args.remote:
        args.host = '127.0.0.1'
    if args.host.lower() not in monitor.LOCAL_HOSTS:
        print('WARNING: direct TCP hub access has no token authentication!', flush=True)
    with socket.socket(socket.AF_INET6 if ':' in args.host else socket.AF_INET) as probe:
        probe.bind((args.host, args.port))
        args.port = probe.getsockname()[1]
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=not args.gui,width=1200,height=800,multi_gpu=False))
    console = None
    gateway = None
    status = 0
    try:
        from .web import Hub
        from .server import Console
        try:
            gateway = monitor.create_server(port=args.monitor_port, tcp_port=args.port, **access)
        except OSError:
            if access['auth_enabled'] or access['host'] not in monitor.LOCAL_HOSTS:
                raise
            print('Monitor port in use, retaining existing monitor',flush=True)
        else:
            args.monitor_port = gateway.server_port
            threading.Thread(target=gateway.serve_forever,daemon=True).start()
            monitor.print_access(gateway)
        hub = Hub(args.port, args.monitor_port, host=args.host)
        threading.Thread(target=hub.run,daemon=True).start()
        console = Console(app,hub,args)
        console.run()
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc()
        status = 1
    finally:
        if gateway:
            gateway.shutdown()
            gateway.server_close()
            monitor.Monitor.jobs.stop()
        if console:
            console.display.close()
            console.env.close()
        app.close(exit_code=status)


if __name__=='__main__':
    main()
