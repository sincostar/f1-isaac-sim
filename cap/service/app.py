"""Use the exact hardware FastAPI application and client with an Isaac adapter."""
from starlette.responses import Response
from starlette.routing import Route

from robot_demo.server.app import create_app as create_control_app, STATIC


def create_app(settings, backend):
    app = create_control_app(settings, backend_factory=lambda _: backend)
    app.title = "F1 Isaac Sim · compatible robot control API"

    async def client_script(request):
        # The original client treats every non-mock backend as hardware. Change
        # only that display label; all network calls and controls stay identical.
        source = (STATIC / "app.js").read_text()
        source = source.replace("config.backend==='mock'?'MOCK 模拟':'ROS 真机'",
            "config.backend==='isaac'?'Isaac Sim 仿真':config.backend==='mock'?'MOCK 模拟':'ROS 真机'")
        return Response(source, media_type="application/javascript")

    app.router.routes.insert(0, Route("/static/app.js", client_script))
    return app
