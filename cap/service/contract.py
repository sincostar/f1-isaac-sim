"""Load the real robot's API implementation without starting its ROS backend."""
import os
import hashlib
import subprocess
from pathlib import Path
import sys


def load_workspace(path=None):
    root = Path(path or os.environ.get("F1_CONTROL_WORKSPACE", "/home/test/ros2_ws")).resolve()
    for relative in ("robot_demo/server/app.py", "robot_demo/models/f1.urdf",
                     "robot_demo/models/f1_groups.yaml", "robot_smoke/joint_control_core.py"):
        if not (root / relative).is_file():
            raise RuntimeError(f"控制 API 仓库文件缺失：{root / relative}")
    sys.path.insert(0, str(root))
    return root


def make_settings(root, token, **options):
    from robot_demo.server.settings import Settings

    # Validate the shared options using the real service's own validator. The
    # backend factory is always explicit; 'isaac' can never select a ROS driver.
    settings = Settings(backend="mock", token=token, **options)
    settings.backend = "isaac"
    settings.waist_urdf = str(root / "robot_demo/models/f1.urdf")
    settings.robot_groups = str(root / "robot_demo/models/f1_groups.yaml")
    for key, label in (("head", "头部相机"), ("wrist_a", "右腕相机（A）"),
                       ("wrist_b", "左腕相机（B）")):
        settings.cameras[key]["label"] = label
    return settings


def fingerprint(root):
    """Record the actual shared source, including uncommitted local edits."""
    patterns = ("robot_demo/server/*.py", "robot_demo/static/*", "robot_demo/models/*",
                "robot_demo/config/*.json", "robot_demo/calibration/core.py",
                "robot_demo/calibration/sources.py", "robot_demo/calibration/profiles/f1_head.yaml",
                "robot_smoke/joint_control_core.py", "robot_smoke/waist_kinematics.py")
    files = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    return dict(workspace=str(root), git_revision=result.stdout.strip() or None, files_sha256=files)
