# F1 仿真 / 真机共用控制 API

本服务将 Isaac Sim 中的 F1 接到 `/home/test/ros2_ws/robot_demo` 已有的 FastAPI
接口。直接复用该仓库的路由、Pydantic 请求模型、控制租约、异步任务、WebSocket、
网页和 FK/IK 规划器，替换的是执行后端和图像来源。

## 启动

在仓库根目录执行：

```bash
bash tools/run_f1_api.sh --gui
```

打开 `http://127.0.0.1:8010/`。首次登录所需密钥保存在
`runs/isaac-api/token`，该文件以 0600 权限创建，不提交 Git。不使用真机服务的密钥。
网页的接管、心跳、分区点动、夹爪、准备位、末端控制、抬升及停止操作保持原有协议。
网页只在响应中修正后端显示文字为 `Isaac Sim 仿真`，没有修改真机仓库的网页源文件。

服务持续运行，不自动执行开箱策略，也不会因完成一个动作就退出。启动和登录都不
接管控制、不虚拟上电。`Ctrl+C` 或关闭 Isaac Sim 窗口会结束服务。

参数示例：

```bash
# 无窗口；视觉依然由 GPU 实际渲染
bash tools/run_f1_api.sh

# 指定安装、控制仓库与监听端口
ISAAC_SIM_ROOT=/home/test/isaacsim-6.0.1 \
F1_CONTROL_WORKSPACE=/home/test/ros2_ws \
  bash tools/run_f1_api.sh --gui --port 8010

# 自由纸箱；仍由网页控制，不运行自动开箱策略
bash tools/run_f1_api.sh --gui --carton-physics free

# 空工作区，验证大幅准备位或抬升动作
bash tools/run_f1_api.sh --gui --empty-workspace
```

默认保留开箱工位的纸箱、桌面及其碰撞。`--empty-workspace` 只在场景会话层隐藏
纸箱与桌面并关闭二者碰撞，适合验证自由空间的整臂轨迹；地面、机器人和相机保留。
准备位规划器沿用真机接口，当前不做环境碰撞规划。默认工位中的大幅准备位动作可能
被桌面或纸箱阻挡，此时实际反馈无法到位，任务会失败并停止，而不会回传虚假成功。

服务使用单进程、一个控制所有者。不要加 Uvicorn 多 worker 或 reload。
默认端口 8010 与本机真机 SSH 转发端口 8000/8001 分离；服务从不实例化 ROS 后端。

## 依赖与源码边界

本机 Isaac Sim 6.0.1 的 Python 已带 FastAPI、Uvicorn、PyYAML、Pydantic、OpenCV、
NumPy 和 SciPy，无需为本服务升级 Isaac Sim 自带的科学计算或 CUDA 包。
依赖声明见 `cap/service/requirements.txt`。普通 Python 客户端依赖见
`cap/service/requirements-client.txt`；本机也可使用控制仓库的 `.venv-robot-demo`。

`F1_CONTROL_WORKSPACE` 指向完整的真机控制仓库，默认 `/home/test/ros2_ws`。
这是显式运行依赖，不复制一份容易分叉的 API。源码目录需包含 `robot_demo/server`、
`robot_demo/static`、`robot_demo/calibration`、`robot_demo/models`、`robot_demo/config`
以及 `robot_smoke`。共享实现的末端与准备位报告仍写入控制仓库的
`robot_demo/artifacts`；源码不修改。仿真服务自己的日志、密钥和校验记录放在 `runs/`。

当前联调的控制仓库提交为 `8eab7ffb80b357d23d9e3c5ede6504757781b39d`。该仓库更新后
应重新运行协议及集成测试；这里没有固定或切换它的 Git 分支。
该工作区还有本地未提交改动。每次启动记录实际复用文件的 SHA-256 到
`runs/isaac-api/contract.json`，因此复现应以该记录为准，不能仅根据 Git 提交号判断。

## 接口与单位

完整接口在 `/docs` 与 `/openapi.json`。协议测试逐项比较本服务与共享实现的
OpenAPI paths 和 components，避免“URL 相同、参数不同”的情况。

| 功能 | 接口 |
| --- | --- |
| 登录与能力 | `POST /api/session`、`GET /api/config` |
| 状态 | `GET /api/state`、`WS /ws/state` |
| 控制权 | `POST/DELETE /api/control/lease`、`POST /api/control/heartbeat` |
| 分区与停止 | `/api/control/prepare-arms`、`power-on`、`power-off`、`jog`、`stop` |
| 夹爪 | `POST /api/control/gripper` |
| 末端 | `/api/endpoint/state`、`preview`、`last-report`、`POST /api/control/endpoint` |
| 准备位 | `/api/arm-reset/preset`、`preview`、`last-report`、`POST /api/control/arm-reset` |
| 抬升 | `/api/waist/preview`、`last-report`、`POST /api/control/lift` |
| 图像和选点 | `/api/cameras/{camera}/snapshot.jpg`、`stream.mjpg`、`/api/perception/head/frame`、`point` |
| 任务与日志 | `GET /api/jobs/{job_id}`、`GET /api/logs` |

API 角度使用度，末端 XYZ / TCP 偏移使用毫米，参考系为 `base_link`，四元数顺序
`xyzw`。分区 `l/r/b/h` 分别为 7/7/5/3 轴，轴号从 1 开始；关节名称遵循真机反馈的
`left_1`、`right_1`、`body_1`、`head_1` 形式。夹爪 `gl/gr` 的 opening 是 0～100%，
映射到左右各自的实际机械行程，不把百分比直接当成毫米或弧度。

相机 `wrist_a` 对应右腕，`wrist_b` 对应左腕；另有 `head` 和 `head_depth`。
JPEG/MJPEG 来自实际 Replicator 渲染。选点使用该快照的实际 optical-Z 深度和同一
物理步的关节/相机位姿。USD 的 Y-up/-Z-forward 相机坐标转换为 ROS 光学坐标，
并处理像素中心差异。头部 J3 反馈符号遵循真机仓库的标定配置。

状态中的 `simulation` 是附加诊断字段：包含物理步、仿真时间、PhysX 法兰变换、
工作区类型、纸箱本体接触以及安装变换。策略通常无需读取它；它可用于检查反馈
确实来自物理引擎，而非命令目标或 mock。

## 实现与模型对齐

ASGI 线程只读缓存、提交命令，不调用 Isaac Sim。主线程独占 USD、PhysX、渲染
和关节驱动；命令完成以实测关节收敛为准。停止和租约失效会取消动作并保持当前
关节位置。虚拟“下电”撤销命令权限，位置驱动继续保持以模拟制动；它不模拟真实
断电后的制动器、扭矩释放或倒落。

服务模式取消自动开箱后端对头部和躯干的逐步位置钳制，改用隐式位置驱动。驱动
刚度下限为 50000、阻尼下限为 1000，仅作用于此服务的运行实例；它们不是实机
电机辨识结果。动作按 URDF 速度和 speed_scale 进行平滑插值。

发布的 USD 与控制仓库 URDF 的手臂安装间距存在差异：`left_fixed/right_fixed` 的
局部 Y 分别为 ±93 mm 和 ±49.5 mm。服务在 PhysX 初始化前，从共享 URDF 读取
安装变换，在 USD 会话层移动各自完整手臂装配并更新固定关节。发布资产不保存修改，
原有 `run_cap.py` 工况也不使用这项变换。

服务启动时验证左右臂 URDF FK 与 PhysX 法兰反馈是否在 1 mm / 0.1° 内一致，
运行时末端到位也使用 PhysX 位姿复核。不一致时拒绝启动或执行，不通过修改回读值
隐藏差异。`runs/isaac-api/kinematics.json` 保存各链节对照。

## 策略客户端

`cap.service.client.F1Client` 只依赖 HTTP，不依赖 Isaac Sim 或 ROS。构造和读取状态
不接管控制；动作必须在显式控制上下文中执行，上下文负责续约与释放。

```python
from pathlib import Path
from cap.service.client import F1Client

token = Path("runs/isaac-api/token").read_text().strip()
with F1Client("http://127.0.0.1:8010", token) as robot:
    print(robot.state()["parts"]["l"]["degrees"])
    with robot.control("my-strategy"):
        robot.jog("l", axis=1, delta_deg=1.0, speed_scale=0.01)
        plan = robot.preview_endpoint("l", [0.0, 0.0, 2.0])
        report = robot.execute_endpoint(plan)
```

连接真机时使用真机服务的 URL 与密钥，客户端代码和请求结构一致。原有仿真策略
`CheckedRobotActions` 使用米、弧度和 ticks，不能直接把这些数值传给 HTTP；本次
提供的是共用 HTTP 控制面，未自动将整套开箱策略改成远程执行。

## 验证

本机普通 Python 测试环境：

```bash
/home/test/ros2_ws/.venv-robot-demo/bin/python -m pytest tests/test_control_api.py -q

# 服务运行后验证真实物理反馈、图像、点动、夹爪、末端与停止等
/home/test/ros2_ws/.venv-robot-demo/bin/python tools/verify_f1_api.py

# 空工作区服务：另外执行双臂准备位和抬升等大幅路径
/home/test/ros2_ws/.venv-robot-demo/bin/python tools/verify_f1_api.py --full

# Playwright 浏览器验证原控制网页
/home/test/ros2_ws/.venv-robot-demo/bin/python tools/verify_f1_api_browser.py
```

集成验证脚本会先检查 `backend=isaac`，拒绝对 ROS 真机或 mock 服务执行动作。
结果保存在 `runs/isaac-api/verification.json`，网页截图在
`runs/isaac-api/control-page.png`。测试会移动仿真机器人，并最终释放控制。

2026-12-23 在本机 Ubuntu 22.04.4、Isaac Sim 6.0.1、RTX 4070 Ti SUPER 上验证：
协议/命令通道单元测试 6 项通过。开箱工位中已验证状态、四分区点动、夹爪、图像、
选点和末端执行。空工作区扩展验证记录在 `verification-full.json`：双臂准备位
70 段全部实际到位，抬升 1 cm 的实测结果约 0.99996 cm，另通过动作中止、失去
心跳后的租约清理和头部 J3 符号/相机变换验证。空工作区结果不代表默认工位的
大幅路径无碰撞。

默认开箱工位的最终浏览器验证也已通过：原网页登录、22 轴与四路实际图像、头部
J3 点动、末端规划/执行和控制释放均正常，无浏览器脚本错误。该次 2 mm 末端动作
的网页实测反馈误差约 0.023 mm / 0.006°。这是本机仿真验证结果，不代表实机精度。
