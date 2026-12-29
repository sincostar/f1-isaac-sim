# F1 / G2 双臂开箱 · 从现场视频到自主策略

**环境视频和测量表 → 可交互的三维工位 → 自主开箱程序**

以 G2 和 F5 纸箱为例，用手机拍下工位，量出关键距离，再用两条提示词指导编程智能体在 Isaac Sim 中复原场景、编写能适应箱位变化的 Python 策略。

[完整操作与提示词](docs/workcell-sop/README.md) · [测量数据样例](docs/workcell-sop/measurements.example.json) · [直接运行已有仿真](docs/simulation.md#启动) · [F1 TCP 实时控制台](docs/tcp-control.md)

## 1 拍摄环境视频

先把机器人、桌子和纸箱摆到采集开始时的状态。确认设备停稳后，用手机同一镜头连续拍摄，移动机位时让相邻画面保留同一个桌角或箱边。

1. **从机器人后方拍全景**，同时拍到两面墙、地面、底盘和桌面。
2. **沿桌边缓慢绕到侧面**，停一下，拍清箱底、桌沿和双臂的相对位置。
3. **补拍高低两个角度**，从上方看箱盖叠放和中央缝，再降低机位拍底盘 A/B。

按[测距图](docs/workcell-sop/measurements.svg)量三组距离。桌子和底盘各自量到两面墙，纸箱量到桌沿。回看视频，确认箱底和底盘测点清晰可见。

## 2 生成三维数字资产

在仓库副本的 `input/` 中放入 `scene.mp4`、按[样例](docs/workcell-sop/measurements.example.json)填写的 `measurements.json` 和已存的 `pose.json`。把下面的提示词交给能看图、写脚本和运行 OpenUSD 的编程智能体。

~~~text
请读取 input/ 中的环境视频、测量表和初始位姿，在仓库副本里复原 G2 开箱工位。
抽取多个视角，用桌长定标，按墙距摆桌和底盘，按桌沿到箱底的距离摆箱。
复用现有 G2 和 F5 模型，保留机器人关节、相机、碰撞体和四片可动箱盖。
交付可加载的 USD、生成脚本、同视角对照图和九项尺寸复核表。
标出遮挡或缺失信息，说明需要补拍或复测的位置。
~~~

[复制完整建模提示词](docs/workcell-sop/README.md#prompt-a)　·　[查看 G2 工位成品](docs/previews/g2_f5.jpg)

## 3 用 RAX 方法完成 Code as Policy

先对照视频和测量表核对工位，在仿真中确认四片箱盖都能独立翻动。再把以下提示词交给能运行 Isaac Sim 的编程智能体。开箱时程序使用头部和双腕相机的实时观测。

~~~text
请按 RAX 的探索流程，在已核验的 G2 仿真工位用双臂打开四片箱盖。
每回合重新定位纸箱。分步试做，记录箱盖能否随夹爪抬起、松手后是否回弹。
确认成功后，把判断、动作和结果复查写成 Python 策略，保留原安全检查。
冻结代码后在新箱位独立彩排，再用未参与调试的箱位评测，全程不人工介入。
交付策略、复现命令、各回合结果和失败回放。
~~~

仓库已有[可运行的 G2 策略](cap/robot/policy.py)。这里借用 [RAX 论文](https://arxiv.org/abs/2610.22496v1)的探索与验证方法，原生 RAX 还需接入 G2 仿真后端。

[复制完整开箱提示词及原生 RAX 任务示例](docs/workcell-sop/README.md#prompt-b)　·　[查看复位、试采与验收细则](docs/workcell-sop/reference.md)

---

[F5、F4、F2S 纸箱资产](asset/carton/README.md) · [资产与相机](asset/README.md) · [F1 / G2 预览与启动](docs/simulation.md) · [Ubuntu](docs/ubuntu.md) · [F1 控制 API](docs/control-api.md) · [实验复现](docs/experiments.md)

## F1 / G2 动态场景实验台

运行 `python monitor.py`（默认监听 `http://127.0.0.1:8765/`），即可在浏览器中直接编辑开箱场景并触发实时仿真推理与回放：

[![F1 / G2 动态场景实验台界面](docs/dashboard-studio-ui.png)](docs/dashboard-studio-ui.png)

- **全参数可编辑**：支持切换机器人（`F1` / `G2`）、相机配置（`calibrated_real` 实机标定相机 / `nominal` 标称相机）、手摇升降桌（`605 mm` / `722 mm` / 标准桌）、固定与自由箱体、标准箱（F5 / F4 / F2S）或任意自定义长宽高/偏航角/偏移、7 种外观纹理、4 种接触复杂度、3 种箱内填充、5 种光照与实测传感器噪声，并提供可折叠高级物理/几何参数区及可选 Isaac Sim GUI 窗口开关。
- **一键动态推理与实时回放**：支持从任意历史回放一键载入参数、按参数哈希自动构建并缓存自定义纸箱 USD（`custom/ui_cache/`）、单 GPU 互斥任务管理与中途安全停止，运行期间实时刷新全景与三路机载 RGB / 深度画面及四盖角度状态；同时支持安全删除临时回放（自动保护测试引用项与运行中任务）。

## F1 TCP 实时仿真控制台

在 Isaac Sim 中启动 `python.bat -m cap.tcp --gui`，通过 `http://127.0.0.1:8012/` 查看双臂状态并控制 TCP。页面分为 TCP 实时控制、示教与回放、系统状态三个标签。实时控制支持 MoveL / MoveJ、IK 预览、3D 手柄拖动、RGB-D 深度选点、十二向平移与旋转点动和夹爪操作。系统状态页可读取和调整 B1–B5 躯干关节。

TCP 控制点可选“腕部相机 (光心)”，使用相机光心的位置和光学坐标系的姿态（SE(3)）。可将当前实测 TCP 同时导出为 World 和 Base 坐标系中的 4×4 JSON 矩阵。执行控制命令前需先取得控制租约，运动会经过 IK、关节限位和工位碰撞检查，并以 PhysX 实测反馈确认到位。

动态开箱实验台（`http://127.0.0.1:8765/`）与 TCP 控制台（`http://127.0.0.1:8012/`）互有导航入口，启动方法、交互说明和 2F 三维拖动验收清单见 [TCP 控制台使用说明](docs/tcp-control.md)。
