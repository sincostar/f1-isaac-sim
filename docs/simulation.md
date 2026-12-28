# F1 / G2 仿真资产与启动说明

[回到项目首页](../README.md) · [从环境视频到开箱策略](workcell-sop/README.md)

在 NVIDIA Isaac Sim 6.2.0 中复现 F1、G2 双臂开箱工位。仓库包含两个可直接加载的 USD 场景、F5/F4/F2S 纸箱、纹理和标定、固定版本的控制策略、RGB-D 纸箱分割模型和本地实验台。

## 三维资产与工位预览

以下图片从仓库的 USD 场景渲染。点击图片查看高清图，点击型号打开对应资产。纸箱采用相同的取景比例，尺寸按长 × 宽 × 高标注。

[纸箱贴图、接触形状与填充物](../asset/carton/README.md) · [运行与校验](../asset/carton/README.md#运行与校验)

| [F5](../asset/carton_rebound/carton.usda) | [F4](../asset/carton_f4_rebound/carton.usda) | [F2S](../asset/carton_f2s_rebound/carton.usda) |
| :---: | :---: | :---: |
| [![F5 纸箱](previews/f5.jpg)](previews/f5.jpg) | [![F4 纸箱](previews/f4.jpg)](previews/f4.jpg) | [![F2S 纸箱](previews/f2s.jpg)](previews/f2s.jpg) |
| 400 × 300 × 300 mm | 400 × 300 × 200 mm | 200 × 200 × 150 mm |
| `f5_rebound` | `f4_rebound` | `f2s_rebound` |

| [F1 机器人](../asset/f1/f1.usd) | [G2 机器人](../asset/g2/g2.usd) |
| :---: | :---: |
| [![F1 双臂机器人](previews/f1.jpg)](previews/f1.jpg) | [![G2 双臂机器人](previews/g2.jpg)](previews/g2.jpg) |

### 手摇升降桌

[605 mm](../asset/table/table.usd) · [722 mm](../asset/table/table_722mm.usd) · [900 mm](../asset/table/table_900mm.usd) · [导入说明](../asset/table/README.md)

升降桌可单独引用。以下 F1 和 G2 工位仍使用原工作台。

| [605 mm · 默认高度](../asset/table/table.usd) | [722 mm · 工位等高](../asset/table/table_722mm.usd) | [900 mm · 高位](../asset/table/table_900mm.usd) |
| :---: | :---: | :---: |
| [![605 mm 手摇升降桌 Isaac Sim 渲染预览](../asset/table/previews/table_605mm.png)](../asset/table/table.usd) | [![722 mm 手摇升降桌 Isaac Sim 渲染预览](../asset/table/previews/table_722mm.png)](../asset/table/table_722mm.usd) | [![900 mm 手摇升降桌 Isaac Sim 渲染预览](../asset/table/previews/table_900mm.png)](../asset/table/table_900mm.usd) |
| 1200 × 600 mm 桌面 | 1200 × 600 mm 桌面 | 1200 × 600 mm 桌面 |

### 双臂开箱工位

在 [F1 工位](../env/unboxing_workcell_f1_isaac.usd) 或 [G2 工位](../env/unboxing_workcell_g2_isaac.usd) 的 `Box` 节点切换 `cartonModel`，即可复现下列组合。两个工位均默认选用 `f5_rebound`。

| F5 | F4 | F2S |
| :---: | :---: | :---: |
| [![F1 与 F5 纸箱工位](previews/f1_f5.jpg)](previews/f1_f5.jpg) | [![F1 与 F4 纸箱工位](previews/f1_f4.jpg)](previews/f1_f4.jpg) | [![F1 与 F2S 纸箱工位](previews/f1_f2s.jpg)](previews/f1_f2s.jpg) |
| F1 × F5 | F1 × F4 | F1 × F2S |
| [![G2 与 F5 纸箱工位](previews/g2_f5.jpg)](previews/g2_f5.jpg) | [![G2 与 F4 纸箱工位](previews/g2_f4.jpg)](previews/g2_f4.jpg) | [![G2 与 F2S 纸箱工位](previews/g2_f2s.jpg)](previews/g2_f2s.jpg) |
| G2 × F5 | G2 × F4 | G2 × F2S |

[预览图生成方法](experiments.md#渲染预览图) · [资产与相机索引](../asset/README.md)

## 启动

准备支持 RTX 的 NVIDIA GPU 和 Isaac Sim 6.2.0。用 Isaac Sim 随附的 Python 运行仿真。以下命令在克隆后的仓库根目录、Windows PowerShell 中执行。将路径换成你的安装位置。

```powershell
$sim = 'C:\path\to\isaac-sim-6.2.0\python.bat'
& $sim .\run_cap.py --help
```

| 工况 | 场景 | 策略 |
| --- | --- | --- |
| F1 固定纸箱 | [F1 工位](../env/unboxing_workcell_f1_isaac.usd) | [标准视觉策略](../cap/robot/policy_f1.py)，用三路 RGB-D 和关节反馈定位、抬盖与复查 |
| F1 可移动纸箱 | 同一 F1 工位 | [稳定策略](../cap/robot/policy_f1_free.py)，测量纸箱运动并在移动坐标系中更新动作 |
| G2 | [G2 工位](../env/unboxing_workcell_g2_isaac.usd) | [G2 策略](../cap/robot/policy.py)，支持场景几何基线及 RGB-D 试探模式 |

下面三条命令分别运行 F1 固定、F1 自由、G2 视觉试探工况。`--policy` 加载固定参数。省略 `--camera-hz 0` 可录制回放，添加 `--gui` 可打开仿真窗口。

```powershell
& $sim .\run_cap.py --robot f1 --f1-policy standard --carton-physics fixed --carton f5_rebound --attempts --policy .\policies\f1.json --episodes 1 --camera-hz 0 --no-ros-env
& $sim .\run_cap.py --robot f1 --f1-policy stabilized --carton-physics free --carton f5_rebound --attempts --policy .\policies\f1.json --episodes 1 --camera-hz 0 --no-ros-env
& $sim .\run_cap.py --robot g2 --carton f5_rebound --attempts --policy .\policies\g2.json --episodes 1 --camera-hz 0 --no-ros-env
```

`f5_rebound`、`f4_rebound`、`f2s_rebound` 分别是三种分段回弹纸箱，供视觉试探使用。G2 省略 `--attempts` 可运行几何基线。命令默认使用 `--mode eval` 和 `--seed 7`。进程退出码正常表示批次结束，每回合是否达标请查看 `runs/<运行编号>/live.json` 中的 `history[].success`。

Ubuntu 本地启动可使用 `bash tools/run_f1_ubuntu.sh --gui`。脚本默认读取仓库同级的 `isaacsim-6.0.1/` 安装；其他位置通过 `ISAAC_SIM_ROOT` 指定。脚本仅为本次进程清理继承的 CUDA/Python 环境变量，避免系统 CUDA 库覆盖 Isaac Sim 随附版本。版本差异、依赖检查和回放命令见 [Ubuntu 启动说明](ubuntu.md)。

需要使用真机控制网页交互操作 F1 时，执行 `bash tools/run_f1_api.sh --gui`，打开 `http://127.0.0.1:8010/`。该 FastAPI 服务复用 `/home/test/ros2_ws/robot_demo` 的控制协议与网页，提供 22 轴状态/点动、夹爪、末端规划、准备位、抬升、WebSocket 和 RGB-D 相机接口。它持续运行并等待客户端，不自动执行开箱策略。[服务启动、坐标对齐和策略客户端说明](control-api.md)。

### 查看进度与回放

另开一个终端，用 Python 3.8 或更新版本启动本地监控，然后打开 [实验台](http://127.0.0.1:8765)。

```powershell
python .\monitor.py
```

运行时显示动作阶段、箱盖状态和回合结果。录制开启时可查看全景与三路机载视角。默认每仿真秒录制 5 组画面。输出保存在 `runs/`，受 Git 忽略。

## 固化策略与验证

- [策略参数](../policies/) 固定默认的躯干复位角 `lean`（度）和外盖切入偏移 `depth`（米）。策略动作由 Python 控制器生成。[ONNX 文件](../cap/robot/models/carton_seg.onnx) 是纸箱分割权重，运行不需要模型服务。
- [策略与场景清单](../policies/SHA256SUMS) 固定三套控制器、共用代码、参数、模型、场景和运行资产的 SHA-256。克隆后可用 `python tools/verify_snapshot.py` 校验。
- [实验与复现说明](experiments.md) 包含参数搜索、指定箱体位置、验收读数和测试命令。
- [资产索引](../asset/README.md) 列出工位和箱型入口。

## 发布范围

本仓库随附仿真运行资产。Isaac Sim 本体需按 NVIDIA 的分发条件另行安装。F1 最新 URDF 见 [f1_urdf_latest](../f1_urdf_latest/)。真机 ROS 2 部署包、历史回放及 RAX 源码需另行准备。仿真结果不构成实机部署验收。

实现参考 [RAX 原生仿真分支的固定提交](https://github.com/robot-agent-exploration/rax/tree/16e75db0d0258a4870935d0c4b2402ab618db11d) 的控制器与后端分离结构。
