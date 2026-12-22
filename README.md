# F1 / G2 双臂开箱仿真

在 NVIDIA Isaac Sim 6.2.0 中复现 F1、G2 双臂开箱工位。仓库包含两个可直接加载的 USD 场景、F5/F4/F2S 纸箱、纹理和标定、固定版本的控制策略、RGB-D 纸箱分割模型和本地实验台。

## 启动

准备支持 RTX 的 NVIDIA GPU 和 Isaac Sim 6.2.0。用 Isaac Sim 随附的 Python 运行仿真。以下命令在克隆后的仓库根目录、Windows PowerShell 中执行。将路径换成你的安装位置。

```powershell
$sim = 'C:\path\to\isaac-sim-6.2.0\python.bat'
& $sim .\run_cap.py --help
```

| 工况 | 场景 | 策略 |
| --- | --- | --- |
| F1 固定纸箱 | [F1 工位](env/unboxing_workcell_f1_isaac.usd) | [标准视觉策略](cap/robot/policy_f1.py)，用三路 RGB-D 和关节反馈定位、抬盖与复查 |
| F1 可移动纸箱 | 同一 F1 工位 | [稳定策略](cap/robot/policy_f1_free.py)，测量纸箱运动并在移动坐标系中更新动作 |
| G2 | [G2 工位](env/unboxing_workcell_g2_isaac.usd) | [G2 策略](cap/robot/policy.py)，支持场景几何基线及 RGB-D 试探模式 |

下面三条命令分别运行 F1 固定、F1 自由、G2 视觉试探工况。`--policy` 加载固定参数。省略 `--camera-hz 0` 可录制回放，添加 `--gui` 可打开仿真窗口。

```powershell
& $sim .\run_cap.py --robot f1 --f1-policy standard --carton-physics fixed --carton rebound --attempts --policy .\policies\f1.json --episodes 1 --camera-hz 0 --no-ros-env
& $sim .\run_cap.py --robot f1 --f1-policy stabilized --carton-physics free --carton rebound --attempts --policy .\policies\f1.json --episodes 1 --camera-hz 0 --no-ros-env
& $sim .\run_cap.py --robot g2 --carton rebound --attempts --policy .\policies\g2.json --episodes 1 --camera-hz 0 --no-ros-env
```

`rebound`、`f4_rebound`、`f2s_rebound` 分别是三种分段回弹纸箱，供视觉试探使用。G2 省略 `--attempts` 可运行几何基线。命令默认使用 `--mode eval` 和 `--seed 7`。进程退出码正常表示批次结束，每回合是否达标请查看 `runs/<运行编号>/live.json` 中的 `history[].success`。

### 查看进度与回放

另开一个终端，用 Python 3.8 或更新版本启动本地监控，然后打开 [实验台](http://127.0.0.1:8765)。

```powershell
python .\monitor.py
```

运行时显示动作阶段、箱盖状态和回合结果。录制开启时可查看全景与三路机载视角。默认每仿真秒录制 5 组画面。输出保存在 `runs/`，受 Git 忽略。

## 固化策略与验证

- [策略参数](policies/) 固定默认的躯干复位角 `lean`（度）和外盖切入偏移 `depth`（米）。策略动作由 Python 控制器生成。[ONNX 文件](cap/robot/models/carton_seg.onnx) 是纸箱分割权重，运行不需要模型服务。
- [策略与场景清单](policies/SHA256SUMS) 固定三套控制器、共用代码、参数、模型、场景和运行资产的 SHA-256。克隆后可用 `python tools/verify_snapshot.py` 校验。
- [实验与复现说明](docs/experiments.md) 包含参数搜索、指定箱体位置、验收读数和测试命令。
- [资产索引](asset/README.md) 列出工位和箱型入口。

## 发布范围

本仓库随附仿真运行资产。Isaac Sim 本体需按 NVIDIA 的分发条件另行安装。厂商 CAD/URDF 源资料、真机 ROS 2 部署包、历史回放、备份及 RAX 源码未纳入发布。仿真结果不构成实机部署验收。

实现参考 [RAX 原生仿真分支的固定提交](https://github.com/robot-agent-exploration/rax/tree/16e75db0d0258a4870935d0c4b2402ab618db11d) 的控制器与后端分离结构。
