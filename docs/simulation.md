# F1 / G2 仿真资产与启动说明

[项目首页](../README.md) · [纸箱选型](#纸箱选型) · [启动](#启动) · [切换纸箱变体](#切换纸箱变体) · [从环境视频到开箱策略](workcell-sop/README.md)

在 NVIDIA Isaac Sim 6.2.0 中复现 F1、G2 双臂开箱工位。仓库包含两个可直接加载的 USD 场景、F5/F4/F2S 纸箱、纹理和标定、固定版本的控制策略、RGB-D 纸箱分割模型和本地实验台。

## 三维资产与工位预览

### 纸箱选型

三种纸箱均采用 6 mm 纸板和四片可动盖板。下图按相同比例展示 `kraft_tape_slit` 外观，尺寸为箱身长 × 宽 × 高。点击图片可放大，点击参数名可查看对应 USD。

| F5 | F4 | F2S |
| :---: | :---: | :---: |
| [![F5 牛皮纸胶带箱](previews/cartons/f5.jpg)](previews/cartons/f5.jpg) | [![F4 牛皮纸胶带箱](previews/cartons/f4.jpg)](previews/cartons/f4.jpg) | [![F2S 牛皮纸胶带箱](previews/cartons/f2s.jpg)](previews/cartons/f2s.jpg) |
| 400 × 300 × 300 mm | 400 × 300 × 200 mm | 200 × 200 × 150 mm |
| 回弹版 [`f5_rebound`](../asset/carton_rebound/carton.usda) | 回弹版 [`f4_rebound`](../asset/carton_f4_rebound/carton.usda) | 回弹版 [`f2s_rebound`](../asset/carton_f2s_rebound/carton.usda) |
| 弹簧版 [`original`](../asset/carton/carton.usd) | 弹簧版 [`f4_original`](../asset/carton_f4/carton.usd) | 弹簧版 [`f2s_original`](../asset/carton_f2s/carton.usd) |

**使用 `--attempts` 时请选择回弹版。** F5 的弹簧版参数保留为 `original`。单独迁移纸箱时，请一并复制对应的 `textures/` 目录和回弹层依赖，详见[纸箱资产与下载说明](../asset/carton/README.md#选箱与下载)。

### 双臂机器人

| [F1 机器人](../asset/f1/f1.usd) | [G2 机器人](../asset/g2/g2.usd) |
| :---: | :---: |
| [![F1 双臂机器人](previews/f1.jpg)](previews/f1.jpg) | [![G2 双臂机器人](previews/g2.jpg)](previews/g2.jpg) |

### 手摇升降桌

[605 mm](../asset/table/table.usd) · [722 mm](../asset/table/table_722mm.usd) · [900 mm](../asset/table/table_900mm.usd) · [导入说明](../asset/table/README.md)

升降桌既可单独引用，也已通过 `worktableModel` 变体集成至 F1 工位（`--table legacy|crank_605|crank_722`，其中 `crank_605` 会基于头部 RGB-D 实测桌面高度自动触发 F1 躯干下探姿态）。G2 工位仍使用原工作台。

| [605 mm · 默认高度](../asset/table/table.usd) | [722 mm · 工位等高](../asset/table/table_722mm.usd) | [900 mm · 高位](../asset/table/table_900mm.usd) |
| :---: | :---: | :---: |
| [![605 mm 手摇升降桌 Isaac Sim 渲染预览](../asset/table/previews/table_605mm.png)](../asset/table/table.usd) | [![722 mm 手摇升降桌 Isaac Sim 渲染预览](../asset/table/previews/table_722mm.png)](../asset/table/table_722mm.usd) | [![900 mm 手摇升降桌 Isaac Sim 渲染预览](../asset/table/previews/table_900mm.png)](../asset/table/table_900mm.usd) |
| 1200 × 600 mm 桌面 | 1200 × 600 mm 桌面 | 1200 × 600 mm 桌面 |

### 双臂开箱工位

在 [F1 工位](../env/unboxing_workcell_f1_isaac.usd) 或 [G2 工位](../env/unboxing_workcell_g2_isaac.usd) 的 `Box` 节点切换 `cartonModel`，即可复现下列组合。两个工位的 USD 默认选用 `f5_rebound`。下图展示默认的无贴图外观 `legacy_plain`。要使用上方的牛皮纸胶带外观，请参见[切换纸箱变体](#切换纸箱变体)。

| F5 | F4 | F2S |
| :---: | :---: | :---: |
| [![F1 与 F5 纸箱工位](previews/f1_f5.jpg)](previews/f1_f5.jpg) | [![F1 与 F4 纸箱工位](previews/f1_f4.jpg)](previews/f1_f4.jpg) | [![F1 与 F2S 纸箱工位](previews/f1_f2s.jpg)](previews/f1_f2s.jpg) |
| F1 × F5 | F1 × F4 | F1 × F2S |
| [![G2 与 F5 纸箱工位](previews/g2_f5.jpg)](previews/g2_f5.jpg) | [![G2 与 F4 纸箱工位](previews/g2_f4.jpg)](previews/g2_f4.jpg) | [![G2 与 F2S 纸箱工位](previews/g2_f2s.jpg)](previews/g2_f2s.jpg) |
| G2 × F5 | G2 × F4 | G2 × F2S |

[机器人与工位预览图生成方法](experiments.md#渲染预览图) · [资产与相机索引](../asset/README.md)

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

G2 省略 `--attempts` 可运行几何基线。命令默认使用 `--mode eval` 和 `--seed 7`。省略 `--carton` 时，运行器优先读取实验台保存的箱型，未保存时使用 `f5_rebound`。复现实验时建议显式指定箱型。

### 切换纸箱变体

先用 `--carton` 选择[纸箱选型表](#纸箱选型)中的型号与铰链，再按需指定外观、接触形状和填充物。在 Isaac Sim 界面中，这四项都位于工位的 `Workcell/Box` 节点。单独打开纸箱时，后三项位于 `/Carton` 根节点。

| 设置 | 命令行参数 | USD 变体集 / 模型 | 默认值 |
| --- | --- | --- | --- |
| 外观 | `--carton-appearance` | `cartonAppearance` | `legacy_plain`，无贴图 |
| 接触形状 | `--carton-contact` | `cartonContact` | `legacy_contact`，平板 |
| 填充物 | `--carton-contents` | `cartonContents` | `empty`，空箱 |
| F1 工位桌 | `--table` | `worktableModel`（仅 F1） | `legacy`；另可选 `crank_605`、`crank_722` |
| F1 相机配置 | `--camera-rig` | `cameraRig`（仅 F1） | `nominal`；另可选 `calibrated_real`（实机标定外参/内参/5 项 Brown 畸变，头部 640×360、双腕 640×480） |
| 光照 | `--lighting` | 会话层灯光 | `legacy`；另可选 `lab_overhead`、`grazing_glare`、`low_light_shadow`、`random` |
| 传感器噪声 | `--sensor-profile` | 后处理 RGB-D 噪声模型 | `none`；另可选 `calibrated_real`、`severe_glare`、`domain_random` |
| 自定义尺寸箱 | `--custom-carton <usd>` | 任意尺寸纸箱（免目录定位） | 关闭；配合 `asset/build_carton_materials.py --custom` 使用 |

**外观** 除默认值外还可选以下六种。预览使用 F5 的 USD 网格、UV 和基础色贴图，便于比较图案。胶带反光和纸面凹凸效果请在仿真中查看。启用 `--visual-stress` 时需保持 `legacy_plain`。

| 干净牛皮纸 | 预切牛皮纸胶带 | 透明胶带 |
| :---: | :---: | :---: |
| [![干净牛皮纸](previews/cartons/kraft_clean.jpg)](previews/cartons/kraft_clean.jpg) | [![预切牛皮纸胶带](previews/cartons/f5.jpg)](previews/cartons/f5.jpg) | [![透明胶带](previews/cartons/clear_tape_glare.jpg)](previews/cartons/clear_tape_glare.jpg) |
| `kraft_clean` | `kraft_tape_slit` | `clear_tape_glare` |
| **密集贴标** | **磨损与积灰** | **贴标、磨损与透明胶带** |
| [![密集贴标](previews/cartons/heavy_stickers.jpg)](previews/cartons/heavy_stickers.jpg) | [![磨损与积灰](previews/cartons/dusty_worn.jpg)](previews/cartons/dusty_worn.jpg) | [![组合外观](previews/cartons/stress_adversarial.jpg)](previews/cartons/stress_adversarial.jpg) |
| `heavy_stickers` | `dusty_worn` | `stress_adversarial` |

- **接触形状** 可改为 `tape_tabs`（胶带卷舌）、`warped_flaps`（翘曲盖板）或 `tabs_and_warp`（两者叠加）。仅改变胶带外观不会增加卷舌碰撞体。
- **填充物** 可改为 `foam_and_wrap`（白色珍珠棉与红色气泡膜）或 `kraft_insert`（内盒与牛皮纸垫）。填充物固定在箱身上。

下面三条示例沿用上文的 `$sim`。第一条在 `crank_605` 升降桌、自由滑动箱体与实机标定三目相机（`calibrated_real`）+ 实测噪声下运行 F1 开箱；第二条让 F1 处理带卷舌和泡棉填充的 F4 贴标箱；第三条让 G2 处理带卷舌、翘曲盖板和内盒的 F2S 磨损箱。

```powershell
& $sim .\run_cap.py --robot f1 --attempts --carton f5_rebound --table crank_605 --carton-physics free `
    --camera-rig calibrated_real --sensor-profile calibrated_real --episodes 1 --camera-hz 5 --no-ros-env

& $sim .\run_cap.py --robot f1 --attempts --carton f4_rebound --policy .\policies\f1.json `
    --carton-appearance heavy_stickers --carton-contact tape_tabs --carton-contents foam_and_wrap `
    --episodes 1 --camera-hz 0 --no-ros-env

& $sim .\run_cap.py --robot g2 --attempts --carton f2s_rebound --policy .\policies\g2.json `
    --carton-appearance dusty_worn --carton-contact tabs_and_warp --carton-contents kraft_insert `
    --episodes 1 --camera-hz 0 --no-ros-env
```

### Ubuntu 与控制接口

Ubuntu 本地启动可使用 `bash tools/run_f1_ubuntu.sh --gui`。脚本默认读取仓库同级的 `isaacsim-6.0.1/` 安装；其他位置通过 `ISAAC_SIM_ROOT` 指定。脚本仅为本次进程清理继承的 CUDA/Python 环境变量，避免系统 CUDA 库覆盖 Isaac Sim 随附版本。版本差异、依赖检查和回放命令见 [Ubuntu 启动说明](ubuntu.md)。

需要使用真机控制网页交互操作 F1 时，执行 `bash tools/run_f1_api.sh --gui`，打开 `http://127.0.0.1:8010/`。该 FastAPI 服务复用 `/home/test/ros2_ws/robot_demo` 的控制协议与网页，提供 22 轴状态/点动、夹爪、末端规划、准备位、抬升、WebSocket 和 RGB-D 相机接口。它持续运行并等待客户端，不自动执行开箱策略。[服务启动、坐标对齐和策略客户端说明](control-api.md)。

### 动态场景实验台与回放

另开一个终端，用 Python 3.8 或更新版本启动本地实验台，然后打开 [实验台](http://127.0.0.1:8765)。

```powershell
python .\monitor.py
```

如需从其他设备访问实验台和 TCP 控制台，请参阅[单端口远程访问指南](remote-access.md)。

[![F1 / G2 动态场景实验台界面](dashboard-studio-ui.png)](dashboard-studio-ui.png)

实验台既可浏览 `runs/` 下的历史回放，也内置可折叠的 **「动态场景配置台」**：
- 支持在线编辑机器人、相机配置（`calibrated_real` / `nominal`）、工位桌（`crank_605` / `crank_722` / `legacy`）、物理模式（固定/自由）、标准箱或任意自定义长宽高/偏航角/偏移、外观纹理、接触复杂度、箱内填充、光照、传感器噪声与高级物理/几何参数，并支持一键「从当前回放载入」参数。
- 点击「开始动态开箱推理」后，后端单 GPU 任务队列会自动按参数哈希缓存生成自定义纸箱 USD（`custom/ui_cache/`）并启动无头仿真（也可勾选开启 `--gui` 窗口），页面实时刷新全景与三路机载 RGB / 深度画面、四盖进度、安全检测与控制台日志，并支持中途停止及安全删除临时回放（自动保护测试引用回放与运行中任务）。
- 进程正常退出表示批次结束。`runs/<运行编号>/live.json` 记录完整参数与 `history[].success`；`runs/` 与 `custom/` 均受 Git 忽略。

## 固化策略与验证

在干净的仓库副本中执行以下命令，检查文件哈希、两个机器人工位，以及六个纸箱入口的纹理引用、尺寸、铰链和变体组合。

```powershell
& $sim .\tools\verify_snapshot.py --usd
```

每个入口有 7 种外观 × 4 种接触形状 × 3 种填充状态，共 84 组。六个入口合计 504 组。此检查验证 USD 能否加载和组合，开箱成功率需另行运行策略评估。

- [策略参数](../policies/) 固定默认的躯干复位角 `lean`（度）和外盖切入偏移 `depth`（米）。策略动作由 Python 控制器生成（含自由箱跨尺寸泛化、遮挡容忍试探感知及 RGB-D 闭环双臂协同摆正）。[ONNX 文件](../cap/robot/models/carton_seg.onnx) 是纸箱分割权重，运行不需要模型服务。
- [策略与场景清单](../policies/SHA256SUMS) 固定三套控制器、共用代码、参数、模型、场景和运行资产的 SHA-256。克隆后可用 `python tools/verify_snapshot.py` 校验。
- [实验与复现说明](experiments.md) 包含参数搜索、指定箱体位置、验收读数和测试命令。
- [资产索引](../asset/README.md) 列出工位和箱型入口。

## 发布范围

本仓库随附仿真运行资产。Isaac Sim 本体需按 NVIDIA 的分发条件另行安装。F1 最新 URDF 见 [f1_urdf_latest](../f1_urdf_latest/)。真机 ROS 2 部署包、历史回放及 RAX 源码需另行准备。仿真结果不构成实机部署验收。

实现参考 [RAX 原生仿真分支的固定提交](https://github.com/robot-agent-exploration/rax/tree/16e75db0d0258a4870935d0c4b2402ab618db11d) 的控制器与后端分离结构。
