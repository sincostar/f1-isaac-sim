# G2 工位复位、试采与仿真验收细则

[返回三步流程和提示词](README.md) · [测量数据样例](measurements.example.json)

**G2 单桌工位 · 场景基准 2026-12-03 · 现场单位 mm · 仿真单位 m**

[现场复位](#1-现场复位)　｜　[采集与复核](#2-采集与复核)　｜　[场景对照](#3-场景对照)　｜　[仿真复现](#4-仿真复现)　｜　[验收与归档](#5-验收与归档)　｜　[批次记录](#6-批次记录)

> **现场复位顺序**　⑦⑧⑨ 摆桌 → ④⑤⑥ 定底盘 → 调用已存初始位姿 → ①②③ 摆箱 → 核对头部、左腕、右腕画面 → 试采并回放。
>
> **底盘朝向**　⑤ − ⑥ = 1844 − 1840 = **+4 mm**。B 点比 A 点靠近白墙 4 mm。这个差值用于恢复朝向，不能当作允许误差。

现场和仿真共用一套工位基准。现场人员按第 1、2 节复位和试采，仿真人员按第 3、4 节复现 GitHub 中的 G2 工位。两边分别验收，在第 6 节用同一个场景编号关联结果。只做日常现场复位时，无需启动 Isaac Sim。

## 1 现场复位

本节的九项基准来自仓库 [G2 主场景][usd] 的 `ReferencePoints` 节点（`baselineMm`）。复位时可复制下方的测量表，和第 6 节的批次记录一起填写。

### 准备与方向

准备本节测量表、卷尺、直角尺和现场已保存的机器人初始位姿文件。复测时取出同版基准照片。确认设备处于现场规定的安全停机状态，再进入工作区测量。检查桌脚、底盘白盖板和箱底支承是否稳定，清走临时物品，整理线缆。

站在机器人身后面向桌子。近身的长边为**桌前沿**，远端为桌后沿。左侧是浅绿墙，桌后是白墙。桌子和底盘各自量到这两面墙，纸箱量到桌沿。**无需跨越桌面和底盘的高度差拉尺。**

![G2 主场景俯视示意。左侧为桌子和纸箱，右侧为底盘至墙面的三项垂距](./measurements.svg)

桌角在桌面高度量，底盘在测点高度量。尺子保持水平，沿墙面法线取最短距离，各次沿用同一墙面，避开踢脚线、突出物和斜拉。差值按 **本次复位值 − 首次基准值** 填写，保留正负号。

| 顺序 | 从哪里量到哪里 | 基准 mm | 本次 mm | 差值 mm |
| :---: | --- | ---: | ---: | ---: |
| ⑦ | 桌后左角 → 左侧浅绿墙 | 220 | | |
| ⑧ | 桌后左角 → 桌后白墙 | 360 | | |
| ⑨ | 桌后右角 → 同一白墙 | 360 | | |
| ④ | 底盘 A → 左侧浅绿墙 | 752 | | |
| ⑤ | 底盘 A → 桌后白墙 | 1844 | | |
| ⑥ | 底盘 B → 同一白墙 | 1840 | | |
| ① | 桌左沿 → 箱前左底角 C，沿桌前沿向右量 | 480 | | |
| ② | 桌前沿 → 箱前左底角 C，向桌内量 | 90 | | |
| ③ | 桌前沿 → 箱前右底角 D，向桌内量 | 90 | | |

### 按顺序复位

1. **摆桌。** 使用一张完整桌子，长 1200、宽 800、高 722 mm。先用⑦定左右，再用⑧定前后，转动桌子使⑨也达到 360 mm。固定桌脚后重读三项。⑧和⑨相等只能说明桌后沿与白墙平行，还要核对绝对距离。
2. **找底盘测点。** 面对桌子，按现场设备的基准照片确认 A、B。中央凹槽两侧各有一块白色盖板，取黑白分界线与凹槽上口内沿的交点。带 `LIDAR` 字样的一侧为 **B**，另一侧为 **A**。若盖板松动或交点无法辨认，先复核测点。
3. **摆底盘。** 用④调左右、⑤调前后，再参考⑥微调朝向。转动底盘会带动 A 点，固定后重读④⑤⑥，确认三项读数以及⑤ − ⑥的方向。若量具的重复读数已相差数毫米，先检查水平度、垂直方向和测点，再判断是否需要调角。
4. **恢复初始位姿。** 撤出人员和量具，确认运动范围无障碍。由现场操作员按设备规程调用已保存的完整初始位姿，记录文件号。待机身、头部、双臂、左右夹爪停稳，核对复位反馈。关节角沿用存档，底盘落点由④⑤⑥确定。
5. **摆纸箱。** 确认设备允许人员安全进入后操作。靠机器人一面的左、右底角分别为 C、D。先用①②放好 C，再绕 C 调整至③与②同为 90 mm。重新读①②③，确认底面贴合、正面朝向和盖板叠放与基准一致。记录箱型、实测长宽高、材质、装载、胶带、折痕和中央缝状态。若有支承层，记录厚度及位置，另核箱底离地高度。

### 对照工位布局

![仓库中的 G2 与 F5 开箱场景渲染图](../previews/g2_f5.jpg)

先在侧面检查双臂与桌边的空间，再看箱盖与中央缝，最后从机器人后方确认朝向。上图用于核对布局。距离以测量表中的垂距为准，现场原图和复位记录由采集团队按批次保管。

## 2 采集与复核

### 首次复现或布置变更

布设人拍摄墙面与桌后两角、A/B 交点、桌沿与 C/D、箱盖中央缝的近照，保存工位全景和俯视照。恢复照明、窗帘与背景，移走人员、尺子和临时定位件。按原分辨率、方向和裁切保存头部及双腕原图，记录曝光、相机配置和采集时间。

由另一位同事仅凭同版测量表和照片独立重摆纸箱。桌子或底盘移过时，也要独立复核相应墙距。比较三路图像后，按下表处理偏差。

| 画面或读数 | 优先检查 | 复核动作 |
| --- | --- | --- |
| 头图里桌沿与纸箱一起偏移 | 桌子和底盘是否移动，头部位姿是否正确 | 复测⑦⑧⑨和④⑤⑥，核对位姿文件 |
| 只有箱边或中央缝变化 | C、D、纸箱朝向、折盖顺序与开缝 | 复测①②③，重拍箱盖近照 |
| 只有一侧腕图的指尖与箱边间距变化 | 对应夹爪开合、腕部姿态、相机支架或裁切 | 对照该侧原图和复位反馈 |
| 轮廓一致但亮暗变化 | 灯组、窗帘、反光和遮挡 | 恢复光照再拍三路原图 |
| ⑤和⑥接近等距或差值符号相反 | A/B 是否对调、尺子是否斜拉 | 用 LIDAR 侧确认 B，重读④⑤⑥ |

**放行规则。** 有约定容差时逐项检查绝对偏差。当前工位基准没有规定毫米级容差，先记录实际偏差和复核意见，由复核人依据重复测量及抓取精度确认。尚未确认或存在无法解释的偏移时，标记“待复核”，先排查再正式采集。

### 现场试采与逐条复位

1. **试采一条。** 操作员确认工作区清空、设备安全状态和采集通道正常，使用现场已有的采集系统开始记录。保留动作前稳定画面，按现场示教规程开箱，记录外盖、内盖、释放后回弹和箱体移动情况，保留动作结束画面后停止记录。
2. **回放首条。** 核对起止帧、时间戳、头部与左右腕画面、已配置的关节与夹爪记录。确认数据文件可读，能看清箱缝、指尖与箱边关系。分别标记“任务结果”和“数据是否完整”。动作失败且记录完整的样本可保留供分析。
3. **逐条复位。** 设备停稳且允许进入后重置箱盖和纸箱，检查损伤。桌子和底盘未动时，调用同一初始位姿，重核①②③和三路起始图。桌子、底盘受碰撞或整体画面漂移时，返回第 1 节复查全部九项。
4. **收批。** 记录数据目录、有效条数、失败或缺失条目及原因。按场景编号保存测量表、原图、位姿版本和采集清单。发生异常碰撞或设备报警时，按现场安全规程停机，排查后重新复核。

[GitHub 仓库][repo]提供 Isaac Sim 仿真程序，未发布真机 ROS 2 部署包。下文命令仅用于仿真。真机启停、采样率、急停和任务验收沿用现场设备及示教规范。

## 3 场景对照

### 核对 GitHub 工位中的九项读数

固定版本为 [sincostar/f1-isaac-sim · be2ed24][repo]。在 [G2 主场景][usd] 中，原点位于桌前左角的地面投影，+X 沿桌前沿向右，+Y 指向后方白墙，+Z 向上。下表来自该提交的 OpenUSD 几何读取，以米表示。现场读数除以 1000 后再对照。

| 对象 | 场景中的位置或边界 | 对应测量表 |
| --- | --- | --- |
| 两面墙内表面 | 浅绿墙 X = −0.220，白墙 Y = 1.160 | 取朝向工位的墙面，避开墙体中心 |
| 桌面 | X 为 0 至 1.200，Y 为 0 至 0.800，顶面 Z = 0.722 | ⑦ = 220，⑧ = ⑨ = (1.160 − 0.800) × 1000 = 360 mm |
| A 点 | X = 0.532，Y = −0.684 | ④ = (0.532 + 0.220) × 1000 = 752，⑤ = (1.160 + 0.684) × 1000 = 1844 mm |
| B 点 | Y = −0.680 | ⑥ = (1.160 + 0.680) × 1000 = 1840 mm |
| F5 箱底 | C = (0.480, 0.090, 0.722)，D = (0.880, 0.090, 0.722) | ① = 480，② = ③ = 90 mm。D 的 X 由模型长度 400 mm 推得 |
| F5 箱底中心 | (0.680, 0.240, 0.722) | 以 C 加上半长 200 mm、半宽 150 mm 得到 |

**几何核对结果。** 九项读数均与测量表相符。G2 场景的 `Robot.surveyStatus` 注明 A/B 由照片与网格估计。若要确认仿真与真机的绝对位姿精度，需在实体底盘坐标系中复测特征点，核准网格对应点，再对比同姿态下的三路图像。日常现场复位仍只量原九项。

### 分清现场位姿和仿真位姿

| 记录 | 用途 |
| --- | --- |
| 现场已存初始位姿文件 | 真机复位的依据。按文件编号恢复全套关节，保留现场反馈 |
| G2 主场景 `Robot` 的 `initialJointDegrees` | 元数据中 `idx03_body_joint3` 为 18.96°，可追溯建模时的记录 |
| [`policies/g2.json`][params] 与 [复位代码][reset] | 本例运行时设置躯干前倾 `lean = 37°`，外盖切入偏移 `depth = 0 m`。复位后仅双臂和夹爪关节可动 |
| [`asset/g2/initial_pose_locked.json`][pose] 与本轮 `initial-pose-0001.json` | 前者供对照，后者记录本轮稳定后的关节和根位姿。按 `joint_names` 配对，核对 `positions_degrees`、`torso_pitch_degrees` 和 `root_world_position_m` |

**比较实机与仿真画面前，先核对两边实际复位后的关节角。** 现场角度有差异时，标记为不同姿态工况。保留真机存档，不用仿真默认角覆盖它。

### 哪些变化需要更新场景

[运行入口][run]经 [机器人配置][profile] 读取 `env/unboxing_workcell_g2_isaac.usd`，根节点为 `/UnboxingWorkcellG2`。填写测量表或单独打开同名 USD 都不会改变运行器加载的场景。以下路径均相对该根节点。

- **日常偏差**　先复测并按原表复位。只有确认要改变基准时才另建版本，保留旧表、旧照片和原运行记录。
- **只复测纸箱平移**　箱型、朝向不变时，用 [场景加载器][scene] 的相对偏移。若 C 由 (480, 90) 变为 (482, 89) mm，在第 4 节命令中用 `--box-offset-x-mm 2 --box-offset-y-mm -1` **替换** `--box-jitter-mm 0`。固定偏移和随机扰动互斥。偏移量按桌面轴计算，不能直接传绝对坐标。
- **更换纸箱或支承高度**　按实物选择 [纸箱资产][assets]。F5 为 400 × 300 × 300 mm，F4 为 400 × 300 × 200 mm，F2S 为 200 × 200 × 150 mm。仓库切换箱型时默认保持箱底中心，换小箱后要重新核 C、D。固定箱同步检查 `Workcell/Box` 和 `Workcell/Box/CartonAnchor`。本例 F5 的根点在 C，`box_center_xy_m` 才是箱底中心的平面坐标。
- **改动桌子、墙面或底盘**　另存场景版本。核对 `Workcell/Environment` 下两面墙、`Workcell/Worktable/TableTop`、`Robot` 和 `Robot/G2/Joints/ChassisAnchor`。通过 `Robot/G2/Bodies/base_link/ChassisReferencePoints/A`、`B` 读取世界坐标并重算墙距，再同步 `ReferencePoints` 的基准记录。仓库独立升降桌资产宽 600 mm，本工位使用原有 800 mm 宽桌面。
- **发布新基准**　保留修改脚本或差异、USD、依赖、策略、照片和新版本校验值。原版校验清单只适用于原发布文件。对修改版单独记录变更，重新核对几何及回合结果。

## 4 仿真复现

### 准备与预检

本节命令复现原仓库固定版本。评估新工位或新策略时，在修改后的工作副本中运行，保留其版本与路径，跳过下方的克隆和版本切换。

使用支持 RTX 的 NVIDIA GPU、Isaac Sim 6.2.0、Git 和 Windows PowerShell。以下命令使用 Isaac Sim 自带的 `python.bat`。首次在工作目录中克隆，已有副本可直接进入对应仓库根目录，保留原有修改。

~~~powershell
git clone https://github.com/sincostar/f1-isaac-sim.git f1-isaac-sim-sop
Set-Location -LiteralPath .\f1-isaac-sim-sop
git switch --detach be2ed249b65fb57588e445ea946dd8002f8c0996
~~~

在仓库根目录将 `$sim` 改成实际安装路径。原版快照校验只适用于未修改的发布文件，建模或策略改动后需另核本次差异。

~~~powershell
$sim = 'C:\isaacsim\python.bat'
if (-not (Test-Path -LiteralPath $sim)) { throw '请核对 Isaac Sim 的 python.bat 路径' }
git rev-parse HEAD
git status --short
Get-FileHash -Algorithm SHA256 -LiteralPath '.\env\unboxing_workcell_g2_isaac.usd', '.\policies\g2.json' | Format-List Path,Hash
& $sim .\tools\verify_snapshot.py --usd
& $sim .\run_cap.py --help
& $sim .\experiments\perception_seg\test_geometry.py
& $sim .\experiments\perception_seg\verify_model.py --parity-only
~~~

| 预检 | 固定提交的核对项 |
| --- | --- |
| Git 版本 | `be2ed249b65fb57588e445ea946dd8002f8c0996`，记录本地修改 |
| G2 工位 SHA-256 | `37970a50534cabe0c76e493e5d3566a1ac0e8f8af039da8961a69c950db9fe03` |
| G2 策略 SHA-256 | `f735b227bc1e9aa581da1d7c02e01299f8d1d1c4bb1a498d41def61f12b65ff5` |
| [快照与依赖][verify] | 219 个文件通过校验，G2 和 F1 各可解析 6 个纸箱变体 |
| [感知回归][experiments] | 7 项几何测试通过，ONNX 与保存的参考输出通过 `--parity-only` 核验 |

### 运行一次基准评估

以下示例选用 **G2、F5 分段回弹、固定箱体、零位置扰动**。先确认实物箱型及固定方式。实际纸箱可滑动时，可另开一组 `--carton-physics free` 对照，分别记录结果。固定箱回合无法验证实物抗滑移表现。

~~~powershell
& $sim .\run_cap.py --robot g2 --carton f5_rebound --carton-physics fixed --attempts --perception seg --policy .\policies\g2.json --mode eval --episodes 1 --box-jitter-mm 0 --camera-hz 2 --seed 7 --no-ros-env
~~~

- **启动**　记下控制台 `RUN` 后面的完整目录。`eval` 使用固定策略，`--seed 7` 下首回合默认 `hinge_seed` 为 `7/1`。需要查看 Isaac Sim 窗口时追加 `--gui`。
- **观察动作**　`--attempts` 启用 RGB-D 视觉试探。头部和双腕图像经[分割与桌面估计][seg]定位纸箱。[G2 策略][policy]先处理近侧与远侧外盖，再根据支撑和回弹情况决定内盖顺序。[释放复查][attempts]记录试探、支撑和重试。省略 `--attempts` 会切换到几何基线。
- **查看回放**　另开 PowerShell，进入同一仓库根目录，用 Python 3.8 及以上运行 `python .\monitor.py`，打开[本机实验台](http://127.0.0.1:8765)，按运行编号查看。`--camera-hz 2` 每仿真秒录制两组回放，独立于 120 Hz 物理步频。设为 0 会停录回放，视觉试探仍使用机载相机。

## 5 验收与归档

### 先读指定回合，再查数据

在仓库根目录执行以下命令，输入控制台 `RUN` 后的完整目录。按运行编号查找能避免把并行批次的结果混在一起。

~~~powershell
$run = Read-Host '粘贴 RUN 后的完整目录，不带引号'
$live = Get-Content -LiteralPath (Join-Path $run 'live.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$live | Select-Object run,status,robot,carton,carton_physics,controller_mode,seed,camera_hz,error
$live.history | Select-Object episode,success,count,collision_ok,envelope_ok,joint_margin_ok,min_joint_margin_deg,final_phase,policy_failure
$live.history | Select-Object qualified,invalid,final_angles,reach_failure,box_center_xy_m,box_on_table_ok | Format-List
~~~

按三项分别记录结论。程序正常退出仅说明批次结束。

| 检查项 | 通过条件 | 未通过时从哪里查 |
| --- | --- | --- |
| 运行完成 | `status = finished`，本例 `history` 有 1 条记录，机器人、箱型和工况正确 | `status = error` 时保留 `error` 和控制台日志。运行中等待结束 |
| 仿真开箱成功 | `history[0].success = true`。策略完成、`count = 4`、`collision_ok` 和 `joint_margin_ok` 均为真。自由箱另查 `box_on_table_ok` | 查 `final_phase`、`policy_failure`、`reach_failure`、`attempts`、`bad_contacts` 和 `envelope_overlaps` |
| 回放可用 | 起始、过程和结束可回放。索引对应三路 RGB 与深度文件，遥测、位姿及图像均能读取 | 查 `camera_hz`、帧索引、磁盘空间与对应文件。若有缺失单独标记 |

**单片盖如何计入。** [纸箱判定代码][carton]要求连续 6 个物理步同时满足角度 ≥ 85°、距最近一次有效夹爪接触不超过 12 步、该盖未被标为无效。合格后记入 `qualified`。四盖可先后合格，不能仅凭末帧角度判断。若关心最终开口能否维持，另看 `final_angles` 和释放后回放。

**安全条件。** 本例 `collision_ok` 要求 `safety_ok` 为真、`invalid` 为空且 `envelope_ok` 为真。视觉试探模式的最小手臂关节余量须达到 0.5°。这些条件用于[仿真计分][run]，现场仍按实机安全和作业要求验收。

### 归档清单

保留整个 `runs/<运行编号>/`。该目录受 Git 忽略，提交代码时需另行保存运行数据。单回合的相对路径如下。

| 文件 | 复核内容 |
| --- | --- |
| `live.json`、`episode-0001.jsonl` | 读取工况、回合结果和逐段遥测。按 `step` 对照动作与画面 |
| `initial-pose-0001.json` | 本轮仿真复位记录，与现场位姿文件分开归档 |
| `frames/1/index.jsonl` | 每条含 `step`、`sim_s`、`phase` 和 `observation`。按 `head`、`left`、`right` 的 `rgb`、`depth` 路径查找同一步数据 |
| `frames/1/<step>-<相机>.jpg`、`frames/1/<step>-<相机>-depth.npy` | G2 头部 480 × 300，左右腕各 480 × 396。按宽 × 高写出。确认每路深度数组与图像尺寸对应 |
| `frames/1/initial-seg.png` | 视觉试探的首帧分割叠图，核对 RGB 和纸箱掩膜。缺失时查首帧感知或分割初始化状态 |
| `frames/1/<step>-overview.jpg` | 768 × 432 的工位总览，仅供监看。三路机载数据格式见[相机记录器][cameras] |
| `best.json` | 安全候选的排序记录，可能缺失。成功与否以对应回合的 `success` 为准 |

**故障处理。** 定位失败先看 `estimated_table_z_m`、`table_plane_support` 和三路首帧，核对桌高与遮挡。可达性或关节余量失败先查姿态、纸箱位置和 `reach_failure`。出现无效接触时，按 `bad_contacts` 对应的物理步查遥测与邻近回放。保留失败目录，修正后分配新运行编号，并注明与上次的差异。

## 6 批次记录

每批复制下表，与填写后的九项定位表一起保存。仅做现场或仿真其中一项时，其余栏填“未执行”。

| 项目 | 本批记录 |
| --- | --- |
| 场景编号 / 版本、批次号、日期、布设人 / 复核人 | |
| 测量表路径、墙面基准、九项差值、⑤ − ⑥ | |
| 初始位姿文件号、恢复反馈、头部与双腕参考图、相机配置 | |
| 箱型与尺寸、朝向、支承 / 固定方式、箱盖与中央缝、照明 | |
| 容差依据、复核意见、现场结论（已还原 / 待复核） | |
| 现场采集目录、试采回放、有效条数、异常条目与原因 | |
| 代码提交、修改记录、Isaac Sim 版本、USD / 策略校验值 | |
| 运行命令、箱型与物理模式、随机种子、运行编号 / 回合号 | |
| 仿真开箱结果、回放完整性、实机与仿真差异、后续处理 | |

**资料依据**　数值引用 [G2 主场景][usd] 的九项基准。代码链接均指向[同一提交][repo]。复现细节见仓库 [README][readme] 和[实验说明][experiments]。

[repo]: https://github.com/sincostar/f1-isaac-sim/tree/be2ed249b65fb57588e445ea946dd8002f8c0996
[readme]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/README.md
[usd]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/env/unboxing_workcell_g2_isaac.usd
[params]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/policies/g2.json
[reset]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/cap/robot/isaac.py
[pose]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/asset/g2/initial_pose_locked.json
[run]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/run_cap.py
[profile]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/cap/robot/profiles.py
[scene]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/cap/environment/scene.py
[assets]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/asset/README.md
[verify]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/tools/verify_snapshot.py
[experiments]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/docs/experiments.md
[seg]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/cap/robot/carton_seg.py
[policy]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/cap/robot/policy.py
[attempts]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/cap/robot/attempts.py
[carton]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/cap/environment/carton.py
[cameras]: https://github.com/sincostar/f1-isaac-sim/blob/be2ed249b65fb57588e445ea946dd8002f8c0996/cap/environment/cameras.py
