# F1 真机开箱 · HTTP RPC 联调指南

`sim2real` 将仓库里的 F1 开箱策略接到工控机的 HTTP RPC 服务。操作电脑从三路 RGB-D 画面定位纸箱，用关节反馈做运动学和碰撞检查，再按任务逐步执行。新克隆的仓库可以直接做离线单元测试，无需安装 ROS 2、Isaac Sim、机器人 SDK 或本地部署包。

> **真机操作须有人值守物理急停，人员不得进入运动范围。** 先核验工位、负载、机械限位和独立停机链路。HTTP 停机依赖网络、工控机和服务进程，不能替代物理急停。发生危险或无法确认停机时，立即按现场规程使用物理急停。
>
> **当前服务不能同步执行双臂夹持移箱。** 影子规划一旦出现 `rpc_executable=false`，请先安全停机并调整箱位。即使 `dry-run` 返回成功，也不能据此放行该动作。详见第 6 节。

以下命令均在仓库根目录执行，示例使用 PowerShell。需要立即请求软件停机时，请使用已核对的机器人地址。示例中的回环地址仅适用于命令与服务在同一台工控机运行的情况。

```powershell
python -m sim2real halt --base-url http://127.0.0.1:8090
```

## 1. 架构与目录

```text
Operator PC
  policy_f1 / policy_f1_free <---- Attempts <---- VisualCarton
          |                                            ^
    preflight / IK                              CartonSegmenter
          |                                            |
     +----+----+                                    Cameras
     |         |                                       |
   Shadow    Robot <---- state / limits / TCP          |
   (local)     |                                       |
               +------------ RPCClient / wire ---------+
                                  |                 |
                           HTTP /api/v1         events.jsonl
                                  |
Industrial PC                     v
                 [ Nginx :8088, optional IP + route ACL ]
                          |                     |
                f1-rpc-v2 :8090          RGB-D + calibration
                state / tasks / halt     combined or separate
                arms / grippers          f1-camera-rpc-v2 :8091
```

机器人请求走 `base_url`，相机请求走 `camera_base_url`，后者省略时复用前者。两类服务都使用 `/api/v1`。可直接访问获准地址，也可由工控机 Nginx 转发。影子模型只在内存中改变关节状态，规划时仍持续读取真机反馈，检查真机是否保持静止。

| 位置 | 职责 |
| --- | --- |
| `__main__.py`、`config.py`、[config.example.yaml](config.example.yaml) | 命令行、配置校验、信号处理、停机和日志 |
| `rpc_client.py`、`wire.py` | 请求时限、一次性提交、任务查询、恢复、JSON 与 F1I1/F1S1 二进制校验 |
| `feedback.py`、`robot.py` | SDK 轴序、夹爪换算、TCP 和 FK 一致性、站点限制、控制样本、分步执行与联锁 |
| `model.py`、`planning.py` | URDF 正运动学、逆运动学、扫掠碰撞检查、双臂同步插值和回到起始姿态的校验 |
| `projection.py`、`perception.py` | 相机内参、深度对齐、坐标变换、静止采集、桌面和纸箱估计 |
| `policy.py` | 接入 `Attempts`，在真机与影子执行之间选择，按阶段读取离线箱盖角度 |
| `data/` | `f1.urdf` 用于真机及其影子，`huaqin_20260924.urdf` 用于离线录制场景。`controller.json` 保存 SDK 分组、相机头部关节符号和真机 URDF 摘要，`f1_link_bounds.json` 保存几何包围盒、相机安装位和离线 URDF 摘要 |
| `data/replay/{f5,f4,f2s}/replay.json` | 三种纸箱的阶段角度和观测元数据。仓库不分发录制图片或深度数组 |
| `tests/` | 本地 HTTP 模拟服务、独立协议数据、控制与视觉测试、可选真图回放 |

请保留仓库结构。适配器直接使用 [cap/robot](../cap/robot/) 的策略、视觉和 [分割模型](../cap/robot/models/carton_seg.onnx)，关节轴与夹爪行程来自 [asset/f1/joint_mapping.json](../asset/f1/joint_mapping.json)。URDF 只读取关节树和坐标变换，无需加载其中引用的 CAD 网格。随包 URDF 已统一为 LF 换行，启动时校验对应文件的 SHA-256。

策略以 `e624539` 为基线。F1 腕部法兰滚转采用镜像配置（左侧 +90°，右侧 −90°）。适配器依据关节映射与 [f1_link_bounds.json](data/f1_link_bounds.json) 中的几何数据分别建立左右工具坐标系。碰撞检查使用 `body_bounds_local` 和 `arm_body_bounds_local` 检查机械臂与躯干、头部和底盘的间隙。

## 2. 操作电脑环境

推荐用 Python 3.10 及以上版本建立独立环境。直接 HTTP 模式支持 Python 3.9，适配器在 3.9 上为上游策略延迟求值类型注解并补齐 `zip(strict=True)`。编写自己的入口时，先导入 `sim2real.robot` 或 `sim2real.policy`，再直接导入策略。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scipy PyYAML Pillow opencv-python-headless onnxruntime pytest
python -m sim2real --help
Copy-Item sim2real/config.example.yaml sim2real/workcell.yaml
```

首次配置时复制模板。已有现场文件请先备份，避免覆盖。`onnxruntime` 用于实拍图像分割和可选真图回放，Python 3.9.7 已验证 `onnxruntime==1.19.2`。常规 pytest 用合成分割输出，不需要录制文件或 ONNX Runtime。

默认 `client: direct`。可选官方客户端需要 Python 3.10+ 和与服务端匹配的发布版本。若已取得配套软件源码，按实际目录执行下面的安装命令，再将配置改为 `client: official`。

```powershell
$rpc = "E:\path\to\huaqinF1-software\rpc"
python -m pip install "$rpc\contracts" "$rpc\client"
python -c "from f1_rpc_client import F1Client; print(F1Client)"
```

官方模式用 `F1Client` 读取状态、限制、TCP 和任务。相机、所有写请求、独立停机和恢复仍走适配器的直接 HTTP 实现。缺少官方包时会报错。无需在操作电脑上安装服务端。

## 3. 工控机与网络前置检查

由现场授权人员按对应版本的部署手册配置服务。适配器不启动服务、不上电、不初始化夹爪、不切换 TCP，也不自动执行机械臂复位。

`huaqinF1-software` 上游 `0a95114` 保持单臂 `joint_target` 控制向后兼容。服务端 `/api/v1/coordination` 提供笛卡尔主从模式，与关节动作互斥。`sim2real` 仍要求站点策略允许关节模式，双臂同步移箱仍受第 6 节的联锁约束。

1. **服务与状态**。机器人进程为 `f1-rpc-v2`，通常监听工控机回环 `8090`。核实后端确为目标硬件，记录 `service.instance_id`。真机执行要求 `control`、`CONTROL_READY`、控制可用、生命周期就绪、已上电、独立停机可用、命令空闲、停机门为 `OPEN`。启用 `--enable-manual-recovery`，确认 `control.control_epoch` 为有效整数。只读模式也必须能提供有效的限制与 TCP 信息。
2. **站点策略**。双臂均须支持 `joint_target`，轴序为 SDK 0 至 6，控制器关节限制有效。左右臂与两个原生夹爪均须有匹配版本的 site policy。核对速度、步长、路径边界、工作空间、夹爪开度和最大开度变化。仅批准单臂无法完成双侧策略。两个夹爪均须初始化。工位同一时间只允许一个控制方。
3. **工具与坐标系**。双臂预先选择同一 TCP 预设。`factory` 对应法兰，`gripper_center` 的偏移须独立实测。适配器检查预设、修订号、变换和 `base_link` 下的实测位姿，位置单位为米，四元数顺序为 `wxyz`。策略仍使用自己的指尖偏移。相机 FK 单独处理 `head_joint_3` 的符号。
4. **相机**。可由机器人服务提供图像，或启用独立 `f1-camera-rpc-v2`，通常监听回环 `8091`。提供快照的进程须启用 `--readonly-spatial-queries`。核对头部、左腕和右腕的序列号、安装坐标系、内外参、深度无效值规则及时间戳。三路时间戳必须可比较。独立相机的标定与快照须来自同一服务实例。
5. **Nginx 8088**。远程访问可将 `base_url` 设为 `http://<工控机IP>:8088`。仅在隔离可信网络向指定操作电脑开放必要路径和方法，禁止重定向、缓存和自动重试写请求。确认代理允许二进制响应及对应的只读 POST。工控机本地回环测试通过不能证明远程白名单和转发正确。

| 用途 | 方法和路径，以下均省略 `/api/v1` |
| --- | --- |
| 状态与任务 | `GET /state`、`GET /limits`、`GET /tools/{part}/tcp`、`GET /tasks/{task_id}` |
| 采集 | `GET /cameras/calibrations`、`POST /observations/snapshot` |
| 可选诊断 | `GET /images?stream=both`、`POST /observations/point-cloud` |
| 运动与停机 | `POST /motion`、`POST /grippers/{side}/opening`、`POST /halt` |
| 人工恢复 | `POST /control/recover`、`GET /control/recovery/{request_id}` |

**同源代理注意事项**。当前客户端在两个 URL 相同时还要求相机和机器人具有相同实例 ID。若 8088 按路径转发给两个独立进程，实例 ID 不同会导致 `check` 拒绝采集。请为相机配置另一个获准访问的源地址，或在工控机本地分别使用 `8090` 和 `8091`。不要伪造实例 ID 或放宽校验。

## 4. 现场配置

`--config` 支持 YAML 或 JSON。未指定时使用包内模板，**不会自动加载 `workcell.yaml`**。每次显式传入现场文件。配置项使用模板默认值补齐，未知顶层键会被拒绝。地址只填协议、主机和端口，勿附加 `/api/v1`、用户名、密码或查询串。

| 配置项 | 模板默认值 | 现场含义及限制 |
| --- | --- | --- |
| `base_url` | `http://127.0.0.1:8090` | 机器人服务地址。可用 `--base-url` 覆盖 |
| `camera_base_url` | `null` | 默认复用机器人地址。独立进程示例为 `http://127.0.0.1:8091` |
| `client` | `direct` | `direct` 或 `official` |
| `timeout_s` | 4 | 单次 HTTP 连接和读写超时，最高 60 秒。独立 `halt` 使用直接客户端默认 4 秒 |
| `task_timeout_s` | 120 | 等待任务或恢复结果的时限，最高 900 秒 |
| `poll_s` | 0.08 | 任务与恢复轮询间隔，最高 1 秒 |
| `speed_scale` | 0.03 | 速度比例 3%，本地上限 0.10，实际值还受站点限制 |
| `max_step_deg` | 2.0 | 每次机械臂提交的最大单轴角度变化，本地上限 10°，提交前转为弧度并取更严的服务端限制 |
| `drift_deg` | 0.25 | 执行时关节反馈与预期的最大偏差，最高 0.35° |
| `jaw_tolerance_pct` | 2 | 夹爪开度容差，单位为百分点，最高 5。100% 对应左侧单爪 40 mm、右侧约 26.85 mm |
| `stationary_deg` | 0.05 | 静止采集与只读规划允许的最大关节变化，最高 0.05° |
| `max_joint_age_ms` | 150 | 关节和臂位姿的最大观测年龄，最高 150 ms |
| `max_image_age_ms` | 500 | 图像年龄上限，最高 500 ms，还须满足本次静止采集窗口 |
| `max_rgb_depth_skew_ms` | 10 | 同一相机彩色与深度时间差，最高 50 ms |
| `max_camera_skew_ms` | 50 | 三台相机深度时间差，最高 200 ms |
| `tcp_preset` | `factory` | 可选 `gripper_center`，必须与两臂的实际配置相同 |
| `fk_position_mm` | 1 | 静止时 FK 与实测 TCP 位置误差上限，最高 2 mm |
| `fk_rotation_deg` | 0.1 | 静止时 FK 与实测 TCP 旋转误差上限，最高 0.5° |
| `table_z_offset_m` | 0.0 | 从工位变换的 Z 平移中减去的偏置，单位为米。依实测填写 |
| `workcell_origin_in_base_m` | `null` | 工位原点在 `base_link` 中的 `[x, y, z]`，单位为米。默认沿用模型平移，旋转由模型定义 |
| `camera_serials.head` | `"CPBJ463000B6"` | 头部相机，视觉侧名称 `head` |
| `camera_serials.left_wrist` | `"260322276369"` | 左腕相机，视觉侧名称 `left` |
| `camera_serials.right_wrist` | `"260322274065"` | 右腕相机，视觉侧名称 `right` |

所有超时、阈值和比例均须大于零。三个序列号须为不同的非空字符串，纯数字也请保留引号。模板是示例，务必按实物核对。命令行 `--speed-scale` 和 `--max-step-deg` 覆盖相应配置，不能突破本地与现场限制。

## 5. 标准联调流程

三个阶段请逐条执行，每一步都要复核日志后再继续。下面使用默认的 `stabilized` 策略，即 `cap.robot.policy_f1_free`。`--policy standard` 对应 `cap.robot.policy_f1`。两者均通过 `Attempts` 读取动作证据。在影子规划与真机执行之间保持同一策略、箱位、工具和配置。

### 第一步　只读检查

```powershell
python -m sim2real check --config sim2real/workcell.yaml
```

- 查看 `verified`，核对服务实例、控制代次、两臂有效步长和速度、站点策略版本与 TCP。查看 `state` 中的 `fk`，核对左右工具误差和反馈时间戳。
- 查看 `capture` 的静止偏差和三路深度时间戳，以及 `geometry` 的点数、桌高和支持点数。桌面拟合至少需 300 个支持点，桌高须在 0.45 至 0.90 m 内。还要把结果与实测桌高对照，单凭通过范围检查不能确认标定正确。
- 采集使用 `F1S1`，请求 `include_joints=false`。适配器先读关节，等待约 150 ms 后复读，采集快照后再读，检查时间戳推进与关节抖动。此方法不能证明两次采样之间始终静止。请避免人员遮挡或其他控制方移动机械臂。
- 深度按有效掩码过滤，以米为单位，经 `T_color_from_depth` 投到彩色像素并保留最近的 Z 值。随后通过安装位 FK、`T_mount_from_color` 与光学坐标到 USD 坐标的旋转变换到工位。无法用五参数模型表达的彩色畸变须先在上游校正。
- 自遮挡包围盒使用与相机 FK 和碰撞检查一致的 `head_joint_3` 符号约定。

`check` 不做开箱规划。它与 `dry-run` 只发读取请求和只读快照 POST，不下发动作、停机或恢复。

### 第二步　实景影子规划

```powershell
python -m sim2real dry-run --config sim2real/workcell.yaml --policy stabilized --speed-scale 0.02 --max-step-deg 1
```

1. 摆好闭合纸箱，核对 `localized` 中的长宽高、中心和偏航角。位置单位为米，`localized.yaw` 为弧度，带 `_deg` 后缀的量为度。
2. 影子模型从当前关节出发，采用现场限制和实测箱体几何。接触后的箱盖响应来自尺寸最接近的 F5、F4 或 F2S 阶段记录。若任一尺寸误差超过 30 mm，会输出 `shadow_warning`，此时只宜检查几何可达性。
3. 复核 `shadow`、`shadow_warning` 和策略的 `preflight` 记录。预检质量依次为最大指尖位置误差、最大旋转误差、最小关节余量和最小安全间隙。`prefer_clearance` 优先选择达到期望间隙的路线，达不到时在可行路线中选间隙最大者。
4. 影子动作不会移动真箱，箱体位姿保持在实测初值。初始观测完成后，策略的点云读取返回空点云，左侧箱盖边缘测量不会触发真机快照或修正箱体中心。移箱后的复测可能记录 `unverified`。检查全部日志是否含 `rpc_executable=false`，并按第 6 节处理。影子运行成功无法验证实际摩擦、夹持力、回弹、执行节拍或未建模物体的间隙。

### 第三步　有人值守的真机执行

仅在现场负责人确认安全、急停有效、箱位和标定已复核、影子规划符合预期后执行。保持另一终端可直接请求停机。

```powershell
python -m sim2real run --config sim2real/workcell.yaml --policy stabilized --speed-scale 0.02 --max-step-deg 1 --execute-real --step-confirm
```

- `run` 必须显式传入 `--execute-real`。`--step-confirm` 要求在交互终端中每次进入新阶段时输入 `GO`。其他输入将中止。确认覆盖策略阶段，同一阶段内可能有多个分步任务。停顿会改变纸板回弹和承载状态。
- 每个单臂动作先按实测姿态检查夹爪开度变化的扫掠路径，通过后才下发夹爪动作，再分步移动机械臂。服务端开度为 0 至 100%，关节目标为弧度。每个任务都须核对回执、轮询到 `SUCCEEDED`、检查执行分段证据并取得新的终点反馈，才能继续。
- 每次 `POST /motion` 前重新检查 TCP、限制、关节漂移和实际扫掠路径。策略提供 `table_z` 时，机械臂扫掠检查还会核对工位坐标中的桌面高度下限。最新 `GET /state` 中的 `control_samples[part]` 必须匹配实例、控制代次、策略版本与基线。可用时间受 `valid_for_ms` 和 `150 ms - age_ms` 等共同限制，网络耗时也占用预算。若频繁超时，请检查采样链路和网络。
- 每次实时箱盖估角、探测重试及侧壁重定位都重新采集图像，拒绝重复快照 ID 和未推进的流时间戳。稳定策略可等待 24 个策略时钟周期后复测，再利用遮挡区旁的二维面片估角，单条边不足以确认抬起。策略等待按每秒 120 个周期换算，机械臂实际耗时由控制器和任务决定。

## 6. 同步双臂复位与箱位要求

这里的“复位”指双手夹住箱体后平移、纠偏、松开并退回，区别于控制器的机械臂复位接口。建议在设备已安全停稳、按现场规程隔离后，将纸箱放在工位坐标系 **XY = (0.68, 0.24) m，偏航角 0°** 附近。

| 时机 | 稳定策略可能尝试移箱的条件 |
| --- | --- |
| 开箱前 | 中心平面距离超过 20 mm，或偏航误差超过 8.5° |
| 开箱过程中 | 中心距离超过 32 mm，或偏航误差超过 9°。部分尚未移箱的短盖板场景为 12° |

这些数值是当前策略的触发条件，不能当作工位安全边界。初始摆正后也可能因开盖受力再次触发。

- `"lr"` 检查点要求左右臂和夹爪共用同一插值进度。预检按最大单轴变化不超过 1° 采样，检查双臂相互间隙、爪片、箱盖、带余量的障碍物及 `table_z` 世界坐标高度下限。`return_to_start` 要求最后一个双臂目标与初始实测指尖位姿相差不超过 1 mm 和 0.5°，并复用初始臂关节配置。
- 当前 `POST /api/v1/motion` 每次只接受一个部件，并发请求会遇到 `Busy`。先左后右会改变夹持与滑移条件，并使同步扫掠结论失效。禁止将 `"lr"` 拆成两个单臂任务或并发发送。实机支持该动作需要服务端提供原子同步双臂轨迹、统一停止与完成语义，并完成适配及现场验证。
- 影子模型可执行完整同步轨迹，日志标记 `rpc_executable=false`。真机执行会先扫描提交的计划，识别混合计划的切片，在该计划首次下发前记录 `motion_blocked`，锁住执行并抛出 `SynchronizedMotionUnsupported`。CLI 会请求停机。该计划不会产生机械臂或夹爪写请求，此前独立阶段可能已经移动。
- 先确认停稳并支撑负载，再按现场规程调整箱位，重新执行检查和影子规划。不要在机器人仍持有纸箱或支撑箱盖时伸手调整。

## 7. 急停、异常与人工恢复

### 停机

```powershell
python -m sim2real halt --config sim2real/workcell.yaml
```

也可用文首的 `--base-url` 直接指定机器人服务，绕开配置文件。`halt` 在 `control` 和 `stop_only` 模式均可调用，直接发送一次 `POST /api/v1/halt`，请求体为 `{}`，无需预先读取相机或等待控制就绪。只有 HTTP 200 且 `stop=HALTED`、`confirmed=true` 和有效实例 ID 才被客户端视为确认。`STOPPING`、HTTP 202、超时或无响应都应按未确认处理。现场人员仍需核对实际停机状态。

在 `run` 的受保护执行期间，收到中断信号、发生异常或策略返回失败，CLI 会尝试一次停机。进程被强制结束、断电和断网都可能阻止请求到达。成功结束也不会自动下电。

### 结果未知或被拒绝

**出现 `ControlOutcomeUnknownError`、任务 `UNKNOWN`、写请求超时或回执丢失时，严禁重发原命令。** 设备可能已执行。立即确保现场安全并确认停机，保留日志。用实例 ID、控制代次和任务 ID 核对 `GET /api/v1/tasks/{task_id}`、服务端执行记录及实物状态。查不到任务也不能推断设备从未移动。

收到 HTTP 409、410、429、其他拒绝、反馈漂移、TCP 变化或服务重启时停止流程。排查站点策略、占用任务、时间戳和设备状态。不要通过放宽阈值、自动重试或重放旧控制样本继续。

### 人工恢复

```powershell
python -m sim2real recover --config sim2real/workcell.yaml
```

1. 核实危险已消除、负载有可靠支撑、现场无人、设备确已停稳，按场站规程处理物理急停和硬件故障。
2. 机器人服务需处于允许恢复的 `control` 模式，已确认 `HALTED`、命令 `IDLE`、旧任务已排空且无恢复阻塞。核对终端中的实例、`halt_id` 和控制代次，仅在确认后输入 `RECOVER`。
3. 客户端生成唯一 `request_id`，一次提交 `POST /control/recover`，等待期间只查询 `GET /control/recovery/{request_id}`。若响应丢失，从 `recover_submit` 取原请求 ID 继续核查，严禁重新 POST 试探结果。
4. 确认恢复成功、SDK 已恢复、允许新命令且控制代次已增加。恢复只开放新命令，不续跑中断步骤。重新完成 `check` 和 `dry-run`，再决定是否从头执行。

## 8. 遥测与故障定位

每次调用通常写入 `sim2real/telemetry/<时间>-<模式>-<标识>/events.jsonl`，每行一条 JSON。独立停机先发送请求，再尽力落盘。保留原始文件用于现场核查，分享前检查其中的地址、序列号和设备状态。

```powershell
$log = Get-ChildItem sim2real/telemetry/*/events.jsonl | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content -LiteralPath $log.FullName -Encoding UTF8 | ForEach-Object { $_ | ConvertFrom-Json } |
    Where-Object { $_.event -in 'localized','shadow_warning','motion_blocked','halt','error','finished' -or $_.rpc_executable -eq $false }
```

| 需要核查 | 重点事件 |
| --- | --- |
| 机器人和工位是否可信 | `verified`、`state`、`capture`、`geometry`、`localized` |
| 选择了什么策略和路径 | `dry_run`、`shadow`、`shadow_warning`、`attempt` 中的 `action` 和 `result` |
| 是否已提交、是否完成 | `submit` 是提交意图，`accepted` 是服务回执，`task` 是轮询结果，另查终点 `state` |
| 为什么停下 | `motion_blocked`、`halt`、`error`、`finished` |
| 能否恢复 | `recover_submit`、`recovery` |

退出码 0 表示本次命令成功，1 表示操作失败，2 表示命令行参数不合法。影子规划成功仍需单独检查同步动作标记。

## 9. 离线自测与可选录制回放

常规测试只访问本机临时端口。第二条测试命令会在收集用例前向 `sys.meta_path` 安装导入拦截器，任何导入 `f1_ros2_deploy` 的尝试都会导致测试失败。

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"
pytest sim2real/tests
python -m sim2real.tests.isolated
```

用例覆盖 JSON、F1I1、F1S1、关节与夹爪映射、控制样本、超时不重发、双臂预检与真机拦截、图像刷新、自遮挡坐标变换、影子点云隔离、模拟停机与恢复。常规测试保留投影、桌面拟合、运动学及策略接口，用合成数据代替真实相机和网络推理。

如需用真实 ONNX 模型回放，请另备 `data/replay/f5/replay.json` 中 `run` 对应的六个本地文件，即 `90-head.jpg`、`90-left.jpg`、`90-right.jpg` 和对应的 `90-head-depth.npy`、`90-left-depth.npy`、`90-right-depth.npy`。指定含这六个文件的目录。

```powershell
python -m sim2real.tests.replay_check stabilized --frames-dir "D:\recordings\f5"
python -m sim2real.tests.replay_check standard --frames-dir "D:\recordings\f5"
```

省略 `--frames-dir` 时，优先查找 `sim2real/data/replay/f5/`，再兼容实验机原有的 `f1_ros2_deploy/tests/replay/f5/` 图片目录。只读取本地帧，元数据始终来自随包 JSON。新克隆默认没有帧，回放命令会列出缺失文件并退出，不影响常规测试或现场采集。回放不连接真机，不能替代现场安全验收。
