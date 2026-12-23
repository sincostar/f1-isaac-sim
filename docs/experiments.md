# 实验与复现

先在仓库根目录按 [启动说明](simulation.md#启动) 设置 `$sim`。下面的位置和参数搜索示例使用默认的 G2。F1 的复位角默认 35°，G2 默认 37°。策略参数文件也可使用以前生成的 `best.json`。请保持机器人型号一致。

## 验证发布副本

```powershell
python .\tools\verify_snapshot.py
& $sim .\tools\verify_snapshot.py --usd
& $sim .\experiments\perception_seg\test_geometry.py
& $sim .\experiments\perception_seg\verify_model.py --parity-only
```

第一条命令只需 Python 3.8+ 标准库。第二条使用 OpenUSD 加载两个工位，解析依赖并检查六种纸箱变体。第三条检查相机反投影、平面估计等几何计算。第四条在 CPU 上对照已保存的 PyTorch 参考输出验证 ONNX 模型，同时测量推理耗时。完整训练数据未随仓库发布，请保留 `--parity-only`。

以下两项会启动 Isaac Sim，并在自由纸箱上测试位移、转动和接触响应。请逐个执行。

```powershell
& $sim .\experiments\f5_unfixed_carton\test_unfixed_f5.py
& $sim .\experiments\f4_f2s_unfixed_carton\test_unfixed_f4_f2s.py
```

## 读取结果

`live.json` 的 `status` 显示运行状态。`history` 中可查看每回合的 `count`、`success`、`final_angles`、`collision_ok`、`joint_margin_ok`、`envelope_ok`、`policy_failure` 等字段。`episode-*.jsonl` 保存逐段遥测。`best.json` 仅在出现安全检查通过的候选回合后写出。

```powershell
$last = Get-ChildItem .\runs\*\live.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
(Get-Content $last.FullName -Raw -Encoding UTF8 | ConvertFrom-Json).history |
    Select-Object robot,episode,count,success,collision_ok,policy_failure
```

## 毫米级纸箱位置实验

以纸箱在场景中的初始位置为基准，沿工位 X、Y 轴水平移动整个纸箱和世界固定锚点。每次复位后读取新位置下的四个铰链坐标。箱型、尺寸和朝向由所选资产决定。

| 实验 | 参数与行为 |
| --- | --- |
| 固定策略评估 | `--mode eval --box-jitter-mm 3` 固定策略参数，每回合分别在 X、Y 的 [−3, +3] mm 区间独立均匀采样。省略扰动参数时使用原位置。 |
| 在指定位置复测 | `--box-offset-x-mm 2 --box-offset-y-mm -1` 固定每回合的位置。只指定一轴时，另一轴为零。固定偏移与随机扰动二选一。 |
| 同时搜索策略参数 | `--mode train` 下，视觉试探模式默认每轴 ±2 mm，几何基线模式默认每轴 ±3 mm。从第二回合开始搜索外盖切入高度。几何基线也搜索躯干初始角，视觉试探模式固定所选躯干初始角。固定 37° 复测时使用 `--mode eval --attempts --box-jitter-mm 2`。 |

`--seed` 和回合序号决定位置采样，铰链回弹使用独立随机流。同一批实验的回合之间，回弹结果也可能不同。要单独比较位置，可在评估模式传入 `--hinge-seed 7/1`，让所有回合共用相同的逐盖回弹随机序列。试验台回合表显示 X/Y 偏移（毫米）。日志中的 `box_offset_m` 是相对原位的命令偏移，`history[].box_root_world_m` 是仿真结束时从 PhysX 读取的箱体世界坐标（米）。


```powershell
& $sim .\run_cap.py --mode eval --carton f5_rebound --episodes 4 --box-jitter-mm 3 --seed 7 --hinge-seed 7/1 --camera-hz 2 --no-ros-env
```

### 指定逐回合位置

批量评估可以用 `--positions-mm` 指定 JSON 文件。文件包含逐回合的 `[ΔX, ΔY]` 数组，单位为毫米，长度须与 `--episodes` 一致。使用同一 `--hinge-seed` 可复用各盖的回弹随机序列。下列命令复用历史实验的五个评估位置与参数，控制器使用当前版本。

```powershell
& $sim .\run_cap.py --mode eval --episodes 5 --carton f5_rebound --policy .\experiments\xy100\selected_policy.json --positions-mm .\experiments\xy100\evaluation_mm.json --hinge-seed 7/1 --camera-hz 2 --no-ros-env
```

## 纸箱选择与回弹

工位默认使用 `asset/carton_rebound/carton.usda`。试验台顶部的“试验纸箱”会筛选该箱型的运行记录，并保存为下次启动的箱型。运行中的回合继续使用启动时的选择。命令行可用 `--carton f5_rebound` 或 `--carton original` 覆盖一次。直接打开主 USD 时，可在 Box 节点的 `cartonModel` 变体集中选择。交互模式下，分段规则由资产附带的 Isaac Sim Python Behavior Script 执行；按 Isaac Sim 的场景脚本提示加载后按 Play。命令行仿真通过同一物理模型逐步更新。

| 单片盖的实测角度 | 自由运动规则 |
| --- | --- |
| 小于 90° | 以约 48°/秒回到原位，靠近目标时减速。前后外盖原位 10°，左右内盖原位 0°。 |
| 90° 至 140°，含两端 | 以约 12°/秒向原位回弹，低于 90° 后切换快速回扣。 |
| 从下方越过 140° | 每片盖每次越界只抽样一次。50% 继续慢回，50% 趋于 150° 并保持。受外力压至 140° 或以下时退出保持，再次越界重新抽样。 |

速度指无夹持和无遮挡时的铰链响应。独立随机流使用运行种子、回合号和盖板名，重复运行相同种子可复现。85° 仍用于开箱任务的逐盖验收。

## G2 参数训练与固定策略评估

```powershell
& $sim .\run_cap.py --mode train --episodes 12 --seed 7 --no-ros-env
```

训练以默认的 37° 躯干前倾和 0 mm 外盖切入偏移开始，后续回合在历次最佳参数附近采样，并完整复位工位。每片达标盖计 1 分，四片合规盖的归一化峰值合计最多另加 0.8 分。最高分参数保存在本次运行的 `best.json`。这是固定工位的程序参数搜索，跨场景泛化需要另行评估。可用下列命令复测刚完成的训练结果。

```powershell
$best = Get-ChildItem .\runs\*\live.json |
  Where-Object { (Get-Content $_.FullName -Raw | ConvertFrom-Json).mode -eq 'train' } |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
& $sim .\run_cap.py --mode eval --episodes 3 --policy (Join-Path $best.DirectoryName 'best.json') --no-ros-env
```

## 渲染预览图

用 Isaac Sim 6.2.0 的 Python 在仓库根目录执行。默认生成三张纸箱图、两张机器人图与六张工位图，保存到 `docs/previews/`，每张 1500 × 1200 像素。`--only` 可指定单个或多个画面，`--draft` 将低分辨率预览保存到 `runs/preview-drafts/`。

```powershell
& $sim .\tools\render_previews.py
& $sim .\tools\render_previews.py --only f5 f1 f1_f5 --draft
```

渲染脚本从工位 USD 读取初始姿态和纸箱变体。相机、照明、背景与单体展示用的可见性设置只写入会话层。工位图展示仿真开始前的静态布局，开箱效果请通过评估回合查看。
