# F1 / G2 开箱工位资产

[F1 工位](../env/unboxing_workcell_f1_isaac.usd) 和 [G2 工位](../env/unboxing_workcell_g2_isaac.usd) 使用相对路径解析资产。迁移时将 `env/` 和 `asset/` 置于同一项目根目录。

[![F1、G2 与三种纸箱的工位总览](../docs/workcells.jpg)](../docs/workcells.jpg)

[F5、F4、F2S 纸箱资产与贴图索引](carton/README.md) · [变体选择与运行示例](carton/README.md#运行与校验)

| 资产入口 | USD 根节点 | 内容 |
| --- | --- | --- |
| [f1/f1.usd](f1/f1.usd) | `/F1` | F1 机器人、AR10 双臂、夹爪和三路 RGB-D 相机 |
| [g2/g2.usd](g2/g2.usd) | `/G2` | 机器人几何、刚体、关节、夹爪联动和三路 RGB 相机 |
| [手摇升降桌与导入说明](table/README.md) | `/Table` | 独立资产，1200 × 600 mm 桌面，可选 605、722、900 mm 三种高度 |
| [carton/carton.usd](carton/carton.usd) | `/Carton` | F5，400 × 300 × 300 mm，弹簧铰链，`original` |
| [carton_rebound/carton.usda](carton_rebound/carton.usda) | `/Carton` | F5，400 × 300 × 300 mm，分段回弹，默认 `f5_rebound` |
| [carton_f4/carton.usd](carton_f4/carton.usd) | `/Carton` | F4，400 × 300 × 200 mm，弹簧铰链，`f4_original` |
| [carton_f4_rebound/carton.usda](carton_f4_rebound/carton.usda) | `/Carton` | F4，400 × 300 × 200 mm，分段回弹，`f4_rebound` |
| [carton_f2s/carton.usd](carton_f2s/carton.usd) | `/Carton` | F2S，200 × 200 × 150 mm，弹簧铰链，`f2s_original` |
| [carton_f2s_rebound/carton.usda](carton_f2s_rebound/carton.usda) | `/Carton` | F2S，200 × 200 × 150 mm，分段回弹，`f2s_rebound` |

三种纸箱均使用 6 mm 厚纸板。分段回弹层引用各自的弹簧版几何，并共用 `carton_rebound/behavior.py` 和 `carton_rebound/hinges.py`。在项目根目录运行 Isaac Sim 6.2 的 `python.bat asset\build_cartons.py` 可重新生成 F4 和 F2S 的四个资产。

弹簧版外盖的驱动目标为 29°，在重力下静止于约 10°。F5 的刚度和阻尼校准写在工位的 `original` 变体内。

[查看纸箱、机器人和六种工位组合的高清预览](../docs/simulation.md#三维资产与工位预览)

## 纸箱外观与接触

在仿真启动前，先选 `cartonModel`，再在同一 `Box` 上独立选择 `cartonAppearance`、`cartonContact` 和 `cartonContents`。默认的 `legacy_plain`、`legacy_contact` 和 `empty` 保留原九块板。

- `--carton-appearance` 另可选 `kraft_clean`、`kraft_tape_slit`、`clear_tape_glare`、`heavy_stickers`、`dusty_worn` 或 `stress_adversarial`。仅 `legacy_plain` 支持 `--visual-stress`。
- `--carton-contact` 另可选 `tape_tabs`、`warped_flaps` 或 `tabs_and_warp`。卷舌和翘曲板由随盖运动的刚性凸包组成。胶带沿中缝预切，透明胶带通过纸面底色、粗糙度和清漆贴图表现。该模型不模拟胶带剥离或纸板弹塑性。
- `--carton-contents` 另可选 `foam_and_wrap`（白色珍珠棉、红色气泡膜）或 `kraft_insert`（内盒、牛皮纸垫）。填充物的碰撞凸包固定在 `CartonBody/Contents`。生成自定义箱时使用 `--contents`，还可选 `random`，实际选择写入清单。
- `--lighting` 默认 `legacy`，另可选 `lab_overhead`、`grazing_glare`、`low_light_shadow` 或 `random`。只在会话层修改灯光。
- `--sensor-profile` 默认 `none`，另可选 `calibrated_real`、`severe_glare` 或 `domain_random`。`--sensor-seed` 默认沿用 `--seed`。三路机载相机在同一物理步共用退化后的帧，总览相机不变。每回合的选择、种子及采样参数记录在 `live.json`。标定文件位于 `cap/environment/sensor_calibration_real.json`，反光丢点是压力测试假设，单帧实拍无法确定其因果关系。

在项目根目录执行以下 PowerShell 命令。第一条启动 F1 回弹箱示例，第二条在本地生成自定义箱。

```powershell
& E:\isaac-sim-6.2.0\python.bat run_cap.py --robot f1 --attempts --carton f5_rebound --carton-appearance stress_adversarial --carton-contact tabs_and_warp
& E:\isaac-sim-6.2.0\python.bat asset\build_carton_materials.py --custom --length-mm 320 --width-mm 240 --height-mm 180 --appearance random --contact tabs_and_warp --seed 42 --output .\custom\seed42\carton.usd
```

生成器省略 `--custom` 时重建三种标准箱及贴图。自定义模式下可用 `--thickness-mm`、`--outer-flap-mm`、`--inner-flap-mm`、`--warp-scale`、`--tab-length-mm` 和 `--tab-curl-mm` 指定几何参数。`--appearance random` 还支持 `--shade` 和 `--tape`。请随 USD 一起复制相邻的 `textures/`。同一目录的 `manifest.json` 记录最近一次生成结果，各箱另有同名的 `.manifest.json`。

自定义箱默认使用弹簧铰链，也可由 `CartonHinges` 接管回弹。自定义尺寸不会自动加入工位的六种型号或视觉定位器的尺寸目录。

## 机器人与相机

运行所需的相机参数随 USD 保存。F1 策略另读取 [关节和末端标定](f1/joint_mapping.json)，G2 的参考初始姿态见 [initial_pose_locked.json](g2/initial_pose_locked.json)。原始厂商 URDF 和网格保留在本地，已生成的 USD 可独立加载。

F1 的 `/F1` 提供 `cameraRig` 变体，默认使用 `nominal`。通过 `run_cap.py --robot f1 --camera-rig calibrated_real` 启用实机标定，头部按 640 × 360 渲染（近裁剪 35 mm），双腕按 640 × 480 渲染（近裁剪 30 mm），并写入实测内参与 5 项 Brown 畸变。使用 Isaac Sim 6.2 的 `python.bat asset/f1/build_f1_cameras.py` 从 [标定快照](f1/camera_rig_calibrated_real.json) 重新生成变体，添加 `--check` 可检查 USD 中的外参、镜头与裁剪参数。

F1 主场景 `/UnboxingWorkcellF1/Workcell/Worktable` 同时提供 `worktableModel` 变体（默认 `legacy`，可选 `crank_605` / `crank_722`），通过 `run_cap.py --robot f1 --table crank_605` 切换。

下表路径相对于机器人根节点。在主场景中，机器人位于 `/UnboxingWorkcellG2/Robot/G2`。

| 相机 | 节点路径 | 标定分辨率 | 近裁剪距离 |
| --- | --- | --- | --- |
| 头部前视 | `Bodies/head_link3/head_front_rgb` | 640 × 400 | 1.2 cm |
| 左腕 | `Bodies/arm_l_link7/hand_left_rgb` | 1280 × 1056 | 9.5 cm |
| 右腕 | `Bodies/arm_r_link7/hand_right_rgb` | 1280 × 1056 | 9.5 cm |

## 替换资产

- **机器人**　主场景使用 `/G2/Joints/ChassisAnchor` 放置固定底座，并对车轮和地面设置了碰撞过滤。机器人刚体采用重力补偿，关闭机器人自碰撞。夹爪沿用 URDF 的联动比例，禁用了四个重复约束夹爪闭环的球铰。替换机器人时，如底座或车轮节点更名，请同步更新主场景中对应的固定关节和碰撞过滤。
- **纸盒**　在 Isaac Sim 中切换 `/UnboxingWorkcellG2/Workcell/Box` 的 `cartonModel` 变体，或用 `run_cap.py --carton` 指定上表中的键。六个变体的箱底中心均位于世界坐标 `(0.68, 0.24, 0.722)` m。每个变体同时设置 `Box` 的平移和 `Workcell/Box/CartonAnchor` 的世界锚点，固定 `Box/CartonBody`。替换纸盒时请同步更新这两项坐标以及固定关节的箱体目标。四片盖的角度限位、弹簧刚度和阻尼可在 `/Carton/Hinges` 下调整。检查内盖时，先打开并保持两片外盖，给内盖留出翻转空间。
- **文件布局**　沿用上述 USD 文件名和根节点，可以直接替换资产文件。若更改文件名或根节点，请同时更新主场景中 `Robot/G2` 或 `Workcell/Box` 的 USD Reference。资产均使用米为单位，Z 轴向上。
