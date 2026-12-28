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

## 机器人与相机

运行所需的相机参数随 USD 保存。F1 策略另读取 [关节和末端标定](f1/joint_mapping.json)，G2 的参考初始姿态见 [initial_pose_locked.json](g2/initial_pose_locked.json)。原始厂商 URDF 和网格保留在本地，已生成的 USD 可独立加载。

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
