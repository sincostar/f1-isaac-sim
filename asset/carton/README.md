# F5、F4、F2S 三维纸箱

[工位与相机](../README.md) · [仿真入口](../../docs/simulation.md) · [回弹参数](../../cap/environment/rebound.json) · [校验清单](../../policies/SHA256SUMS)

## 选箱与下载

三种箱型均采用 6 mm 纸板、四片独立可动盖板和四个旋转铰链。下图使用同一比例，展示预切牛皮纸胶带外观。尺寸为箱身长 × 宽 × 高，不含翘起的盖板。

| F5 | F4 | F2S |
| :---: | :---: | :---: |
| ![F5](../../docs/previews/cartons/f5.jpg) | ![F4](../../docs/previews/cartons/f4.jpg) | ![F2S](../../docs/previews/cartons/f2s.jpg) |
| 400 × 300 × 300 mm | 400 × 300 × 200 mm | 200 × 200 × 150 mm |
| [弹簧版](carton.usd) · [回弹版](../carton_rebound/carton.usda) · [贴图](textures/) | [弹簧版](../carton_f4/carton.usd) · [回弹版](../carton_f4_rebound/carton.usda) · [贴图](../carton_f4/textures/) | [弹簧版](../carton_f2s/carton.usd) · [回弹版](../carton_f2s_rebound/carton.usda) · [贴图](../carton_f2s/textures/) |
| `original` · `f5_rebound` | `f4_original` · `f4_rebound` | `f2s_original` · `f2s_rebound` |

推荐克隆仓库，保留原目录结构。单独迁移时，弹簧版需要同目录的 `textures/`。回弹版还需要相应的 `*_rebound/carton.usda` 和共享目录 [carton_rebound/](../carton_rebound/)，其中包含 [behavior.py](../carton_rebound/behavior.py) 与 [hinges.py](../carton_rebound/hinges.py)。F5 的基础目录沿用 `carton/`。

在 Isaac Sim 中单独打开纸箱时，选中根节点 `/Carton`。在 F1 或 G2 工位中，先在 `Workcell/Box` 节点选择 `cartonModel`，再调整下列三个变体集。交互播放回弹层时需在 Isaac Sim 中允许加载受信任的行为脚本，命令行仿真由运行器逐步驱动铰链。

## 外观、接触与填充

每种箱型都有 7 种外观、4 种接触形状和 3 种填充状态。三个选项独立生效。默认值为 `legacy_plain`、`legacy_contact`、`empty`，沿用原版几何和无贴图外观。

| 无胶带牛皮纸 | 预切牛皮纸胶带 | 透明胶带 |
| :---: | :---: | :---: |
| ![干净纸板](../../docs/previews/cartons/kraft_clean.jpg) | ![牛皮纸胶带](../../docs/previews/cartons/f5.jpg) | ![透明胶带](../../docs/previews/cartons/clear_tape_glare.jpg) |
| `kraft_clean` | `kraft_tape_slit` | `clear_tape_glare` |
| **密集贴标** | **磨损与积灰** | **贴标、磨损与透明胶带** |
| ![贴标](../../docs/previews/cartons/heavy_stickers.jpg) | ![磨损](../../docs/previews/cartons/dusty_worn.jpg) | ![组合外观](../../docs/previews/cartons/stress_adversarial.jpg) |
| `heavy_stickers` | `dusty_worn` | `stress_adversarial` |

预览由 USD 网格、UV 和基础色贴图投影生成，仅用于对比尺寸与图案。透明胶带的反光、纸面法线和粗糙度请在 Isaac Sim 中查看。

| USD 变体集 | 命令行参数 | 选择 |
| --- | --- | --- |
| `cartonAppearance` | `--carton-appearance` | `legacy_plain` 或上图六种外观。`--visual-stress` 仅与 `legacy_plain` 配合使用 |
| `cartonContact` | `--carton-contact` | `legacy_contact` 平板、`tape_tabs` 胶带卷舌、`warped_flaps` 翘曲盖板、`tabs_and_warp` 两者叠加 |
| `cartonContents` | `--carton-contents` | `empty` 空箱、`foam_and_wrap` 白色珍珠棉与红色气泡膜、`kraft_insert` 内盒与牛皮纸垫 |

卷舌与翘曲盖板用随盖运动的刚性凸包表示。填充物的碰撞体固定在箱身上。胶带沿中缝预切，模型不模拟剥离、撕裂或纸板弹塑性变形。

## 贴图布局

每个箱型目录含 28 张 PNG。每种新增外观的四张图分别为 `basecolor`（sRGB）、`normal`、`orm`（红、绿、蓝通道分别为环境遮蔽、粗糙度、金属度）和 `clearcoat`。另有四张 256 × 256 的填充物贴图，位于 `textures/contents/`。主贴图按箱型展开，F5 为 3217 × 4133，F4 为 3217 × 3582，F2S 为 3154 × 1626 像素。

## 运行与校验

在仓库根目录执行，先把 `$sim` 改为本地 Isaac Sim 6.2.0 的 Python 启动器路径。

```powershell
$sim = 'C:\path\to\isaac-sim-6.2.0\python.bat'
& $sim .\tools\verify_snapshot.py --usd
& $sim .\run_cap.py --robot f1 --attempts --carton f4_rebound --carton-appearance heavy_stickers --carton-contact tape_tabs --carton-contents foam_and_wrap --episodes 1 --camera-hz 0 --no-ros-env
```

校验脚本检查两套工位、依赖文件、尺寸与铰链，并逐一组合六个纸箱入口的变体。504 组加载检查不包含完整开箱动作。切换外观和接触条件可能影响感知和开箱成功率，请以对应回合的 `history[].success` 为准。

## 生成与重建

[尺寸生成器](../build_cartons.py) 以 F5 为基础重建 F4、F2S 的基础层和回弹层。[材质生成器](../build_carton_materials.py) 负责外观、接触与填充变体。无参数运行生成器会覆盖对应的标准资产，请在独立副本中重建。自定义箱可另存到新目录。

```powershell
& $sim .\asset\build_carton_materials.py --custom --length-mm 320 --width-mm 240 --height-mm 180 --appearance random --contact tabs_and_warp --contents random --seed 42 --output .\custom\seed42\carton.usd
```

自定义箱旁的 `carton.manifest.json` 记录尺寸、种子和实际选择。自定义尺寸不会自动添加到标准工位或视觉定位器的尺寸表。
