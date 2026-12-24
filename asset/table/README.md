# 手摇升降桌 · Manual-crank adjustable desk

在 Isaac Sim 中选择 **File → Add Reference**，或把下表中的 USD 拖入场景。下载时请保留同级 [textures/](textures/) 目录。三个高度共用一套胡桃木纹理，根节点均为 `/Table`。每份 USD 是固定高度的静态碰撞模型，手摇把手用于外观展示。

| 桌面高度 | USD 文件 | 用途 |
| --- | --- | --- |
| 605 mm | [table.usd](table.usd) | 默认桌面高度 |
| 722 mm | [table_722mm.usd](table_722mm.usd) | 与现有开箱工位的桌面等高，桌面宽度与原工位不同 |
| 900 mm | [table_900mm.usd](table_900mm.usd) | 高位伸展状态 |

| 605 mm 默认高度 | 722 mm 工位等高 | 900 mm 高位 |
| :---: | :---: | :---: |
| [![605 mm 手摇升降桌 Isaac Sim 渲染预览](previews/table_605mm.png)](table.usd) | [![722 mm 手摇升降桌 Isaac Sim 渲染预览](previews/table_722mm.png)](table_722mm.usd) | [![900 mm 手摇升降桌 Isaac Sim 渲染预览](previews/table_900mm.png)](table_900mm.usd) |

预览图由 Isaac Sim 6.2.0 加载对应 USD 后使用 Replicator 实际渲染。点击图片可直接打开相应 USD 资产。重新生成预览时，在仓库根目录运行：

```powershell
$sim = 'C:\path\to\isaac-sim-6.2.0\python.bat'
& $sim .\asset\render_table_previews.py
```

## Asset specifications

Reference `table.usd` into an Isaac Sim 6.2 stage. The binary USD has `/Table` as its default prim and uses meters, kilograms, and Z-up. Keep `textures/` next to the USD when moving the asset. The three 2048 × 1024 walnut maps are resolved relative to the USD.

The default tabletop measures **1200 × 600 × 15 mm**, with **R50 mm** plan corners, a 1.2 mm edge bevel, and a flat work surface at **Z = 0.605 m**. The origin is at floor level under the tabletop center. **+X** points to the right-hand crank, **−Y** faces the user or robot, and **+Z** points up. The glides contact the floor at **Z = 0**.

| Path relative to `/Table` | Contents |
| --- | --- |
| `Geometry/LowerFrame` | Fixed T-feet, rounded caps, glides, outer tubes, and collars |
| `Geometry/UpperFrame` | Tabletop, folded mounting brackets, inner tubes, walnut apron, sync rod, and crank |
| `Colliders/Tabletop` | Hidden rounded convex tabletop collider with its support plane at the specified height |
| `Looks` | USD Preview Surface walnut, powder-coated steel, molded plastic, and chrome materials |
| `PhysicsMaterials` | Wood, steel, and rubber contact materials |

The desk is a static PhysX asset. The tabletop contact material uses 0.45 static friction, 0.35 dynamic friction, and 0.05 restitution. Height is set when generating the asset. The inner tubes retain their length and slide inside the fixed outer tubes with at least 100 mm overlap.

## Generate a height variant

Run the [generator](../build_table.py) from the repository root. Set `$sim` to your Isaac Sim Python launcher. The generator uses the bundled OpenUSD libraries without starting Kit.

```powershell
$sim = 'C:\path\to\isaac-sim-6.2.0\python.bat'
& $sim asset\build_table.py
& $sim asset\build_table.py --height-mm 722 --output C:\path\to\table_722mm.usd
& $sim asset\build_table.py --height-m 0.900 --output C:\path\to\table_900mm.usd
```

Use either `--height-mm` or `--height-m`. The travel range is **595–902 mm** with the default 15 mm tabletop. Sync coupler clearance sets the lower limit, and 100 mm of tube overlap sets the upper limit. Both limits move with tabletop thickness. Options `--length-mm`, `--width-mm`, `--thickness-mm`, and `--corner-radius-mm` change the tabletop dimensions. The generator writes the walnut maps next to the selected output and reuses them on later builds. Use `--force-textures` to regenerate the same maps.
