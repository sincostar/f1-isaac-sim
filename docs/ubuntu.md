# Ubuntu 本地启动

仓库原始发布说明使用 Isaac Sim 6.2.0。`tools/run_f1_ubuntu.sh` 提供本地
Ubuntu 启动入口，默认使用仓库同级的 `isaacsim-6.0.1/` 安装，运行 F1、F5、
固定纸箱、标准 RGB-D 策略、种子 7 的一个评估回合。

2026-12-23 已在 Ubuntu 22.04.4、RTX 4070 Ti SUPER 16 GB、驱动 595.112.07、
Isaac Sim 6.0.1 上完成上述无窗口工况。运行编号
`20261223-101328-eeea60`，`success=true`，四片盖合规，碰撞、包络与关节余量
检查均通过，最小关节余量约 5.10°，仿真时间 63.1 秒。首次启动到 `app ready`
约 80 秒。这一结果只覆盖该工况，不代表所有箱型与版本均已验证。

同日通过启动脚本运行 `--gui --camera-hz 2`，运行编号
`20261223-101553-4e0c17`，同样 `success=true`、四片盖合规、所有验收检查通过，
最小关节余量约 5.12°。GUI 和三路 RGB-D/全景回放均已验证。单回合完成后
仿真窗口自动关闭，可在监控页面查看已保存的回放。

```bash
cd /home/test/f1-isaac-sim
bash tools/run_f1_ubuntu.sh --gui
```

指定其他安装位置：

```bash
ISAAC_SIM_ROOT=/path/to/isaac-sim bash tools/run_f1_ubuntu.sh --gui
```

默认不录制回放。保存每仿真秒两组回放画面：

```bash
bash tools/run_f1_ubuntu.sh --gui --camera-hz 2
```

参数附加在默认参数后，可覆盖默认工况。例如运行自由纸箱的稳定策略：

```bash
bash tools/run_f1_ubuntu.sh --gui --f1-policy stabilized --carton-physics free
```

去掉 `--gui` 可无窗口运行，RGB-D 视觉仍需要 GPU。另开终端运行
`python3 monitor.py`，通过 `http://127.0.0.1:8765` 查看进度。最终结果以
`runs/<运行编号>/live.json` 中的 `history[].success` 为准。

## CUDA 动态库冲突

本机终端曾继承 `LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:`，而 Isaac Sim
6.0.1 随附的 PyTorch 是 `2.11.0+cu128`。启动过程中加载系统 CUDA 12.6 的
`libnvJitLink.so.12` 时，会导致随附的 `libcusparse.so.12` 报错：

```text
undefined symbol: __nvJitLinkCreate_12_8, version libnvJitLink.so.12
```

Isaac Sim 随后可能提示 PyTorch 未安装。应先处理动态库冲突。启动脚本通过
`env -u` 清理继承的 `LD_LIBRARY_PATH`、`LD_PRELOAD`、`PYTHONPATH`、
`PYTHONHOME`、`PYTHONEXE`、`CONDA_PREFIX`，再由 Isaac Sim 的 `python.sh`
设置其自身环境。这只影响启动的进程，不修改 shell 配置、系统 CUDA、驱动或
Isaac Sim 安装文件，也不会安装 Python 包。

## 环境检查

```bash
nvidia-smi
/home/test/isaacsim-6.0.1/python.sh -c \
  'import numpy, scipy, cv2, PIL, onnxruntime; print("Dependencies OK")'
python3 tools/verify_snapshot.py
```

ONNX Runtime 必须安装在 Isaac Sim 使用的 Python 环境中；分割模型使用 CPU
推理。原始控制器和资产仍按发布快照校验。其他箱型、自由纸箱或其他 Isaac Sim
版本的效果需要分别运行并检查验收结果。
