# MultiCamRecord

[English](README.md)

面向 **PCO.edge 4.2 / 5.5 USB** 科学级相机的多视角同步采集（`Recorder`）与回放导出（`Inspector`）软件包。

## 安装与启动

```powershell
pip install -e .
multicam-recorder
multicam-inspector
```

也可直接通过模块方式启动：

```powershell
python -m multicam_record.gui.recorder
python -m multicam_record.gui.inspector
```

## 核心特性

1. **纯净打包与工作区（Workspace）管理**
   - 机架参数默认保存在用户主目录 `~/.multicam_record/rig.toml`，支持界面一键导入/导出 TOML。
   - 用户选定的录制根目录（默认 `~/MultiCamData`）即工作区，统一下辖 `.zarr` 录制会话、`snapshots/` 实时截图以及 `logs/`（自动轮转运行日志、`sessions/*_diag.json` 录制健康报告与一键导出的 `.zip` 诊断包）。
2. **四种同步模式（默认菊花链同步）**
   - **Daisy Chain（菊花链硬件同步）**：前级 `SMA #4 (Status Expos)` 串联后级 `SMA #1 (Exp Trig In)`，支持一键自动探测串联拓扑与断线/环路诊断。
   - **Software（工作站软件同步）**：高精度相位节拍器并发触发，逐帧记录 `trigger_id`。
   - **External（外部 Pico GPIO 同步）**：配套 [`firmware/pico`](firmware/pico/README.zh-CN.md) 五路 PIO 脉冲固件（`GP1–GP5`）。
   - **Independent（独立内触发）**：各相机按独立帧率自动计算曝光与硬件延迟预算。
3. **传感器自适应配参与实时诊断**
   - 自动居中 ROI 预设（适配 `4.2` 与 `5.5` 不同传感器靶面）、`Mono16`/`Mono8` 窗宽拉伸、内嵌实时直方图、`Live` 模式截图，以及双栏 `Logs` 面板（固定刷新的 `Live Telemetry` + 滚动 `Event Log`）。
4. **宽容对齐与 Zarr v3 存储**
   - 支持会话前缀、RAM 环形缓冲保护与 Zstd 无损压缩；Inspector 自动按脉冲号或物理时间轴对齐回放并导出并排 MP4。

## 基础模块测试

```powershell
python -m unittest discover -s tests -v
```

## 开源协议

本项目基于 [GNU General Public License v3.0](LICENSE)（`GPL-3.0-only`）发布。
