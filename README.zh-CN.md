# MultiCamRecord

[English](README.md)

面向 **PCO.edge 4.2 / 5.5 USB** 科学级相机的多视角同步采集（`Recorder`）、回放导出（`Inspector`）与三维重建一致性审计（`analyze`）软件包。

## 安装与 CLI 命令

```powershell
pip install -e .
multicam -h
multicam recorder
multicam inspector [session.zarr]
multicam analyze <session.zarr>
```

## 核心特性

1. **纯净打包与工作区（Workspace）管理**
   - 机架参数默认保存在 `~/.multicam_record/rig.toml`，支持一键导入/导出 TOML。
   - 选定的录制根目录（默认 `~/MultiCamData`）即工作区，统一下辖 `[<prefix>_]<YYYYMMDD_HHMMSS>.zarr` 录制会话、`snapshots/` 实时截图以及 `logs/` 滚动诊断日志与一键 `.zip` 诊断包。
2. **四种同步模式（默认纯硬件菊花链主从同步）**
   - **Daisy Chain（链首 FPGA 内触发主钟 + 后级 SMA 跟随）**：链首相机运行于 `auto sequence` 硬件晶振控拍模式，通过 `SMA #4 (Status Expos)` 直驱后级 `SMA #1 (Exp Trig In)`，USB 仅负责启停与收图，支持一键自动探测串联拓扑。
   - **Software（工作站软件同步）**：精确纳秒锁相网格并发触发，逐帧记录 `trigger_id`。
   - **External（外部 Pico GPIO 同步）**：配套 [`firmware/pico`](firmware/pico/README.zh-CN.md) 五路 PIO 脉冲固件（`GP1–GP5`）。
   - **Independent（独立内触发）**：各相机按独立帧率自动计算曝光与硬件延迟预算。
3. **面向数小时长录的 Zarr v3 Sharding 存储**
   - 图像采用外层 `shards=(128, H, W)` + 内层 `chunks=(4, H, W)` 整分片对齐一次性写入（`1.0×` 零写放大），双机 8 小时录制仅产生约 `1.36 万` 个文件，同时保留 4 帧粒度的随机快速读取。
4. **多视角三维重建一致性分析（`multicam analyze`）**
   - 自动核查跨机位几何/曝光参数与曝光中心时刻差、下标直读安全性（`DIRECT_INDEX_SAFE`）、剥离晶振频差后的微秒级同步残差、丢帧归因与全视角可三角化完备率、以及 `1 s / 60 s` 窗口匀速性，默认直接覆盖生成 `<session.zarr>/analysis.json` 与四联图 `<session.zarr>/analysis.png`。

## 数据存储结构（Data Schema · Zarr v3）

```text
[<prefix>_]<YYYYMMDD_HHMMSS>.zarr/
├── zarr.json                     # 根属性: schema_version=1, sync_mode, target_fps,
│                                 # period_us, pulses_sent, shard_frames=128, chunk_frames=4, ...
├── session_diag.json             # 录制结束自动生成的瞬时健康摘要 (<30 KB)
├── analysis.json                 # `multicam analyze` 生成/覆盖的完整离线审计数据
├── analysis.png                  # `multicam analyze` 生成/覆盖的多机位四联诊断图
└── cameras/
    ├── zarr.json
    └── <view_name>/              # 如 cam1, cam2, ...
        ├── zarr.json             # 单机属性: serial, model, roi, binning, bits, black/white/gamma,
        │                         # effective_exposure_ms, effective_delay_ms, committed, ...
        ├── frames/               # uint16 | uint8, shape=(T, H, W), shards=(128, H, W),
        │   ├── zarr.json         # 内层 chunks=(4, H, W), Zstd(level=1)
        │   └── c/<s_idx>/0/0
        ├── hardware_time_ns/     # int64, shape=(T,), chunks=(65536,), fill=-1, Zstd(level=1)
        │   ├── zarr.json         # 相机硬件日历时间戳 (ns)
        │   └── c/<c_idx>
        ├── host_monotonic_ns/    # int64, shape=(T,), chunks=(65536,), fill=-1, Zstd(level=1)
        │   ├── zarr.json         # 主机单调时钟接收戳 (ns)
        │   └── c/<c_idx>
        ├── camera_frame_id/      # int32, shape=(T,), chunks=(65536,), fill=-1, Zstd(level=1)
        │   ├── zarr.json         # 相机硬件自增帧序号 (1-based)
        │   └── c/<c_idx>
        └── trigger_id/           # int32, shape=(T,), chunks=(65536,), fill=-1, Zstd(level=1)
            ├── zarr.json         # 全局同步脉冲序号 (1..N; Independent 模式为 -1)
            └── c/<c_idx>
```

## 基础模块测试

```powershell
python -m unittest discover -s tests -v
```

## 开源协议

本项目基于 [GNU General Public License v3.0](LICENSE)（`GPL-3.0-only`）发布。
