# Pico H 五路相机同步触发 + GP6 脑电打标

[English](README.md)

- **GP1–GP5**（物理脚 **2、4、5、6、7**）分别接五台相机的 Exposure Trigger 输入（`SMA #1`），每条线单独接相邻地线（如物理脚 **3、13、18、23、28**）。
- **GP6**（物理脚 **9**，紧邻 **GND 物理脚 8**）输出原生 **`3.3 V`** 单次**开始 / 结束同步打标脉冲**给 EEG/EMG 设备（脉宽 `200–1,000,000 µs`，默认 `5,000 µs` = `5 ms`）。`Live` 预览期间（`marker_us = 0`）`GP6` 恒为 `0 V`；`Record` 录制期间由独立状态机 `pio1` 与 `pio0` 第 1 帧上升沿同步拉高（`< 20 ns` 偏差），录制全程保持 `0 V` 不干扰原始波形，定时结束或手动 `STOP` 停机瞬间再输出 1 个等宽的结束打标脉冲。

按住 `BOOTSEL` 连接 Pico，将编译产物 `build/multicam_trigger.uf2` 复制到 `RPI-RP2` 盘。固件通过 USB CDC 串口通信，`pio0` 以标称 1 MHz 时钟严格同步翻转选中的相机触发脚，`pio1` 独立控制 `GP6`。空闲及未选引脚保持低电平，板载 LED 指示触发运行状态。

| 指令 | 回复 |
| --- | --- |
| `PING` | `OK MULTICAM6` |
| `START period_us high_us count mask [marker_us]` | `OK START`；`count = 0` 为连续脉冲；bit 0 = GP1 .. bit 4 = GP5；可选 `marker_us`（`0` 或 `200–1,000,000` µs）开启 `GP6` 首尾打标 |
| `SET period_us high_us mask` | `OK SET`；运行中无中断实时更新周期、脉宽与通道掩码 |
| `STATUS` | `OK RUNNING sent` 或 `OK IDLE sent` |
| `DEBUG` | `OK state=... sent=... total=... period_us=... high_us=... mask=... marker_us=... markers=... span_us=...` |
| `MARKER [pulse_us]` | `OK MARKER pulse_us`；空闲时在 `GP6` 发送单次 `3.3 V` 测试脉冲（默认 `5000` µs） |
| `STOP` | `OK STOP`；当前高电平结束后干净停止（若启用打标则自动发出 `GP6` 结束脉冲） |

周期范围 `1,000–60,000,000 µs`，高、低电平各至少 `20 µs`。串口断开且板卡仍有供电时会自动停止输出。

重新编译（未设置 `PICO_SDK_PATH` 时默认查找 `~/.pico-sdk/sdk/2.3.1`）：

```text
cmake -S firmware/pico -B firmware/pico/build -G Ninja
cmake --build firmware/pico/build
```
