# Pico H 五路实时同步触发

[English](README.md)

GP1–GP5 分别接五台相机的 Exposure Trigger 输入（SMA #1），每条线单独接地。五个信号的物理脚号依次为 2、4、5、6、7。地线可分别接物理脚 3、8、13、18、23。录制前核对端子丝印并测量带载电平。

按住 BOOTSEL 连接 Pico，将编译产物 `build/multicam_trigger.uf2` 复制到启动盘。固件通过 USB CDC 串口通信，使用一个标称 1 MHz 的 PIO 状态机严格同步翻转选中引脚。空闲及未选引脚保持低电平，板载 LED 指示脉冲输出运行状态。

| 指令 | 回复 |
| --- | --- |
| `PING` | `OK MULTICAM5` |
| `START period_us high_us count mask` | `OK START`；`count = 0` 为连续脉冲；掩码最低位选择 GP1，第 4 位选择 GP5 |
| `SET period_us high_us mask` | `OK SET`；运行中无中断实时更新周期、脉宽与输出通道掩码 |
| `STATUS` | `OK RUNNING sent` 或 `OK IDLE sent` |
| `STOP` | `OK STOP`；当前高电平脉冲结束后立即干净停止 |

周期范围 1,000–60,000,000 µs（最高 1,000 Hz；Recorder 界面开放 0.1–1,000 Hz），高、低电平各至少 20 µs。运行中发送 `SET` 时，通道切换仅在低电平区间执行以避免毛刺，周期与脉宽在周期边界无缝生效（从超低频调高频率时会立即截短当前多余低电平等待）。串口断开且板卡仍有供电时会自动停止输出。

重新编译（未设置 `PICO_SDK_PATH` 时默认查找 `~/.pico-sdk/sdk/2.3.1`）：

```text
cmake -S firmware/pico -B firmware/pico/build -G Ninja
cmake --build firmware/pico/build
```
