# Pico H trigger

[简体中文](README.zh-CN.md)

Connect GP1–GP5 to the five camera Exposure Trigger inputs (SMA #1), with a separate signal ground per cable. GP1–GP5 are physical pins 2, 4, 5, 6, 7. Example GND pins are 3, 8, 13, 18, 23. Confirm the terminal board labels and the loaded signal levels before recording.

Hold BOOTSEL when connecting the Pico and copy the compiled `build/multicam_trigger.uf2` to its boot volume. The application presents a USB CDC serial port. A single PIO state machine pulses the selected pins together at a nominal 1 MHz instruction clock. Idle and unselected outputs are low, and the onboard LED indicates active pulse generation.

| Command | Response |
| --- | --- |
| `PING` | `OK MULTICAM5` |
| `START period_us high_us count mask` | `OK START`; `count = 0` runs continuously; bit 0 selects GP1 and bit 4 selects GP5 |
| `SET period_us high_us mask` | `OK SET`; updates period, pulse width and active GPIO mask live without stopping |
| `STATUS` | `OK RUNNING sent` or `OK IDLE sent` |
| `STOP` | `OK STOP`; stops cleanly after any active high phase |

Period range 1,000–60,000,000 µs (up to 1,000 Hz; Recorder UI exposes 0.1–1,000 Hz). High and low phases must each be at least 20 µs. `SET` applies GPIO mask changes while outputs are low and updates timing at the pulse boundary (immediately shortening long low intervals when switching to a faster rate). A USB disconnect requests a clean stop while the board remains powered.

To rebuild (`PICO_SDK_PATH` defaults to `~/.pico-sdk/sdk/2.3.1` if unset):

```text
cmake -S firmware/pico -B firmware/pico/build -G Ninja
cmake --build firmware/pico/build
```
