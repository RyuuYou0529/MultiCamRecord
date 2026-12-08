# Pico H trigger & EEG/EMG marker

[简体中文](README.zh-CN.md)

- **GP1–GP5** (physical pins **2, 4, 5, 6, 7**) drive up to five camera Exposure Trigger inputs (`SMA #1`), each with its own signal ground (e.g., physical pins **3, 13, 18, 23, 28**).
- **GP6** (physical pin **9**, adjacent to **GND pin 8**) outputs a `3.3 V` single-shot **Start / End sync marker** for external EEG/EMG acquisition (`> 200 µs`, default `5,000 µs`). During live preview (`marker_us = 0`), `GP6` stays strictly low (`0 V`). During recording (`marker_us > 0`), `pio1` raises `GP6` in lockstep (`< 20 ns`) with the Frame #1 rising edge on `GP1–GP5`, remains `0 V` throughout the session, and emits a second `marker_us` rising-edge pulse when acquisition finishes or stops.

Hold `BOOTSEL` when connecting the Pico and copy `build/multicam_trigger.uf2` to the `RPI-RP2` volume. The board exposes a USB CDC serial port. `pio0` pulses the selected camera channels together at a nominal 1 MHz clock, `pio1` drives `GP6`, idle and unselected outputs stay low, and the onboard LED indicates active pulse generation.

| Command | Response |
| --- | --- |
| `PING` | `OK MULTICAM6` |
| `START period_us high_us count mask [marker_us]` | `OK START`; `count = 0` runs continuously; bit 0 = GP1 .. bit 4 = GP5; optional `marker_us` (`0` or `200–1,000,000` µs) enables Start & End pulses on `GP6` |
| `SET period_us high_us mask` | `OK SET`; updates period, pulse width and active GPIO mask live without stopping |
| `STATUS` | `OK RUNNING sent` or `OK IDLE sent` |
| `DEBUG` | `OK state=... sent=... total=... period_us=... high_us=... mask=... marker_us=... markers=... span_us=...` |
| `MARKER [pulse_us]` | `OK MARKER pulse_us`; emits one `3.3 V` test pulse on `GP6` while idle (`200–1,000,000` µs, default `5000`) |
| `STOP` | `OK STOP`; stops cleanly after any active high phase (and emits the `GP6` End marker when enabled) |

Period range: `1,000–60,000,000 µs`. High and low phases must each be at least `20 µs`. A USB disconnect requests a clean stop while the board remains powered.

To rebuild (`PICO_SDK_PATH` defaults to `~/.pico-sdk/sdk/2.3.1` if unset):

```text
cmake -S firmware/pico -B firmware/pico/build -G Ninja
cmake --build firmware/pico/build
```
