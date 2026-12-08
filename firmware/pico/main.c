#include <stdio.h>
#include <string.h>
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "hardware/clocks.h"
#include "hardware/pio.h"
#include "hardware/sync.h"
#include "trigger.pio.h"
#include "marker.pio.h"

#define MIN_PERIOD_US     1000u
#define MAX_PERIOD_US     60000000u
#define MIN_PHASE_US      20u
#define MARKER_PIN        6u
#define MIN_MARKER_US     200u
#define MAX_MARKER_US     1000000u
#define DEFAULT_MARKER_US 5000u

static uint sm, offset;
static uint sm_marker, offset_marker;
static uint32_t total, sent, cur_period, cur_high, cur_mask;
static uint32_t cur_marker_us, marker_count;
static uint32_t pend_period, pend_high, pend_mask;
static uint64_t last_fall_us, marker_start_us, marker_end_us;
static bool active, stopping, stop_pushed, has_pending_set, has_mask_pending, shorten_low;
static pio_sm_config config;
static pio_sm_config config_marker;

static inline void set_led(bool on) {
#ifdef PICO_DEFAULT_LED_PIN
    gpio_put(PICO_DEFAULT_LED_PIN, on);
#else
    (void)on;
#endif
}

static void apply_pins(uint32_t mask) {
    for (uint i = 0; i < 5; ++i)
        gpio_set_function(i + 1, (mask & (1u << i)) ? GPIO_FUNC_PIO0 : GPIO_FUNC_SIO);
    cur_mask = mask;
}

static bool valid_params(unsigned period, unsigned high, unsigned mask) {
    return period >= MIN_PERIOD_US && period <= MAX_PERIOD_US
        && high >= MIN_PHASE_US && high <= period - MIN_PHASE_US
        && mask >= 1u && mask <= 31u;
}

static bool valid_marker(unsigned marker_us) {
    return marker_us == 0u || (marker_us >= MIN_MARKER_US && marker_us <= MAX_MARKER_US);
}

static void reset_marker_sm(void) {
    pio_sm_set_enabled(pio1, sm_marker, false);
    pio_sm_clear_fifos(pio1, sm_marker);
    pio_sm_init(pio1, sm_marker, offset_marker, &config_marker);
    pio_sm_set_pins_with_mask(pio1, sm_marker, 0, 1u << MARKER_PIN);
    pio_sm_set_consecutive_pindirs(pio1, sm_marker, MARKER_PIN, 1, true);
    gpio_set_function(MARKER_PIN, GPIO_FUNC_PIO1);
}

static void emit_marker_pulse(uint32_t pulse_us) {
    if (pulse_us < MIN_MARKER_US || pulse_us > MAX_MARKER_US)
        return;
    pio_sm_set_enabled(pio1, sm_marker, true);
    if (!pio_sm_is_tx_fifo_full(pio1, sm_marker))
        pio_sm_put(pio1, sm_marker, pulse_us - 2u);
}

static void drain_rx(void) {
    while (!pio_sm_is_rx_fifo_empty(pio0, sm)) {
        sent = total - pio_sm_get(pio0, sm);
        last_fall_us = time_us_64();
        shorten_low = false;
    }
}

static void service_pio(void) {
    if (!active) return;
    bool done = pio_interrupt_get(pio0, 0);
    drain_rx();
    if (done) {
        pio_sm_set_enabled(pio0, sm, false);
        drain_rx();
        pio_sm_clear_fifos(pio0, sm);
        pio_interrupt_clear(pio0, 0);
        if (cur_marker_us > 0u && sent > 0u) {
            emit_marker_pulse(cur_marker_us);
            marker_end_us = time_us_64() + 9u;
            marker_count++;
        }
        active = stopping = stop_pushed = has_pending_set = has_mask_pending = shorten_low = false;
        set_led(false);
        return;
    }
    if (stopping) {
        if (!stop_pushed) {
            pio_sm_set_enabled(pio0, sm, false);
            uint rel_pc = pio_sm_get_pc(pio0, sm) - offset;
            if (rel_pc < trigger_offset_pulse || rel_pc == trigger_offset_low) {
                drain_rx();
                pio_sm_clear_fifos(pio0, sm);
                pio_sm_put(pio0, sm, 0);
                pio_sm_put(pio0, sm, 0);
                if (rel_pc == trigger_offset_low)
                    pio_sm_exec(pio0, sm, pio_encode_set(pio_x, 0));
                stop_pushed = true;
            }
            pio_sm_set_enabled(pio0, sm, true);
        }
        return;
    }
    if (has_mask_pending) {
        pio_sm_set_enabled(pio0, sm, false);
        uint rel_pc = pio_sm_get_pc(pio0, sm) - offset;
        if (rel_pc < trigger_offset_pulse || rel_pc >= trigger_offset_post_high) {
            apply_pins(pend_mask);
            has_mask_pending = false;
        }
        pio_sm_set_enabled(pio0, sm, true);
    }
    if (has_pending_set && !has_mask_pending) {
        if (pio_sm_is_tx_fifo_empty(pio0, sm)) {
            uint32_t irq = save_and_disable_interrupts();
            pio_sm_put(pio0, sm, pend_high - 3);
            pio_sm_put(pio0, sm, pend_period - pend_high - 12);
            restore_interrupts(irq);
            if (pend_period < cur_period)
                shorten_low = true;
            cur_period = pend_period;
            cur_high = pend_high;
            has_pending_set = false;
        } else {
            pio_sm_set_enabled(pio0, sm, false);
            if (pio_sm_get_pc(pio0, sm) - offset == trigger_offset_low) {
                drain_rx();
                pio_sm_clear_fifos(pio0, sm);
                pio_sm_put(pio0, sm, pend_high - 3);
                pio_sm_put(pio0, sm, pend_period - pend_high - 12);
                shorten_low = true;
                cur_period = pend_period;
                cur_high = pend_high;
                has_pending_set = false;
            }
            pio_sm_set_enabled(pio0, sm, true);
        }
    }
    if (shorten_low && !has_pending_set) {
        uint64_t target_low = cur_period - cur_high;
        if (time_us_64() - last_fall_us >= target_low) {
            pio_sm_set_enabled(pio0, sm, false);
            if (pio_sm_get_pc(pio0, sm) - offset == trigger_offset_low)
                pio_sm_exec(pio0, sm, pio_encode_set(pio_x, 0));
            shorten_low = false;
            pio_sm_set_enabled(pio0, sm, true);
        }
    }
}

static void request_stop(void) {
    if (active && !stopping) {
        stopping = true;
        stop_pushed = false;
        has_pending_set = false;
        has_mask_pending = false;
        shorten_low = false;
        service_pio();
    }
}

static void command(const char *line) {
    unsigned period, high, count, mask, marker_us = 0;
    char extra;
    service_pio();
    if (!strcmp(line, "PING")) {
        puts("OK MULTICAM6");
    } else if (!strcmp(line, "STATUS")) {
        printf("OK %s %u\n", active ? "RUNNING" : "IDLE", (unsigned)sent);
    } else if (!strcmp(line, "DEBUG")) {
        uint64_t span_us = (marker_end_us >= marker_start_us && marker_start_us > 0u)
            ? (marker_end_us - marker_start_us)
            : 0u;
        printf(
            "OK state=%s sent=%u total=%u period_us=%u high_us=%u mask=%u marker_us=%u markers=%u span_us=%llu\n",
            active ? "RUNNING" : "IDLE",
            (unsigned)sent,
            (unsigned)total,
            (unsigned)cur_period,
            (unsigned)cur_high,
            (unsigned)cur_mask,
            (unsigned)cur_marker_us,
            (unsigned)marker_count,
            (unsigned long long)span_us
        );
    } else if (!strcmp(line, "STOP")) {
        request_stop();
        if (active) {
            sleep_us(30);
            service_pio();
        }
        puts("OK STOP");
    } else if (!strcmp(line, "MARKER")) {
        if (active) {
            puts("ERR BUSY");
        } else {
            reset_marker_sm();
            emit_marker_pulse(DEFAULT_MARKER_US);
            printf("OK MARKER %u\n", (unsigned)DEFAULT_MARKER_US);
        }
    } else if (sscanf(line, "MARKER %u %c", &marker_us, &extra) == 1
               && !active && marker_us >= MIN_MARKER_US && marker_us <= MAX_MARKER_US) {
        reset_marker_sm();
        emit_marker_pulse(marker_us);
        printf("OK MARKER %u\n", marker_us);
    } else if (((sscanf(line, "START %u %u %u %u %u %c", &period, &high, &count, &mask, &marker_us, &extra) == 5)
                || (marker_us = 0, sscanf(line, "START %u %u %u %u %c", &period, &high, &count, &mask, &extra) == 4))
               && !active && valid_params(period, high, mask) && valid_marker(marker_us) && count < 0xffffffffu) {
        uint32_t run_count = count ? count : 0xffffffffu;
        pio_interrupt_clear(pio0, 0);
        pio_sm_init(pio0, sm, offset, &config);
        pio_sm_set_pins_with_mask(pio0, sm, 0, 0x3e);
        pio_sm_set_consecutive_pindirs(pio0, sm, 1, 5, true);
        apply_pins(mask);
        pio_sm_put(pio0, sm, high - 3);
        pio_sm_put(pio0, sm, run_count);
        pio_sm_put(pio0, sm, period - high - 12);
        reset_marker_sm();
        if (marker_us > 0u) {
            pio_sm_put(pio1, sm_marker, marker_us - 2u);
        }
        total = run_count;
        sent = 0;
        cur_period = period;
        cur_high = high;
        cur_marker_us = marker_us;
        marker_count = marker_us > 0u ? 1u : 0u;
        marker_end_us = 0u;
        last_fall_us = time_us_64();
        active = true;
        stopping = stop_pushed = has_pending_set = has_mask_pending = shorten_low = false;
        set_led(true);
        uint32_t irq = save_and_disable_interrupts();
        pio_sm_set_enabled(pio0, sm, true);
        if (marker_us > 0u) {
            pio_sm_set_enabled(pio1, sm_marker, true);
            marker_start_us = time_us_64() + 9u;
        } else {
            marker_start_us = 0u;
        }
        restore_interrupts(irq);
        puts("OK START");
    } else if (sscanf(line, "SET %u %u %u %c", &period, &high, &mask, &extra) == 3
               && active && !stopping && valid_params(period, high, mask)) {
        pend_period = period;
        pend_high = high;
        pend_mask = mask;
        has_mask_pending = (mask != cur_mask);
        if (!pio_sm_is_tx_fifo_empty(pio0, sm) || period != cur_period || high != cur_high)
            has_pending_set = true;
        service_pio();
        puts("OK SET");
    } else {
        puts("ERR COMMAND");
    }
}

int main(void) {
    for (uint pin = 1; pin <= 6; ++pin) {
        gpio_init(pin);
        gpio_put(pin, false);
        gpio_set_dir(pin, GPIO_OUT);
    }
#ifdef PICO_DEFAULT_LED_PIN
    gpio_init(PICO_DEFAULT_LED_PIN);
    gpio_put(PICO_DEFAULT_LED_PIN, false);
    gpio_set_dir(PICO_DEFAULT_LED_PIN, GPIO_OUT);
#endif
    sm = pio_claim_unused_sm(pio0, true);
    offset = pio_add_program(pio0, &trigger_program);
    config = trigger_program_get_default_config(offset);
    sm_config_set_set_pins(&config, 1, 5);
    sm_config_set_mov_status(&config, STATUS_TX_LESSTHAN, 2);
    sm_config_set_clkdiv(&config, clock_get_hz(clk_sys) / 1000000.0f);

    sm_marker = pio_claim_unused_sm(pio1, true);
    offset_marker = pio_add_program(pio1, &marker_program);
    config_marker = marker_program_get_default_config(offset_marker);
    sm_config_set_set_pins(&config_marker, MARKER_PIN, 1);
    sm_config_set_clkdiv(&config_marker, clock_get_hz(clk_sys) / 1000000.0f);
    reset_marker_sm();

    stdio_init_all();
    char line[80];
    uint length = 0;
    bool overflow = false;
    for (;;) {
        service_pio();
        if (!stdio_usb_connected()) {
            request_stop();
            length = 0;
            overflow = false;
            sleep_ms(1);
            continue;
        }
        int ch = getchar_timeout_us(active ? 200 : 1000);
        if (ch == '\n') {
            line[length] = 0;
            if (overflow) puts("ERR LINE");
            else command(line);
            length = 0;
            overflow = false;
        } else if (ch >= 0 && ch != '\r') {
            if (length < sizeof(line) - 1) line[length++] = (char)ch;
            else overflow = true;
        }
    }
}
