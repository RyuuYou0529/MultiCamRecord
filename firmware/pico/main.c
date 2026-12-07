#include <stdio.h>
#include <string.h>
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "hardware/clocks.h"
#include "hardware/pio.h"
#include "hardware/sync.h"
#include "trigger.pio.h"

#define MIN_PERIOD_US 1000u
#define MAX_PERIOD_US 60000000u
#define MIN_PHASE_US  20u

static uint sm, offset;
static uint32_t total, sent, cur_period, cur_high, cur_mask;
static uint32_t pend_period, pend_high, pend_mask;
static uint64_t last_fall_us;
static bool active, stopping, stop_pushed, has_pending_set, has_mask_pending, shorten_low;
static pio_sm_config config;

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
    unsigned period, high, count, mask;
    char extra;
    service_pio();
    if (!strcmp(line, "PING")) {
        puts("OK MULTICAM5");
    } else if (!strcmp(line, "STATUS")) {
        printf("OK %s %u\n", active ? "RUNNING" : "IDLE", (unsigned)sent);
    } else if (!strcmp(line, "STOP")) {
        request_stop();
        puts("OK STOP");
    } else if (sscanf(line, "START %u %u %u %u %c", &period, &high, &count, &mask, &extra) == 4
               && !active && valid_params(period, high, mask) && count < 0xffffffffu) {
        uint32_t run_count = count ? count : 0xffffffffu;
        pio_interrupt_clear(pio0, 0);
        pio_sm_init(pio0, sm, offset, &config);
        pio_sm_set_pins_with_mask(pio0, sm, 0, 0x3e);
        pio_sm_set_consecutive_pindirs(pio0, sm, 1, 5, true);
        apply_pins(mask);
        pio_sm_put(pio0, sm, high - 3);
        pio_sm_put(pio0, sm, run_count);
        pio_sm_put(pio0, sm, period - high - 12);
        total = run_count;
        sent = 0;
        cur_period = period;
        cur_high = high;
        last_fall_us = time_us_64();
        active = true;
        stopping = stop_pushed = has_pending_set = has_mask_pending = shorten_low = false;
        set_led(true);
        pio_sm_set_enabled(pio0, sm, true);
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
    for (uint pin = 1; pin <= 5; ++pin) {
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
