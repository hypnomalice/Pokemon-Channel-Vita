// External Interface: IPL device (SRAM / RTC / UART). Memory cards: not present (yet).
#include "../runtime.h"
#include "../platform.h"
#include <ctime>
#include <memory>
#include "memcard.h"

static std::unique_ptr<MemCard> g_card_a;

struct ExiChannel {
    uint32_t csr, mar, len, cr, data;
};
static ExiChannel g_exi[3];

// ---- IPL device (channel 0, CS1) ----
static uint8_t g_sram[64];
static bool g_sram_dirty;
static uint32_t g_ipl_addr;
static bool g_ipl_have_cmd;
static uint32_t g_ipl_pos;
static uint32_t g_rtc_write_val;
static bool g_rtc_written;
static int64_t g_rtc_boot_local_sec;
static int64_t g_rtc_offset_sec;
static std::string g_sram_path;
static std::string g_rtc_offset_path;
static std::string g_uart_line;

static bool sram_checksum_valid(const uint8_t s[64]) {
    uint16_t sum = 0, inv = 0;
    for (int i = 0x0C; i < 0x14; i += 2) {
        uint16_t w = (uint16_t)((s[i] << 8) | s[i + 1]);
        sum += w;
        inv += (uint16_t)~w;
    }
    uint16_t s0 = (uint16_t)((s[0] << 8) | s[1]);
    uint16_t s1 = (uint16_t)((s[2] << 8) | s[3]);
    return s0 == sum && s1 == inv;
}

static void sram_save() {
    if (g_sram_path.empty()) return;
    FILE* f = fopen(g_sram_path.c_str(), "wb");
    if (!f) return;
    fwrite(g_sram, 1, sizeof(g_sram), f);
    fclose(f);
}

static void rtc_offset_save() {
    if (g_rtc_offset_path.empty()) return;
    FILE* f = fopen(g_rtc_offset_path.c_str(), "wb");
    if (!f) return;
    fwrite(&g_rtc_offset_sec, sizeof(g_rtc_offset_sec), 1, f);
    fclose(f);
}

static void sram_init() {
    memset(g_sram, 0, sizeof(g_sram));
    // counter_bias = 0, display_offset_h = 0, ntd = 0, lang = 0 (English), flags = stereo|...
    g_sram[0x13] = 0x2C;
    // OSSramEx: flashID[2][12] at 0x14 (zero), flashIDCheckSum[2] at 0x3A must equal ~sum(flashID).
    g_sram[0x3A] = 0xFF;
    g_sram[0x3B] = 0xFF;
    uint16_t sum = 0, inv = 0;
    for (int i = 0x0C; i < 0x14; i += 2) {
        uint16_t w = (uint16_t)((g_sram[i] << 8) | g_sram[i + 1]);
        sum += w;
        inv += (uint16_t)~w;
    }
    g_sram[0] = sum >> 8; g_sram[1] = (uint8_t)sum;
    g_sram[2] = inv >> 8; g_sram[3] = (uint8_t)inv;

    if (!g_sram_path.empty()) {
        FILE* f = fopen(g_sram_path.c_str(), "rb");
        if (f) {
            uint8_t buf[64];
            if (fread(buf, 1, sizeof(buf), f) == sizeof(buf) && sram_checksum_valid(buf)) {
                memcpy(g_sram, buf, sizeof(g_sram));
            }
            fclose(f);
        }
    }
    // Verify and repair OSSramEx flashIDCheckSum[0..1] at 0x3A..0x3B so CARDMount/DoMount
    // never fails with CARD_RESULT_IOERROR (-5).
    bool sram_fixed = false;
    for (int ch = 0; ch < 2; ch++) {
        uint8_t fsum = 0;
        for (int i = 0; i < 12; i++) fsum = (uint8_t)(fsum + g_sram[0x14 + ch * 12 + i]);
        uint8_t want = (uint8_t)~fsum;
        if (g_sram[0x3A + ch] != want) {
            g_sram[0x3A + ch] = want;
            sram_fixed = true;
        }
    }
    if (sram_fixed) sram_save();
}

// The RTC runs on guest time from a base the frontend sets (the input log's start time
// on a replay, the wall clock otherwise), so a replay sees the recording's calendar.
static time_t g_rtc_base;
void rtc_set_base(time_t utc) { g_rtc_base = utc; }

static int64_t rtc_base_local_sec() {
    if (g_rtc_base) {
        return (int64_t)g_rtc_base + (int64_t)plat_utc_offset_seconds() - 946684800LL;
    }
    return g_rtc_boot_local_sec;
}

static uint32_t rtc_now() {
    // seconds since 2000-01-01 00:00:00 local time
    int64_t sec = rtc_base_local_sec() + (int64_t)(now_ticks() / TB_FREQ) + g_rtc_offset_sec;
    return sec > 0 ? (uint32_t)sec : 0u;
}

uint64_t exi_boot_start_time_ticks() {
    int32_t counter_bias = (int32_t)(((uint32_t)g_sram[0x0C] << 24) |
                                     ((uint32_t)g_sram[0x0D] << 16) |
                                     ((uint32_t)g_sram[0x0E] << 8)  |
                                      (uint32_t)g_sram[0x0F]);
    int64_t sec = (int64_t)rtc_now() + (int64_t)counter_bias;
    if (sec < 0) sec = 0;
    return (uint64_t)sec * TB_FREQ;
}

static uint8_t ipl_transfer_byte(uint8_t in) {
    if (!g_ipl_have_cmd) {
        g_ipl_addr = (g_ipl_addr << 8) | in;
        if (++g_ipl_pos == 4) { g_ipl_have_cmd = true; g_ipl_pos = 0; g_rtc_write_val = 0; g_rtc_written = false; }
        return 0;
    }
    bool write = g_ipl_addr & 0x80000000u;
    uint32_t addr = g_ipl_addr & 0x7FFFFFFFu;
    uint8_t out = 0;
    if ((addr & 0x7FFFFF00u) == 0x20000000u) {  // RTC
        if (write) {
            if (g_ipl_pos < 4) {
                g_rtc_write_val = (g_rtc_write_val << 8) | in;
                if (g_ipl_pos == 3) g_rtc_written = true;
            }
        } else {
            uint32_t rtc = rtc_now();
            if (g_ipl_pos < 4) out = (uint8_t)(rtc >> (24 - 8 * g_ipl_pos));
        }
    } else if ((addr & 0x7FFFFF00u) == 0x20000100u) {  // SRAM
        uint32_t o = ((addr - 0x20000100u) >> 6) + g_ipl_pos;
        if (o < 64) {
            if (write) { g_sram[o] = in; g_sram_dirty = true; }
            else out = g_sram[o];
        }
    } else if ((addr & 0x7FFFFF00u) == 0x20010000u) {  // UART
        if (write && g_ipl_pos > 0) {  // first byte after cmd is a length/pad byte on some SDKs
            if (in == '\n' || in == '\r') {
                if (!g_uart_line.empty()) LOG(LOG_OS, "UART: %s", g_uart_line.c_str());
                g_uart_line.clear();
            } else if (in) g_uart_line.push_back((char)in);
        }
    } else {
        // ROM (font etc.) - not provided
        if (g_ipl_pos == 0) LOG(LOG_EXI, "IPL ROM read at %08X (unsupported)", addr >> 6);
    }
    g_ipl_pos++;
    return out;
}

static void ipl_deselect() {
    if (g_rtc_written) {
        uint32_t old_rtc = rtc_now();
        int64_t base_now = rtc_base_local_sec() + (int64_t)(now_ticks() / TB_FREQ);
        g_rtc_offset_sec = (int64_t)g_rtc_write_val - base_now;
        int64_t delta_sec = (int64_t)g_rtc_write_val - (int64_t)old_rtc;
        tb_add_offset(delta_sec * (int64_t)TB_FREQ);
        rtc_offset_save();
        g_rtc_written = false;
    }
    if (g_sram_dirty) {
        sram_save();
        g_sram_dirty = false;
    }
    g_ipl_have_cmd = false;
    g_ipl_pos = 0;
    g_ipl_addr = 0;
}

// ---- generic ----
static int selected_device(int ch) {
    uint32_t cs = (g_exi[ch].csr >> 7) & 7;
    if (cs & 1) return 0;
    if (cs & 2) return 1;
    if (cs & 4) return 2;
    return -1;
}

static uint8_t device_byte(int ch, int dev, uint8_t in, bool reading) {
    if (ch == 0 && dev == 1) return ipl_transfer_byte(in);
    if (ch == 0 && dev == 0 && g_card_a) return g_card_a->transfer(in, reading);
    return 0xFF;
}

static void exi_update_irq() {
    bool irq = false;
    for (auto& c : g_exi) {
        if ((c.csr & 0x2) && (c.csr & 0x1)) irq = true;
        if ((c.csr & 0x8) && (c.csr & 0x4)) irq = true;
        if ((c.csr & 0x800) && (c.csr & 0x400)) irq = true;
    }
    pi_set_interrupt(INT_EXI, irq);
}

static void exi_transfer(int ch) {
    ExiChannel& c = g_exi[ch];
    int dev = selected_device(ch);
    uint32_t rw = (c.cr >> 2) & 3;
    if (c.cr & 2) {  // DMA
        uint8_t* p = phys_ptr(c.mar);
        for (uint32_t i = 0; i < c.len; i++) {
            uint8_t o = device_byte(ch, dev, rw == 1 ? p[i] : 0, rw != 1);
            if (rw == 0) p[i] = o;
        }
        c.mar += c.len;
        c.len = 0;
    } else {
        uint32_t n = ((c.cr >> 4) & 3) + 1;
        uint32_t result = 0;
        for (uint32_t i = 0; i < n; i++) {
            uint8_t in = (uint8_t)(c.data >> (24 - 8 * i));
            uint8_t o = device_byte(ch, dev, rw != 0 ? in : 0, rw != 1);
            result |= (uint32_t)o << (24 - 8 * i);
        }
        if (rw != 1) c.data = result;
    }
    c.cr &= ~1u;
    c.csr |= 0x8;  // TCINT
    exi_update_irq();
}

const char* g_save_dir;
// Set before boot to use a specific card file instead of <save dir>/memcard_a.raw. A replay
// points this at its scratch copy of the logged run's card.
const char* g_memcard_path;

void exi_init() {
    const std::string dir = g_save_dir ? std::string(g_save_dir) : std::string("saves");
    plat_make_dirs(dir);
    g_sram_path = dir + "/sram.bin";
    g_rtc_offset_path = dir + "/rtc_offset.bin";
    g_rtc_boot_local_sec = plat_local_seconds_since_2000();
    g_rtc_offset_sec = 0;
    if (FILE* f = fopen(g_rtc_offset_path.c_str(), "rb")) {
        int64_t off = 0;
        if (fread(&off, sizeof(off), 1, f) == 1) g_rtc_offset_sec = off;
        fclose(f);
    }
    sram_init();
    LOG(LOG_OS, "RTC local_sec_since_2000=%lld offset=%lld",
        (long long)g_rtc_boot_local_sec, (long long)g_rtc_offset_sec);
    const std::string path = g_memcard_path ? std::string(g_memcard_path)
                           : dir + "/memcard_a.raw";
    g_card_a = std::make_unique<MemCard>(path, 16u, &g_sram[0x14]);
}

void exi_poll_memcard(bool force) {
    if (g_card_a) g_card_a->poll_flush(force);
}

uint32_t exi_read32(uint32_t off) {
    int ch = off / 0x14;
    if (ch > 2) return 0;
    ExiChannel& c = g_exi[ch];
    switch (off % 0x14) {
    case 0x00: {
        uint32_t v = c.csr & ~0x1000u;
        if (ch == 0 && g_card_a) v |= 0x1000;  // EXT: memory card inserted in slot A
        // EXT: device attached. Channel 0/1 memory cards: absent. Channel 2 (AD16): absent.
        return v;
    }
    case 0x04: return c.mar;
    case 0x08: return c.len;
    case 0x0C: return c.cr;
    case 0x10: return c.data;
    }
    return 0;
}

void exi_write32(uint32_t off, uint32_t v) {
    int ch = off / 0x14;
    if (ch > 2) return;
    ExiChannel& c = g_exi[ch];
    switch (off % 0x14) {
    case 0x00: {
        int old_dev = selected_device(ch);
        uint32_t clr = v & (0x2 | 0x8 | 0x800);
        uint32_t keep = c.csr & (0x2 | 0x8 | 0x800 | 0x2000);
        keep &= ~clr;
        c.csr = (v & ~(0x2u | 0x8u | 0x800u | 0x1000u)) | keep;
        int new_dev = selected_device(ch);
        if (old_dev != new_dev && ch == 0 && old_dev == 1) ipl_deselect();
        if (new_dev == 1 && ch == 0 && old_dev != 1) ipl_deselect();
        if (ch == 0 && g_card_a && old_dev != new_dev) {
            if (old_dev == 0 && g_card_a->deselect()) {
                // Card signals completion of erase/program via its EXI interrupt.
                event_schedule_in(TB_FREQ / 2000, [] { g_exi[0].csr |= 0x2; exi_update_irq(); });
            }
            if (new_dev == 0) g_card_a->select();
        }
        exi_update_irq();
        break;
    }
    case 0x04: c.mar = v & 0x03FFFFE0; break;
    case 0x08: c.len = v & 0x03FFFFE0; break;
    case 0x0C:
        if (!(ch == 0 && selected_device(ch) == 1))
            LOG(LOG_EXI, "EXI ch%d dev%d xfer cr=%02X data=%08X len=%X csr=%08X", ch, selected_device(ch), v & 0x3F, c.data, c.len, c.csr);
        c.cr = v & 0x3F;
        if (v & 1) exi_transfer(ch);
        break;
    case 0x10: c.data = v; break;
    }
}
