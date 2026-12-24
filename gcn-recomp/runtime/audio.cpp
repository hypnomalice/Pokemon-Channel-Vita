// Host audio: mixes the AI DMA stream (32 kHz, from the AX HLE) with DVD streamed
// music (48 kHz DTK ADPCM read from the disc) into 48 kHz stereo.
//
// Everything here is portable. The device that pulls on it is not, so opening it lives
// in a backend beside this file -- audio_sdl.cpp on the desktop, audio_aaudio.cpp on
// Android -- each of which supplies audio_open() and calls audio_render() from whatever
// callback its API hands it.
#include "runtime.h"
#include "hw/dtk.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

uint32_t ai_volume_left();
uint32_t ai_volume_right();
bool ai_stream_playing();
uint32_t ai_stream_rate();
uint32_t ai_dma_sample_rate();
void ai_stream_advance(uint32_t samples);

static constexpr int OUT_RATE = 48000;
// Handed every block that goes to the device, when set: the movie recorder (record.h).
void (*g_audio_tap)(const int16_t* samples, int frames) = nullptr;
void audio_wav_capture(const int16_t* s, int frames);

// ---- AI DMA ring buffer (stereo L,R at dynamic 32 kHz or 48 kHz) ----
static constexpr int MAX_DMA_RATE = 48000;
static int ring_cushion_ms() {
    static const int ms = [] {
        const char* e = getenv("GCN_AUDIO_CUSHION_MS");
#ifdef __vita__
        const int def_ms = 95;
#else
        const int def_ms = 100;
#endif
        return std::clamp(e ? atoi(e) : def_ms, 10, 500);
    }();
    return ms;
}
static size_t ring_cushion_for(uint32_t dma_rate) {
    return (size_t)dma_rate * (size_t)ring_cushion_ms() / 1000u;
}
static size_t ring_limit_for(uint32_t dma_rate) {
    return ring_cushion_for(dma_rate) + (size_t)dma_rate * 100u / 1000u;
}
static std::mutex g_ring_mutex;
static std::vector<int16_t> g_ring(MAX_DMA_RATE * 2);  // 1 second at max DMA rate
static size_t g_ring_r, g_ring_w, g_ring_count;  // in frames
static double g_dma_pos;  // fractional read position for resampling
static bool g_ring_filling = true;  // silent until the cushion is (back) in hand
static double g_ring_avg;  // smoothed fill level, which the resampling rate steers by
static int g_stat_underruns;
static size_t g_stat_min_fill = SIZE_MAX;   // the lowest level a callback found, since asked
static int32_t g_last_l, g_last_r;          // last emitted DMA sample for click-free fade-out/crossfade
static int g_fade_out_rem;                  // remaining fade-out samples on underrun
static int g_fade_in_rem;                   // remaining fade-in samples on resume
static int g_xfade_rem;                     // remaining crossfade samples after overflow trim
static int32_t g_xfade_l, g_xfade_r;        // sample held across overflow crossfade
static constexpr int kFadeSamples = 96;     // ~2 ms at 48 kHz

void audio_push_dma(const int16_t* samples_be, uint32_t frames) {
    std::lock_guard<std::mutex> lk(g_ring_mutex);
    size_t cap = g_ring.size() / 2;
    for (uint32_t i = 0; i < frames; i++) {
        // AX writes interleaved R, L (big endian)
        int16_t r = (int16_t)GCN_BSWAP16((uint16_t)samples_be[2 * i]);
        int16_t l = (int16_t)GCN_BSWAP16((uint16_t)samples_be[2 * i + 1]);
        if (g_ring_count == cap) { g_ring_r = (g_ring_r + 1) % cap; g_ring_count--; }  // drop oldest
        g_ring[2 * g_ring_w] = l;
        g_ring[2 * g_ring_w + 1] = r;
        g_ring_w = (g_ring_w + 1) % cap;
        g_ring_count++;
    }
}

// ---- DTK (DVD streaming ADPCM) ----
DtkState g_dtk;
// --no-music: the stream still runs, decodes and ends as it would, so the game sees
// what it expects of it; only its samples are left out of the mix.
static bool g_music_muted;
void audio_mute_music(bool muted) { g_music_muted = muted; }
std::mutex g_dtk_mutex;

static int16_t adp_decode(int32_t bits, int32_t q, int32_t& h1, int32_t& h2) {
    int32_t hist = 0;
    switch (q >> 4) {
    case 1: hist = h1 * 0x3c; break;
    case 2: hist = h1 * 0x73 - h2 * 0x34; break;
    case 3: hist = h1 * 0x62 - h2 * 0x37; break;
    }
    hist = std::clamp((hist + 0x20) >> 6, -0x200000, 0x1fffff);
    int32_t cur = (((int16_t)(bits << 12) >> (q & 0xf)) << 6) + hist;
    h2 = h1;
    h1 = cur;
    cur >>= 6;
    return (int16_t)std::clamp(cur, -0x8000, 0x7fff);
}

static std::vector<int16_t> g_dtk_buf;  // decoded stereo samples not yet consumed
static size_t g_dtk_buf_pos;
static double g_dtk_pos;  // fractional position for rate conversion

// Decode one 32-byte block (28 stereo samples). Caller holds g_dtk_mutex.
static bool dtk_decode_block() {
    if (!g_dtk.playing || g_dtk.len == 0) return false;
    if (g_dtk.cur >= g_dtk.start + g_dtk.len) {
        if (g_dtk.stop_at_end || g_dtk.next_len == 0) { g_dtk.playing = false; return false; }
        g_dtk.start = g_dtk.cur = g_dtk.next_start;
        g_dtk.len = g_dtk.next_len;
    }
    uint8_t blk[32];
    if (!iso_read(g_dtk.cur, blk, 32)) { g_dtk.playing = false; return false; }
    g_dtk.cur += 32;
    g_dtk_buf.erase(g_dtk_buf.begin(), g_dtk_buf.begin() + g_dtk_buf_pos);
    g_dtk_buf_pos = 0;
    for (int i = 0; i < 28; i++) {
        g_dtk_buf.push_back(adp_decode(blk[4 + i] & 0xF, blk[0], g_dtk.hist[0][0], g_dtk.hist[0][1]));
        g_dtk_buf.push_back(adp_decode(blk[4 + i] >> 4, blk[1], g_dtk.hist[1][0], g_dtk.hist[1][1]));
    }
    return true;
}

// For a frontend's stats: the underruns so far, and the lowest the ring has been, in
// milliseconds, since the last call (-1 if it has been refilling throughout).
void audio_ring_stats(int* underruns, int* min_fill_ms) {
    std::lock_guard<std::mutex> lk(g_ring_mutex);
    const uint32_t dma_rate = ai_dma_sample_rate();
    *underruns = g_stat_underruns;
    *min_fill_ms = g_stat_min_fill == SIZE_MAX ? -1 : (int)(g_stat_min_fill * 1000 / dma_rate);
    g_stat_min_fill = SIZE_MAX;
}

// ---- Mix one buffer ----
//
// Called from the backend's device callback, so it runs on an audio thread with a
// deadline: it takes two short locks and does no allocation beyond the DTK decode's
// amortised growth.
void audio_render(int16_t* out, int frames) {
    // DMA part: resample dynamic AI DMA rate (32 kHz or 48 kHz) -> 48 kHz
    {
        std::lock_guard<std::mutex> lk(g_ring_mutex);
        const uint32_t dma_rate = ai_dma_sample_rate();
        const size_t cushion = ring_cushion_for(dma_rate);
        const size_t limit = ring_limit_for(dma_rate);
        const size_t resume_thresh = std::max<size_t>(cushion / 2u, (size_t)dma_rate * 25u / 1000u);
        size_t cap = g_ring.size() / 2;
        // Far too much buffered means this side stalled. Cut back to the cushion with a
        // short crossfade so trimming excess does not click.
        if (g_ring_count > limit) {
            if (!g_ring_filling && g_ring_count >= 2) {
                g_xfade_l = g_last_l;
                g_xfade_r = g_last_r;
                g_xfade_rem = kFadeSamples;
            }
            size_t drop = g_ring_count - cushion;
            g_ring_r = (g_ring_r + drop) % cap;
            g_ring_count -= drop;
        }
        if (g_ring_filling && g_ring_count >= resume_thresh) {
            g_ring_filling = false;
            g_ring_avg = (double)g_ring_count;
            g_dma_pos = 0;
            g_fade_in_rem = kFadeSamples;
        }
        // Steer resampling gently to keep fill near cushion without audible pitch warble.
        if (!g_ring_filling) g_stat_min_fill = std::min(g_stat_min_fill, g_ring_count);
        g_ring_avg += ((double)g_ring_count - g_ring_avg) * 0.03;
        double err = (g_ring_avg - (double)cushion) / (double)cushion;
        double trim = std::clamp(err * 0.015, -0.005, 0.005);
        const double step = (double)dma_rate / OUT_RATE * (1.0 + trim);
        static const bool stats = getenv("GCN_AXSTATS") != nullptr;
        static int calls;
        if (stats && ++calls % 400 == 0)
            fprintf(stderr, "[ring] rate=%u fill=%zu avg=%.0f trim=%+.3f%% underruns=%d\n",
                    dma_rate, g_ring_count, g_ring_avg, trim * 100, g_stat_underruns);
        for (int i = 0; i < frames; i++) {
            int32_t l = 0, r = 0;
            if (!g_ring_filling && g_ring_count < 2) {
                g_ring_filling = true;
                g_stat_underruns++;
                g_fade_out_rem = kFadeSamples;
            }
            if (!g_ring_filling) {
                size_t a = g_ring_r, b = (g_ring_r + 1) % cap;
                double f = g_dma_pos;
                l = (int32_t)(g_ring[2 * a] * (1.0 - f) + g_ring[2 * b] * f);
                r = (int32_t)(g_ring[2 * a + 1] * (1.0 - f) + g_ring[2 * b + 1] * f);
                g_dma_pos += step;
                while (g_dma_pos >= 1.0 && g_ring_count > 1) {
                    g_dma_pos -= 1.0;
                    g_ring_r = (g_ring_r + 1) % cap;
                    g_ring_count--;
                }
                if (g_fade_in_rem > 0) {
                    int num = kFadeSamples - g_fade_in_rem + 1;
                    l = (l * num) / kFadeSamples;
                    r = (r * num) / kFadeSamples;
                    g_fade_in_rem--;
                } else if (g_xfade_rem > 0) {
                    int w_old = g_xfade_rem;
                    int w_new = kFadeSamples - w_old;
                    l = (g_xfade_l * w_old + l * w_new) / kFadeSamples;
                    r = (g_xfade_r * w_old + r * w_new) / kFadeSamples;
                    g_xfade_rem--;
                }
                g_last_l = l;
                g_last_r = r;
            } else if (g_fade_out_rem > 0) {
                g_fade_out_rem--;
                l = (g_last_l * g_fade_out_rem) / kFadeSamples;
                r = (g_last_r * g_fade_out_rem) / kFadeSamples;
            }
            out[2 * i] = (int16_t)std::clamp(l, -32768, 32767);
            out[2 * i + 1] = (int16_t)std::clamp(r, -32768, 32767);
        }
    }
    // DTK streaming music
    if (ai_stream_playing()) {
        std::lock_guard<std::mutex> lk(g_dtk_mutex);
        const double step = (double)ai_stream_rate() / OUT_RATE;
        int32_t vl = (int32_t)ai_volume_left(), vr = (int32_t)ai_volume_right();
        if (g_music_muted) vl = vr = 0;
        static double counter_frac;
        counter_frac += frames * step;
        uint32_t elapsed = (uint32_t)counter_frac;
        counter_frac -= elapsed;
        for (int i = 0; i < frames; i++) {
            if (g_dtk_buf_pos + 2 > g_dtk_buf.size() && !dtk_decode_block()) break;
            int32_t l = g_dtk_buf[g_dtk_buf_pos], r = g_dtk_buf[g_dtk_buf_pos + 1];
            out[2 * i] = (int16_t)std::clamp(out[2 * i] + l * vl / 255, -32768, 32767);
            out[2 * i + 1] = (int16_t)std::clamp(out[2 * i + 1] + r * vr / 255, -32768, 32767);
            g_dtk_pos += step;
            while (g_dtk_pos >= 1.0) {
                g_dtk_pos -= 1.0;
                g_dtk_buf_pos += 2;
                if (g_dtk_buf_pos + 2 > g_dtk_buf.size() && !dtk_decode_block()) break;
            }
        }
        ai_stream_advance(elapsed);
    }
    audio_wav_capture(out, frames);
    if (g_audio_tap) g_audio_tap(out, frames);
}

static FILE* g_wav;
static uint32_t g_wav_bytes;
static void wav_header(FILE* f, uint32_t data_bytes) {
    auto w32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
    auto w16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
    fseek(f, 0, SEEK_SET);
    fwrite("RIFF", 1, 4, f); w32(36 + data_bytes); fwrite("WAVEfmt ", 1, 8, f);
    w32(16); w16(1); w16(2); w32(OUT_RATE); w32(OUT_RATE * 4); w16(4); w16(16);
    fwrite("data", 1, 4, f); w32(data_bytes);
    fseek(f, 0, SEEK_END);
}
static std::atomic<int> g_vita_wav_state{0}; // 0=idle, 1=recording, 2=ready_to_write
static std::vector<int16_t> g_vita_wav_buf;
static size_t g_vita_wav_pos = 0;
static size_t g_vita_wav_cap = 0;
static std::string g_vita_wav_path;

void audio_vita_start_wav_capture(const char* path, int seconds) {
    if (g_vita_wav_state.load(std::memory_order_acquire) != 0) return;
    size_t frames = (size_t)OUT_RATE * (size_t)std::clamp(seconds, 1, 10);
    g_vita_wav_buf.resize(frames * 2u);
    g_vita_wav_pos = 0;
    g_vita_wav_cap = frames;
    g_vita_wav_path = path ? path : "ux0:data/pokechan/cap_live.wav";
    g_vita_wav_state.store(1, std::memory_order_release);
    fprintf(stderr, "[audio-wav] capture started: %s (%d s, %u frames)\n",
            g_vita_wav_path.c_str(), seconds, (unsigned)frames);
}

void audio_vita_poll_wav_flush() {
    if (g_vita_wav_state.load(std::memory_order_acquire) != 2) return;
    FILE* f = fopen(g_vita_wav_path.c_str(), "wb");
    uint32_t data_bytes = (uint32_t)(g_vita_wav_pos * 4u);
    if (f) {
        wav_header(f, data_bytes);
        fwrite(g_vita_wav_buf.data(), 4, g_vita_wav_pos, f);
        fclose(f);
        fprintf(stderr, "[audio-wav] saved %s (%u frames, %u bytes)\n",
                g_vita_wav_path.c_str(), (unsigned)g_vita_wav_pos, data_bytes);
    } else {
        fprintf(stderr, "[audio-wav] FAILED to open %s\n", g_vita_wav_path.c_str());
    }
    std::vector<int16_t>().swap(g_vita_wav_buf);
    g_vita_wav_pos = 0;
    g_vita_wav_cap = 0;
    g_vita_wav_state.store(0, std::memory_order_release);
}

void audio_wav_capture(const int16_t* s, int frames) {
    if (g_vita_wav_state.load(std::memory_order_acquire) == 1) {
        size_t rem = g_vita_wav_cap - g_vita_wav_pos;
        size_t n = std::min<size_t>((size_t)frames, rem);
        if (n > 0) {
            memcpy(&g_vita_wav_buf[g_vita_wav_pos * 2u], s, n * 4u);
            g_vita_wav_pos += n;
        }
        if (g_vita_wav_pos >= g_vita_wav_cap) {
            g_vita_wav_state.store(2, std::memory_order_release);
        }
    }
    if (!g_wav) return;
    fwrite(s, 4, frames, g_wav);
    g_wav_bytes += frames * 4;
    wav_header(g_wav, g_wav_bytes);
}

// GCN_WAV=<path> records exactly what went to the device. Opened here rather than in a
// backend because it is the mix that is being captured, not the device.
void audio_open_wav() {
    if (const char* p = getenv("GCN_WAV")) { g_wav = fopen(p, "wb"); if (g_wav) wav_header(g_wav, 0); }
}
