// PS Vita sceAudioOut backend for gcn-recomp's portable audio.cpp mixer (48 kHz stereo).
#include "runtime.h"
#include <psp2/audioout.h>
#include <psp2/kernel/threadmgr.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

void audio_render(int16_t* out, int frames);

static std::atomic<bool> g_audio_run{false};
static constexpr int kVitaAudioFrames = 256;
static constexpr int kVitaAudioBufs = 3;
// Exact 20 Hz sine at 48 kHz (period = 2400 samples, 0 DC offset, -56.7 dBFS peak / -59.7 dBFS RMS).
// Passes through the Vita WM1803E DAC passband (unlike 24 kHz Nyquist which the DAC LPF nulls to 0)
// and stays above the Slim Class-D speaker amp auto-mute threshold while remaining completely
// inaudible on both the 10mm Vita speakers (~350 Hz cutoff) and headphones (>30 dB below ISO 226
// 20 Hz hearing threshold).
static constexpr int kKeepalivePeriod = 2400;
static constexpr float kKeepaliveAmp = 48.0f;

static int vita_audio_thread(SceSize, void*) {
    int port = sceAudioOutOpenPort(
        SCE_AUDIO_OUT_PORT_TYPE_MAIN,
        kVitaAudioFrames,
        48000,
        SCE_AUDIO_OUT_MODE_STEREO);
    if (port < 0) {
        fprintf(stderr, "[audio_vita] sceAudioOutOpenPort failed: 0x%08X\n", port);
        return 0;
    }
    fprintf(stderr, "[audio_vita] port=%d opened (48kHz stereo, %dx%d frames, prio=64)\n",
            port, kVitaAudioBufs, kVitaAudioFrames);

    int vols[2] = {SCE_AUDIO_VOLUME_0DB, SCE_AUDIO_VOLUME_0DB};
    sceAudioOutSetVolume(port, (SceAudioOutChannelFlag)(SCE_AUDIO_VOLUME_FLAG_L_CH | SCE_AUDIO_VOLUME_FLAG_R_CH), vols);

    int16_t keepalive_lut[kKeepalivePeriod];
    for (int i = 0; i < kKeepalivePeriod; ++i) {
        constexpr float kTwoPi = 6.28318530717958647692f;
        keepalive_lut[i] = (int16_t)lroundf(kKeepaliveAmp * sinf(kTwoPi * (float)i / (float)kKeepalivePeriod));
    }
    int ka_phase = 0;

    alignas(64) int16_t buf[kVitaAudioBufs][kVitaAudioFrames * 2];
    memset(buf, 0, sizeof(buf));
    int cur = 0;

    while (g_audio_run.load(std::memory_order_relaxed)) {
        audio_render(buf[cur], kVitaAudioFrames);
        int16_t* p = buf[cur];
        for (int i = 0; i < kVitaAudioFrames; ++i) {
            const int32_t ka = keepalive_lut[ka_phase];
            if (++ka_phase == kKeepalivePeriod) ka_phase = 0;
            int32_t l = (int32_t)p[2 * i] + ka;
            int32_t r = (int32_t)p[2 * i + 1] + ka;
            if (l > 32767) l = 32767; else if (l < -32768) l = -32768;
            if (r > 32767) r = 32767; else if (r < -32768) r = -32768;
            p[2 * i]     = (int16_t)l;
            p[2 * i + 1] = (int16_t)r;
        }
        sceAudioOutOutput(port, buf[cur]);
        cur = (cur + 1) % kVitaAudioBufs;
    }

    sceAudioOutReleasePort(port);
    return 0;
}

void audio_open() {
    if (g_audio_run.exchange(true)) return;
    // Priority 64 (0x40): higher than guest/frontend/render threads so audio never starves,
    // while keeping SCE_KERNEL_CPU_MASK_USER_ALL so VitaOS scheduling stays healthy.
    SceUID th = sceKernelCreateThread("pokechan_audio", vita_audio_thread, 0x40,
                                      64 * 1024, 0, SCE_KERNEL_CPU_MASK_USER_ALL, nullptr);
    if (th >= 0) {
        sceKernelStartThread(th, 0, nullptr);
    } else {
        fprintf(stderr, "[audio_vita] sceKernelCreateThread failed: 0x%08X\n", th);
        g_audio_run.store(false);
    }
}

void audio_close() {
    g_audio_run.store(false);
}
