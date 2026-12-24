// PS Vita sceAudioOut backend for gcn-recomp's portable audio.cpp mixer (48 kHz stereo).
#include "runtime.h"
#include <psp2/audioout.h>
#include <psp2/kernel/threadmgr.h>
#include <atomic>
#include <cstdint>
#include <cstring>

void audio_render(int16_t* out, int frames);

static std::atomic<bool> g_audio_run{false};
static constexpr int kVitaAudioFrames = 512;
static constexpr int kVitaAudioBufs = 3;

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

    int16_t buf[kVitaAudioBufs][kVitaAudioFrames * 2];
    memset(buf, 0, sizeof(buf));
    int cur = 0;

    while (g_audio_run.load(std::memory_order_relaxed)) {
        audio_render(buf[cur], kVitaAudioFrames);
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
