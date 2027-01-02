// GX front end (runs on the guest thread): vertex decoding, XF (transform, lighting,
// texgen) on the CPU, primitive assembly, pixel-state snapshots and EFB copies.
#include "../runtime.h"
#include "../platform.h"
#include "gx.h"
#include "render.h"
#include "texture.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <thread>
#ifdef __vita__
#include <unordered_map>
#endif
#include <unordered_set>
#ifdef __vita__
#include <arm_neon.h>
#include <psp2/kernel/threadmgr.h>
#endif

namespace gx {

std::atomic<uint32_t> g_frames_submitted{0};
static std::unique_ptr<Batch> g_batch;
static uint32_t g_tev_reg[4][2], g_tev_konst[4][2];

// GCN_FRAMETIME=1 prints one line per presented frame with where the guest thread's time
// went: the interval since the last present, how much of it was the GX front end (vertex
// decode, transform and lighting, texture hashing and decoding), the batch's shape, and
// how full the submission queue was -- a full queue means the guest was waiting on the
// renderer, not the other way round. The renderer prints its own line per batch.
static bool frametime_on() {  // on first use: the app sets its environment after static init
    static const bool on = getenv("GCN_FRAMETIME") != nullptr;
    return on;
}
static double g_fe_ms, g_tex_ms;
static uint32_t g_fe_draws;
static std::chrono::steady_clock::time_point g_last_present;
static inline double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
size_t queue_depth();

// ---------------------------------------------------------------------------
// Submission queue
// ---------------------------------------------------------------------------
static std::mutex g_q_mutex;
static std::condition_variable g_q_cv;
static std::deque<std::unique_ptr<Batch>> g_queue;

// A batch holds every vertex of a frame -- around 10 MB during a race -- so the queue
// has to be a hard bound, not a hint. If the renderer is slower than the guest (a
// mobile GPU, say) an advisory wait that queues anyway grows this by tens of megabytes
// a second; on a Quest 3 that reached 3.8 GB and the app was killed by lowmemorykiller.
// It is also latency: when the renderer is the slow stage the queue stays full, and every
// frame shown is as many frames old as it holds, so it holds one (see kFeMaxFrames in
// fifo.cpp).
static constexpr size_t kMaxQueuedBatches = 1;
#ifdef __vita__
static SceUID g_q_item_sema = -1;
static SceUID g_q_space_sema = -1;
static void q_vita_semas_init() {
    if (g_q_item_sema < 0)  g_q_item_sema  = sceKernelCreateSema("gcn_qi", 0, 0, 4, nullptr);
    if (g_q_space_sema < 0) g_q_space_sema = sceKernelCreateSema("gcn_qs", 0, 0, 4, nullptr);
}
#endif

void submit_batch(std::unique_ptr<Batch> b) {
#ifdef __vita__
    q_vita_semas_init();
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(g_q_mutex);
            if (g_queue.size() < kMaxQueuedBatches) {
                g_queue.push_back(std::move(b));
                sceKernelSignalSema(g_q_item_sema, 1);
                return;
            }
        }
        SceUInt to = 2000000;
        if (sceKernelWaitSema(g_q_space_sema, 1, &to) < 0) {
            std::lock_guard<std::mutex> lk(g_q_mutex);
            if (g_queue.size() >= kMaxQueuedBatches) g_queue.pop_front();
            g_queue.push_back(std::move(b));
            sceKernelSignalSema(g_q_item_sema, 1);
            return;
        }
    }
#else
    std::unique_lock<std::mutex> lk(g_q_mutex);
    StallTimer stall(Stall::RenderFull);
    // Wait for room, which throttles the guest to the renderer's rate. The timeout is
    // only a safety valve: if nothing is consuming at all (no window, a stalled render
    // thread) the guest must not block forever, so drop the oldest frame instead.
    if (!g_q_cv.wait_for(lk, std::chrono::seconds(2),
                         [] { return g_queue.size() < kMaxQueuedBatches; })) {
        if (!g_queue.empty()) g_queue.pop_front();
    }
    g_queue.push_back(std::move(b));
    g_q_cv.notify_all();
#endif
}

size_t queue_depth() {
    std::lock_guard<std::mutex> lk(g_q_mutex);
    return g_queue.size();
}

// Frames the renderer has taken off the queue, for GCN_STALLS's latency figure.
static std::atomic<uint32_t> g_frames_taken{0};
uint32_t frames_taken() { return g_frames_taken.load(std::memory_order_relaxed); }

std::unique_ptr<Batch> take_batch(int timeout_ms) {
#ifdef __vita__
    q_vita_semas_init();
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(g_q_mutex);
            if (!g_queue.empty()) {
                auto b = std::move(g_queue.front());
                g_queue.pop_front();
                g_frames_taken.fetch_add(1, std::memory_order_relaxed);
                sceKernelSignalSema(g_q_space_sema, 1);
                return b;
            }
        }
        if (timeout_ms <= 0) return nullptr;
        SceUInt to = (SceUInt)timeout_ms * 1000u;
        if (sceKernelWaitSema(g_q_item_sema, 1, &to) < 0) return nullptr;
    }
#else
    std::unique_lock<std::mutex> lk(g_q_mutex);
    if (!g_q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [] { return !g_queue.empty(); })) return nullptr;
    auto b = std::move(g_queue.front());
    g_queue.pop_front();
    g_frames_taken.fetch_add(1, std::memory_order_relaxed);
    g_q_cv.notify_all();
    return b;
#endif
}

// The storage pool; see Batch in render.h. Bounded so that a frontend that lets batches
// pile up somewhere does not keep that many frames' worth of capacity alive.
// Never destroyed: batches are recycled from static destructors at exit, and the pool
// must still be there when they are.
static std::mutex& pool_mutex() { static auto* m = new std::mutex; return *m; }
static std::vector<Batch>& pool() { static auto* p = new std::vector<Batch>; return *p; }
#ifdef __vita__
static constexpr size_t kMaxPooled = 3;
#else
static constexpr size_t kMaxPooled = 12;
#endif

Batch::~Batch() {
    if (pooled) return;
    Batch b;
    b.pooled = true;
    b.cmds.swap(cmds);
    b.verts.swap(verts);
    b.packed.swap(packed);
    b.indices.swap(indices);
    b.states.swap(states);
    b.mtxs.swap(mtxs);
    b.new_textures.swap(new_textures);
    b.dead_textures.swap(dead_textures);
#ifdef __vita__
    b.xf_states.swap(xf_states);
    b.light_sets.swap(light_sets);
    b.skin_mtxs.swap(skin_mtxs);
    b.new_meshes.swap(new_meshes);
    b.dead_meshes.swap(dead_meshes);
    b.dyn_raw_verts.swap(dyn_raw_verts);
    b.dyn_raw_indices.swap(dyn_raw_indices);
#endif
    // Emptied now, on the thread that is done with it: the decoded textures go with it.
    b.cmds.clear();
    b.verts.clear();
    b.packed.clear();
    b.indices.clear();
    b.states.clear();
    b.mtxs.clear();
    b.new_textures.clear();
    b.dead_textures.clear();
#ifdef __vita__
    b.xf_states.clear();
    b.light_sets.clear();
    b.skin_mtxs.clear();
    b.new_meshes.clear();
    b.dead_meshes.clear();
    b.dyn_raw_verts.clear();
    b.dyn_raw_indices.clear();
#endif
    std::lock_guard<std::mutex> lk(pool_mutex());
    if (pool().size() < kMaxPooled) pool().push_back(std::move(b));
}

// set_view_turn's latest, set and read on the guest thread.
static float g_view_turn[4] = {0.0f, 0.0f, 0.0f, 1.0f};

static Batch& batch() {
    if (!g_batch) {
        g_batch = std::make_unique<Batch>();
        std::lock_guard<std::mutex> lk(pool_mutex());
        if (!pool().empty()) {
            *g_batch = std::move(pool().back());
            pool().pop_back();
            g_batch->pooled = false;
            g_batch->no_present = false;
        }
        memcpy(g_batch->view_turn, g_view_turn, sizeof(g_view_turn));
    }
    return *g_batch;
}

// set_view_turn, where the command stream has got to it (fifo.cpp): into the batch being
// built as well as every one after it.
void view_turn_reached(const float q[4]) {
    memcpy(g_view_turn, q, sizeof(g_view_turn));
    if (g_batch) memcpy(g_batch->view_turn, q, sizeof(g_view_turn));
}

// set_draw_tag, where the command stream has got to it: the states taken from here on
// carry it (PixelState::tag).
static uint8_t g_draw_tag;
void draw_tag_reached(uint8_t tag) {
    if (tag == g_draw_tag) return;
    g_draw_tag = tag;
    g_state.pixel_dirty = true;
}

// GCN_MTXLOG=<n> dumps the nth presented frame's draws; see draw_impl.
static const uint32_t g_mtxlog = getenv("GCN_MTXLOG") ? (uint32_t)atoi(getenv("GCN_MTXLOG")) : 0;
static uint32_t g_mtx_draw;
// Whether this is the frame GCN_MTXLOG dumps.
static bool mtxlog_frame() { return g_mtxlog && g_frame_counter == g_mtxlog; }

static void submit_for_transform(std::unique_ptr<Batch> b, std::unique_ptr<struct Pending> pd);
static void recycle_pending(std::unique_ptr<struct Pending> p);
static void pack_all(Batch& b);
static bool xf_sync();
#ifdef __vita__
static void vita_parallel_transform(struct Pending* pd, Batch& b);
static void vita_clear_pending(struct Pending* pd);
static void static_mesh_take_dead(std::vector<uint32_t>& out);
static void static_mesh_evict();
#endif
static std::unique_ptr<struct Pending> g_pending;

static void flush_batch() {
    if (g_batch && !g_batch->cmds.empty()) {
        texture_take_dead(g_batch->dead_textures);
#ifdef __vita__
        static_mesh_take_dead(g_batch->dead_meshes);
        if (!g_pending) {
            submit_for_transform(std::move(g_batch), nullptr);
        } else {
            submit_for_transform(std::move(g_batch), std::move(g_pending));
        }
#else
        // Transformed already (see xf_sync), or by the worker before the renderer sees it.
        // A batch with nothing to transform -- a copy alone, which a game that clears
        // strips of the EFB with copies makes between its passes -- still goes through the
        // worker's queue when it is in use: handed to the renderer directly, it overtook
        // the pass before it, still being transformed, and cleared its strip a pass early.
        if (xf_sync()) {
            pack_all(*g_batch);
            submit_batch(std::move(g_batch));
        } else if (!g_pending) {
            pack_all(*g_batch);
            submit_for_transform(std::move(g_batch), nullptr);
        }
        else submit_for_transform(std::move(g_batch), std::move(g_pending));
#endif
    }
    g_batch.reset();
    if (g_pending) recycle_pending(std::move(g_pending));
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static inline float xf_f(uint32_t i) {
    uint32_t v = g_state.xf_mem[i & 0x7FF];
    float f;
    memcpy(&f, &v, 4);
    return f;
}
static inline float xfr_f(uint32_t reg) {
    uint32_t v = g_state.xf_regs[reg & 0xFF];
    float f;
    memcpy(&f, &v, 4);
    return f;
}
// The transform reads XF state from snapshots taken when each draw arrived, not from
// g_state, because it runs after the frame is submitted and on other threads: see XfDraw.
// Each region's snapshot is indexed from the region's first word.
// A region's snapshot is a page table: one offset into the frame's snapshot words per
// sixteen-word block, each block copied only when it changed (see State::xf_block_gen).
struct XfView {
    const uint32_t* base;
    const uint32_t* pt[XF_REGIONS];
};
struct Vec3 { float x, y, z; };
struct LightParams {
    float col[4];
    Vec3 pos, dir, cosatt, distatt, distatt_n;
#ifdef __vita__
    Vec3 fixed_dir;
    bool is_dir;
#endif
};
struct ChanParams {
    uint32_t cctrl, actrl;
    float mat[4], amb[4];
#ifdef __vita__
    bool const_unlit;
    uint32_t packed_const;
#endif
};
struct GenParams {
    uint32_t proj, form, type, row, srcrow, light, post, postnorm;
};
struct XfStats { uint64_t verts, nrm, lit, alit, lights, texgens, post, emboss; };

// All per-worker XF transform state in one struct passed by reference (eliminates
// emulated TLS __emutls_get_address calls on Vita/ARM where thread_local is a syscall).
struct alignas(64) XfCtx {
    XfView xf;
    LightParams lights[8];
    uint32_t lights_loaded = 0;
    ChanParams chan[2];
    bool need_tangents = false;
#ifdef __vita__
    bool need_nrm = true;
#endif
    GenParams gen[8];
    uint32_t numcol = 0, ntex = 0;
    bool dualtex = false;
    uint32_t mtx_cached = 0xFFFFFFFFu;
    float posmtx[12], nrmmtx[9];
#ifdef __vita__
    uint32_t posmtx_valid[2] = {};
    float posmtx_tbl[64][12];
    uint32_t nrmmtx_valid = 0;
    float nrmmtx_tbl[32][9];
    bool texmtx_ident[8] = {};
#endif
    uint8_t texmtx_idx[8];
    float texmtx[8][12];
    uint32_t post_loaded = 0;
    float postmtx[8][12];
    uint32_t draw_seq = 0;
    bool plan_valid = false;
    uint32_t plan_snap[XF_REGIONS] = {};
    XfStats stats{};
};

#ifdef __vita__
static XfCtx g_vita_ctx[2];
#else
static thread_local XfCtx t_xf_ctx;
#endif

static inline uint32_t tw(const XfCtx& ctx, XfRegion region, uint32_t i) {
    return ctx.xf.base[ctx.xf.pt[region][i >> 4] + (i & 15)];
}
static inline float tf(const XfCtx& ctx, XfRegion region, uint32_t i) {
    const uint32_t w = tw(ctx, region, i);
    float f;
    memcpy(&f, &w, 4);
    return f;
}

static inline uint16_t rd16(const uint8_t* p) { return (uint16_t)((p[0] << 8) | p[1]); }
static inline uint32_t rd32(const uint8_t* p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }

static inline float read_comp(const uint8_t*& p, uint32_t fmt, float scale) {
    switch (fmt) {
    case 0: return (float)(*p++) * scale;
    case 1: return (float)(int8_t)(*p++) * scale;
    case 2: { float v = (float)rd16(p) * scale; p += 2; return v; }
    case 3: { float v = (float)(int16_t)rd16(p) * scale; p += 2; return v; }
    case 4: { uint32_t u = rd32(p); p += 4; float f; memcpy(&f, &u, 4); return f; }
    default: return 0;
    }
}
static inline uint32_t comp_size(uint32_t fmt) { static const uint32_t s[8] = {1, 1, 2, 2, 4, 0, 0, 0}; return s[fmt & 7]; }

// color as 0xRRGGBBAA
static uint32_t read_color(const uint8_t* p, uint32_t fmt) {
    switch (fmt) {
    case 0: { uint16_t v = rd16(p); uint32_t r = (v >> 11) & 31, g = (v >> 5) & 63, b = v & 31;
              return (((r << 3) | (r >> 2)) << 24) | (((g << 2) | (g >> 4)) << 16) | (((b << 3) | (b >> 2)) << 8) | 0xFF; }
    case 1: case 2: return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | 0xFF;
    case 3: { uint16_t v = rd16(p);
              return ((((v >> 12) & 15) * 17) << 24) | ((((v >> 8) & 15) * 17) << 16) | ((((v >> 4) & 15) * 17) << 8) | ((v & 15) * 17); }
    case 4: { uint32_t v = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | p[2];
              auto e = [](uint32_t x) { return (x << 2) | (x >> 4); };
              return (e((v >> 18) & 63) << 24) | (e((v >> 12) & 63) << 16) | (e((v >> 6) & 63) << 8) | e(v & 63); }
    case 5: return rd32(p);
    }
    return 0xFFFFFFFF;
}
static uint32_t color_size(uint32_t fmt) { static const uint32_t s[8] = {2, 3, 4, 2, 3, 4, 4, 4}; return s[fmt & 7]; }

struct InVertex {
    // Left uninitialised on purpose, as GpuVertex is: the frame's input vertices are grown
    // with resize() and every field is written by decode_vertex straight after.
    InVertex() {}
#ifdef __vita__
    float pos[3];
    float nrm[3];
    float tex[4][2];
    uint32_t col[2];
    uint8_t pnmtx;
    uint8_t texmtx[4];
#else
    uint32_t pos_idx;             // the position's array index, for GCN_VTXLOG
    float pos[3];
    float nrm[3], bin[3], tan[3];
    uint32_t col[2];
    float tex[8][2];
    uint8_t pnmtx;
    uint8_t texmtx[8];
#endif
};

// Reads `N` components of one format into floats, exactly as read_comp would, one
// specialisation per format and count. Which one an attribute uses is fixed by the vertex
// layout, so it is chosen once per layout (make_layout) rather than switched on for every
// component of every vertex -- the decode is the largest thing left on the guest thread.
using CompReader = void (*)(const uint8_t* q, float* dst, float scale);
template <uint32_t FMT>
static inline float read_one(const uint8_t* q, float scale) {
    if constexpr (FMT == 0) return (float)q[0] * scale;
    else if constexpr (FMT == 1) return (float)(int8_t)q[0] * scale;
    else if constexpr (FMT == 2) { uint16_t v; memcpy(&v, q, 2); return (float)GCN_BSWAP16(v) * scale; }
    else if constexpr (FMT == 3) { uint16_t v; memcpy(&v, q, 2); return (float)(int16_t)GCN_BSWAP16(v) * scale; }
    else if constexpr (FMT == 4) { uint32_t v; memcpy(&v, q, 4); v = GCN_BSWAP32(v); float f; memcpy(&f, &v, 4); return f; }
    else return 0.0f;
}
template <uint32_t FMT, int N>
static void read_n(const uint8_t* q, float* dst, float scale) {
    constexpr uint32_t sz = FMT == 4 ? 4 : FMT >= 2 && FMT <= 3 ? 2 : FMT <= 1 ? 1 : 0;
    for (int i = 0; i < N; i++) dst[i] = read_one<FMT>(q + i * sz, scale);
}
template <int N>
static CompReader reader_for(uint32_t fmt) {
    switch (fmt) {
    case 0: return read_n<0, N>;
    case 1: return read_n<1, N>;
    case 2: return read_n<2, N>;
    case 3: return read_n<3, N>;
    case 4: return read_n<4, N>;
    default: return read_n<5, N>;
    }
}
static CompReader reader_for_count(uint32_t fmt, uint32_t n) {
    return n == 1 ? reader_for<1>(fmt) : n == 2 ? reader_for<2>(fmt) : reader_for<3>(fmt);
}

struct Layout {
    uint32_t pnmtx, texmtx;       // presence bits
    uint32_t pos_desc, pos_fmt, pos_cnt; float pos_scale;
    uint32_t nrm_desc, nrm_fmt; bool nbt, idx3; float nrm_scale;
    uint32_t col_desc[2], col_fmt[2];
    uint32_t tex_desc[8], tex_fmt[8], tex_cnt[8]; float tex_scale[8];
    // Resolved from the above by make_layout: see CompReader.
    CompReader pos_rd, nrm_rd, tex_rd[8];
    uint32_t pos_size, nrm_csz, col_size[2], tex_size[8];
    uint32_t tex_used;            // bit t: texcoord t present
#ifdef __vita__
    const uint8_t* arr_base[12];
    uint32_t arr_stride[12];
#endif
};

static Layout make_layout(int vat) {
    const uint32_t* cp = g_state.cp;
    uint32_t lo = cp[0x50], hi = cp[0x60], a = cp[0x70 + vat], b = cp[0x80 + vat], c = cp[0x90 + vat];
    Layout L{};
    L.pnmtx = lo & 1;
    L.texmtx = (lo >> 1) & 0xFF;
    L.pos_desc = (lo >> 9) & 3; L.pos_cnt = (a & 1) ? 3 : 2; L.pos_fmt = (a >> 1) & 7;
    L.pos_scale = 1.0f / (float)(1u << ((a >> 4) & 31));
    L.nrm_desc = (lo >> 11) & 3; L.nbt = (a >> 9) & 1; L.nrm_fmt = (a >> 10) & 7; L.idx3 = (a >> 31) & 1;
    L.nrm_scale = (L.nrm_fmt == 1 || L.nrm_fmt == 0) ? 1.0f / 64 : (L.nrm_fmt == 4 ? 1.0f : 1.0f / 16384);
    L.col_desc[0] = (lo >> 13) & 3; L.col_fmt[0] = (a >> 14) & 7;
    L.col_desc[1] = (lo >> 15) & 3; L.col_fmt[1] = (a >> 18) & 7;
    // GCN_VATLOG=1: each vertex layout as it is built (VCD and VAT), for reading a draw's
    // vertex data against the format it was decoded with.
    static const bool vatlog = getenv("GCN_VATLOG") != nullptr;
    if (vatlog)
        fprintf(stderr, "[vat] vat%d vcd=%08X/%08X A=%08X B=%08X C=%08X pos desc=%u cnt=%u fmt=%u nrm desc=%u fmt=%u col0 desc=%u fmt=%u col1 desc=%u fmt=%u\n", vat, lo, hi, a, b, c,
                L.pos_desc, L.pos_cnt, L.pos_fmt, L.nrm_desc, L.nrm_fmt, L.col_desc[0], L.col_fmt[0], L.col_desc[1], L.col_fmt[1]);
    uint32_t tc[8] = {(a >> 21) & 1, b & 1, (b >> 9) & 1, (b >> 18) & 1, (b >> 27) & 1, (c >> 5) & 1, (c >> 14) & 1, (c >> 23) & 1};
    uint32_t tf[8] = {(a >> 22) & 7, (b >> 1) & 7, (b >> 10) & 7, (b >> 19) & 7, (b >> 28) & 7, (c >> 6) & 7, (c >> 15) & 7, (c >> 24) & 7};
    uint32_t ts[8] = {(a >> 25) & 31, (b >> 4) & 31, (b >> 13) & 31, (b >> 22) & 31, c & 31, (c >> 9) & 31, (c >> 18) & 31, (c >> 27) & 31};
    for (int i = 0; i < 8; i++) {
        L.tex_desc[i] = (hi >> (2 * i)) & 3;
        L.tex_cnt[i] = tc[i] ? 2 : 1;
        L.tex_fmt[i] = tf[i];
        L.tex_scale[i] = 1.0f / (float)(1u << ts[i]);
    }
    L.pos_rd = reader_for_count(L.pos_fmt, L.pos_cnt);
    L.pos_size = L.pos_cnt * comp_size(L.pos_fmt);
    L.nrm_rd = reader_for_count(L.nrm_fmt, 3);
    L.nrm_csz = comp_size(L.nrm_fmt);
    for (int ci = 0; ci < 2; ci++) L.col_size[ci] = color_size(L.col_fmt[ci]);
    L.tex_used = 0;
    for (int i = 0; i < 8; i++) {
        L.tex_rd[i] = reader_for_count(L.tex_fmt[i], L.tex_cnt[i]);
        L.tex_size[i] = L.tex_cnt[i] * comp_size(L.tex_fmt[i]);
        if (L.tex_desc[i]) L.tex_used |= 1u << i;
    }
#ifdef __vita__
    for (int i = 0; i < 12; i++) {
        L.arr_base[i] = phys_ptr(cp[0xA0 + i]);
        L.arr_stride[i] = cp[0xB0 + i];
    }
#endif
    return L;
}

// Layouts come from the CP registers only, which the game sets per model rather than
// per draw, so they are cached against State::cp_gen.
static Layout g_layouts[8];
static uint32_t g_layouts_valid, g_layouts_gen;

static const Layout& layout_for(int vat) {
    if (g_layouts_gen != g_state.cp_gen) {
        g_layouts_valid = 0;
        g_layouts_gen = g_state.cp_gen;
    }
    if (!(g_layouts_valid & (1u << vat))) {
        g_layouts[vat] = make_layout(vat);
        g_layouts_valid |= 1u << vat;
    }
    return g_layouts[vat];
}

// Resolve an attribute pointer: direct data or indexed array element.
static const uint8_t* attr_ptr(const uint8_t*& p, uint32_t desc, int array, uint32_t direct_size, uint32_t* idx_out = nullptr) {
    if (desc == 1) { const uint8_t* r = p; p += direct_size; if (idx_out) *idx_out = ~0u; return r; }
    uint32_t idx;
    if (desc == 2) idx = *p++;
    else { idx = rd16(p); p += 2; }
    if (idx_out) *idx_out = idx;
    uint32_t base = g_state.cp[0xA0 + array], stride = g_state.cp[0xB0 + array];
    return phys_ptr(base + idx * stride);
}

// The matrix indices a vertex that does not carry its own falls back to. XF registers,
// so they belong to the per-draw plan rather than to the CP-derived Layout.
static uint8_t g_defpnmtx, g_deftex[8];

// The normal, binormal and tangent the transform unit keeps from the last vertex that
// carried them, as Dolphin has it, for a vertex without them. They were left
// uninitialised, and an emboss texgen offset its coordinate by whatever the memory held --
// bright streaks of a bump-mapped hull's own texture crawling over it.
// Saved at the end of each draw (draw_impl) rather than after every vertex: a draw's layout
// either carries them, and none of its vertices reads these, or does not, and none writes
// them. Copied per vertex, the copy read back floats the reader had just stored one at a
// time, which a core cannot forward to a wider load; waiting for them to land was a tenth
// of the front end's time in a scene of skinned models.
static float g_last_nrm[3] = {0, 0, 1}, g_last_bin[3] = {0, 0, 0}, g_last_tan[3] = {0, 0, 0};

#ifdef __vita__
static bool g_has_nbt_ever = false;
static inline const uint8_t* attr_ptr_fast(const Layout& L, const uint8_t*& p, uint32_t desc, int array, uint32_t direct_size) {
    if (desc == 1) { const uint8_t* r = p; p += direct_size; return r; }
    uint32_t idx;
    if (desc == 2) idx = *p++;
    else { idx = ((uint32_t)p[0] << 8) | p[1]; p += 2; }
    return L.arr_base[array] + idx * L.arr_stride[array];
}
#endif

static void decode_vertex(const Layout& L, const uint8_t*& p, InVertex& v) {
#ifdef __vita__
    v.pnmtx = L.pnmtx ? *p++ : g_defpnmtx;
    memcpy(v.texmtx, g_deftex, 4);
    if (L.texmtx) {
        for (int i = 0; i < 8; i++) {
            if (L.texmtx & (1u << i)) {
                uint8_t m = *p++;
                if (i < 4) v.texmtx[i] = m;
            }
        }
    }
    if (L.pos_desc) {
        const uint8_t* q = attr_ptr_fast(L, p, L.pos_desc, 0, L.pos_size);
        v.pos[2] = 0.0f;
        if (L.pos_fmt == 4) {
            for (uint32_t k = 0; k < L.pos_cnt; k++) {
                uint32_t u; memcpy(&u, q + k * 4, 4); u = GCN_BSWAP32(u);
                memcpy(&v.pos[k], &u, 4);
            }
        } else if (L.pos_fmt == 3) {
            const float sc = L.pos_scale;
            for (uint32_t k = 0; k < L.pos_cnt; k++) {
                uint16_t u; memcpy(&u, q + k * 2, 2);
                v.pos[k] = (float)(int16_t)GCN_BSWAP16(u) * sc;
            }
        } else {
            L.pos_rd(q, v.pos, L.pos_scale);
        }
    }
    if (!L.nrm_desc) {
        memcpy(v.nrm, g_last_nrm, sizeof(v.nrm));
    } else {
        const uint32_t csz = L.nrm_csz;
        if (L.nbt && L.idx3 && L.nrm_desc != 1) {
            const uint8_t* q0 = attr_ptr_fast(L, p, L.nrm_desc, 1, 0);
            L.nrm_rd(q0, v.nrm, L.nrm_scale);
            (void)attr_ptr_fast(L, p, L.nrm_desc, 1, 0);
            (void)attr_ptr_fast(L, p, L.nrm_desc, 1, 0);
        } else {
            const uint8_t* q = attr_ptr_fast(L, p, L.nrm_desc, 1, (L.nbt ? 9 : 3) * csz);
            if (L.nrm_fmt == 4) {
                for (int k = 0; k < 3; k++) {
                    uint32_t u; memcpy(&u, q + k * 4, 4); u = GCN_BSWAP32(u);
                    memcpy(&v.nrm[k], &u, 4);
                }
            } else if (L.nrm_fmt == 1) {
                const float sc = L.nrm_scale;
                v.nrm[0] = (float)(int8_t)q[0] * sc;
                v.nrm[1] = (float)(int8_t)q[1] * sc;
                v.nrm[2] = (float)(int8_t)q[2] * sc;
            } else if (L.nrm_fmt == 3) {
                const float sc = L.nrm_scale;
                for (int k = 0; k < 3; k++) {
                    uint16_t u; memcpy(&u, q + k * 2, 2);
                    v.nrm[k] = (float)(int16_t)GCN_BSWAP16(u) * sc;
                }
            } else {
                L.nrm_rd(q, v.nrm, L.nrm_scale);
            }
        }
    }
    for (int ci = 0; ci < 2; ci++) {
        if (!L.col_desc[ci]) { v.col[ci] = 0xFFFFFFFF; continue; }
        const uint8_t* q = attr_ptr_fast(L, p, L.col_desc[ci], 2 + ci, L.col_size[ci]);
        v.col[ci] = read_color(q, L.col_fmt[ci]);
    }
    for (uint32_t used = L.tex_used; used; used &= used - 1) {
        const int t = __builtin_ctz(used);
        const uint8_t* q = attr_ptr_fast(L, p, L.tex_desc[t], 4 + t, L.tex_size[t]);
        if (t >= 4) continue;
        if (L.tex_fmt[t] == 4 && L.tex_cnt[t] == 2) {
            uint32_t u0, u1;
            memcpy(&u0, q, 4); memcpy(&u1, q + 4, 4);
            u0 = GCN_BSWAP32(u0); u1 = GCN_BSWAP32(u1);
            memcpy(&v.tex[t][0], &u0, 4); memcpy(&v.tex[t][1], &u1, 4);
        } else if (L.tex_fmt[t] == 3 && L.tex_cnt[t] == 2) {
            uint16_t u0, u1;
            memcpy(&u0, q, 2); memcpy(&u1, q + 2, 2);
            const float sc = L.tex_scale[t];
            v.tex[t][0] = (float)(int16_t)GCN_BSWAP16(u0) * sc;
            v.tex[t][1] = (float)(int16_t)GCN_BSWAP16(u1) * sc;
        } else {
            v.tex[t][1] = 0.0f;
            L.tex_rd[t](q, v.tex[t], L.tex_scale[t]);
        }
    }
    for (uint32_t unused = (~L.tex_used) & 0xFu; unused; unused &= unused - 1) {
        const int t = __builtin_ctz(unused);
        v.tex[t][0] = 0.0f; v.tex[t][1] = 0.0f;
    }
    return;
#else
    v.pnmtx = L.pnmtx ? *p++ : g_defpnmtx;
    memcpy(v.texmtx, g_deftex, sizeof(v.texmtx));
    if (L.texmtx)
        for (int i = 0; i < 8; i++)
            if (L.texmtx & (1u << i)) v.texmtx[i] = *p++;
    v.pos_idx = ~0u;
    if (L.pos_desc) {
        const uint8_t* q = attr_ptr(p, L.pos_desc, 0, L.pos_size, &v.pos_idx);
        v.pos[2] = 0.0f;
        L.pos_rd(q, v.pos, L.pos_scale);
    }
    // A vertex without a normal, or with a normal but no binormal and tangent, has the
    // last ones loaded: see g_last_nrm.
    if (!L.nrm_desc) memcpy(v.nrm, g_last_nrm, sizeof(v.nrm));
    if (!L.nrm_desc || !L.nbt) { memcpy(v.bin, g_last_bin, sizeof(v.bin)); memcpy(v.tan, g_last_tan, sizeof(v.tan)); }
    if (L.nrm_desc) {
        const uint32_t csz = L.nrm_csz;
        if (L.nbt && L.idx3 && L.nrm_desc != 1) {
            float* dst[3] = {v.nrm, v.bin, v.tan};
            for (int k = 0; k < 3; k++) {
                const uint8_t* q = attr_ptr(p, L.nrm_desc, 1, 0);
                L.nrm_rd(q + k * 3 * csz, dst[k], L.nrm_scale);
            }
        } else {
            const uint8_t* q = attr_ptr(p, L.nrm_desc, 1, (L.nbt ? 9 : 3) * csz);
            L.nrm_rd(q, v.nrm, L.nrm_scale);
            if (L.nbt) {
                L.nrm_rd(q + 3 * csz, v.bin, L.nrm_scale);
                L.nrm_rd(q + 6 * csz, v.tan, L.nrm_scale);
            }
        }
    }
    for (int ci = 0; ci < 2; ci++) {
        if (!L.col_desc[ci]) { v.col[ci] = 0xFFFFFFFF; continue; }
        const uint8_t* q = attr_ptr(p, L.col_desc[ci], 2 + ci, L.col_size[ci]);
        v.col[ci] = read_color(q, L.col_fmt[ci]);
    }
    // Texcoords absent from the layout are zero; each present one is read in one call.
    memset(v.tex, 0, sizeof(v.tex));
    for (uint32_t used = L.tex_used; used; used &= used - 1) {
        const int t = __builtin_ctz(used);
        const uint8_t* q = attr_ptr(p, L.tex_desc[t], 4 + t, L.tex_size[t]);
        L.tex_rd[t](q, v.tex[t], L.tex_scale[t]);
    }
#endif
}

// ---------------------------------------------------------------------------
// Lighting
// ---------------------------------------------------------------------------
static inline Vec3 v3(float x, float y, float z) { return {x, y, z}; }
static inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
// One division and three multiplies rather than three divisions. This is the hottest
// floating-point operation in the front end -- once for the normal and once per light
// per vertex -- and a division is not pipelined on the cores this runs on.
//
// The reciprocal costs up to an ulp against dividing three times. The result is a
// direction fed to the lighting, whose output is quantised to eight bits per channel
// before it leaves this file, so the difference cannot reach a pixel; if an accuracy
// question ever lands here, this is the line to put back.
#ifdef __vita__
static inline float fast_rsqrt(float x) {
    float32x2_t v = vdup_n_f32(x);
    float32x2_t e = vrsqrte_f32(v);
    e = vmul_f32(e, vrsqrts_f32(vmul_f32(v, e), e));
    return vget_lane_f32(e, 0);
}
static inline Vec3 normalize(Vec3 a) {
    const float d = dot(a, a);
    if (!(d > 1e-20f)) return a;
    const float inv = fast_rsqrt(d);
    return Vec3{a.x * inv, a.y * inv, a.z * inv};
}
#else
static inline Vec3 normalize(Vec3 a) {
    float l = sqrtf(dot(a, a));
    if (!(l > 0)) return a;
    const float inv = 1.0f / l;
    return Vec3{a.x * inv, a.y * inv, a.z * inv};
}
#endif

// Eight-bit channel to float, by table. Four divisions per unpack and up to eight
// unpacks per vertex made this one of the most expensive things in the transform, and a
// table of the 256 possible results is exactly equal to the division it replaces.
static const float kU8toF[256] = {
#define GCN_U8_ROW(n) (n) / 255.0f, (n + 1) / 255.0f, (n + 2) / 255.0f, (n + 3) / 255.0f,                      (n + 4) / 255.0f, (n + 5) / 255.0f, (n + 6) / 255.0f, (n + 7) / 255.0f
#define GCN_U8_ROW32(n) GCN_U8_ROW(n), GCN_U8_ROW(n + 8), GCN_U8_ROW(n + 16), GCN_U8_ROW(n + 24)
    GCN_U8_ROW32(0),   GCN_U8_ROW32(32),  GCN_U8_ROW32(64),  GCN_U8_ROW32(96),
    GCN_U8_ROW32(128), GCN_U8_ROW32(160), GCN_U8_ROW32(192), GCN_U8_ROW32(224),
#undef GCN_U8_ROW32
#undef GCN_U8_ROW
};

static inline void unpack_rgba(uint32_t c, float out[4]) {
    out[0] = kU8toF[(c >> 24) & 0xFF]; out[1] = kU8toF[(c >> 16) & 0xFF];
    out[2] = kU8toF[(c >> 8) & 0xFF];  out[3] = kU8toF[c & 0xFF];
}

// A light's parameters, read out of XF memory once per draw rather than once per vertex
// per light. Twelve unpacked floats, a colour unpack and a normalise is a great deal of
// work to repeat for every vertex when none of it changes within a draw, and this game
// lights most of what it draws.
static void load_light(XfCtx& ctx, int i) {
    const uint32_t base = i * 0x10;
    LightParams& L = ctx.lights[i];
    unpack_rgba(tw(ctx, XF_LIGHT, base + 3), L.col);
    L.pos = v3(tf(ctx, XF_LIGHT, base + 10), tf(ctx, XF_LIGHT, base + 11), tf(ctx, XF_LIGHT, base + 12));
    L.dir = v3(tf(ctx, XF_LIGHT, base + 13), tf(ctx, XF_LIGHT, base + 14), tf(ctx, XF_LIGHT, base + 15));
    L.cosatt = v3(tf(ctx, XF_LIGHT, base + 4), tf(ctx, XF_LIGHT, base + 5), tf(ctx, XF_LIGHT, base + 6));
    L.distatt = v3(tf(ctx, XF_LIGHT, base + 7), tf(ctx, XF_LIGHT, base + 8), tf(ctx, XF_LIGHT, base + 9));
    L.distatt_n = normalize(L.distatt);
#ifdef __vita__
    float d2 = dot(L.pos, L.pos);
    L.is_dir = (d2 > 1e8f);
    if (L.is_dir) L.fixed_dir = normalize(L.pos);
#endif
}

// Compute light accumulation for one channel component set (rgb or alpha).
static void light_channel(XfCtx& ctx, uint32_t ctrl, Vec3 pos, Vec3 nrm, float lacc[4], bool alpha) {
    uint32_t mask = ((ctrl >> 2) & 0xF) | (((ctrl >> 11) & 0xF) << 4);
    uint32_t diff = (ctrl >> 7) & 3;
    uint32_t attn = (ctrl >> 9) & 3;
#ifdef __vita__
    for (uint32_t mm = mask; mm; mm &= mm - 1) {
        const int i = __builtin_ctz(mm);
#else
    for (int i = 0; i < 8; i++) {
        if (!(mask & (1u << i))) continue;
#endif
        if (!(ctx.lights_loaded & (1u << i))) {
            load_light(ctx, i);
            ctx.lights_loaded |= 1u << i;
        }
        const LightParams& L = ctx.lights[i];
        const float* col = L.col;
        const Vec3 lpos = L.pos, ldir_param = L.dir, cosatt = L.cosatt, distatt = L.distatt;
        Vec3 ldir;
        float a = 1.0f;
        if (attn == 1) {  // specular
            ldir = normalize(sub(lpos, pos));  // GXInitSpecularDir puts the light "far away" along -dir
            float nd = dot(nrm, ldir);
            float h = nd >= 0 ? std::max(0.0f, dot(nrm, ldir_param)) : 0.0f;
            Vec3 da = diff == 0 ? distatt : L.distatt_n;
            float num = std::max(0.0f, cosatt.x + cosatt.y * h + cosatt.z * h * h);
            float den = da.x + da.y * h + da.z * h * h;
            a = den != 0 ? num / den : 0.0f;
        } else if (attn == 3) {  // spot
            Vec3 d = sub(lpos, pos);
            float dist2 = dot(d, d);
#ifdef __vita__
            float inv_d = dist2 > 1e-20f ? fast_rsqrt(dist2) : 0.0f;
            float dist = dist2 * inv_d;
            ldir = dist2 > 1e-20f ? Vec3{d.x * inv_d, d.y * inv_d, d.z * inv_d} : d;
#else
            float dist = sqrtf(dist2);
            ldir = dist > 0 ? Vec3{d.x / dist, d.y / dist, d.z / dist} : d;
#endif
            float c = std::max(0.0f, dot(ldir, ldir_param));
            float num = std::max(0.0f, cosatt.x + cosatt.y * c + cosatt.z * c * c);
            float den = distatt.x + distatt.y * dist + distatt.z * dist2;
            a = den != 0 ? num / den : 0.0f;
        } else {
#ifdef __vita__
            ldir = L.is_dir ? L.fixed_dir : normalize(sub(lpos, pos));
#else
            ldir = normalize(sub(lpos, pos));
#endif
        }
        float d = 1.0f;
        if (diff == 1) d = dot(ldir, nrm);
        else if (diff == 2) d = std::max(0.0f, dot(ldir, nrm));
        float f = a * d;
        if (alpha) lacc[3] += f * col[3];
        else { lacc[0] += f * col[0]; lacc[1] += f * col[1]; lacc[2] += f * col[2]; }
    }
}

static void load_chan(XfCtx& ctx, int chan) {
    ChanParams& C = ctx.chan[chan];
    C.cctrl = tw(ctx, XF_REGS, 0x0E + chan);
    C.actrl = tw(ctx, XF_REGS, 0x10 + chan);
    uint32_t mat_raw = tw(ctx, XF_REGS, 0x0C + chan);
    unpack_rgba(mat_raw, C.mat);
    unpack_rgba(tw(ctx, XF_REGS, 0x0A + chan), C.amb);
#ifdef __vita__
    C.const_unlit = !((C.cctrl | C.actrl) & 0x43u);
    C.packed_const = mat_raw;
#endif
}

static uint32_t compute_color(XfCtx& ctx, int chan, const InVertex& v, Vec3 pos, Vec3 nrm) {
    const ChanParams& C = ctx.chan[chan];
#ifdef __vita__
    if (C.const_unlit) return C.packed_const;
#endif
    const uint32_t cctrl = C.cctrl, actrl = C.actrl;
    // The vertex's own colour, needed only where one of the four selectors asks for it.
    float vcol[4];
    if ((cctrl | actrl) & 0x41) unpack_rgba(v.col[chan], vcol);
    const float* mat = (cctrl & 1) ? vcol : C.mat;
    const float* amb = (cctrl & 0x40) ? vcol : C.amb;
    const float* amat = (actrl & 1) ? vcol : C.mat;
    const float* aamb = (actrl & 0x40) ? vcol : C.amb;
    // color
    float rgb[3] = {mat[0], mat[1], mat[2]};
    if (cctrl & 2) {
        float lacc[4] = {amb[0], amb[1], amb[2], 0};
        light_channel(ctx, cctrl, pos, nrm, lacc, false);
        for (int k = 0; k < 3; k++) rgb[k] = mat[k] * std::clamp(lacc[k], 0.0f, 1.0f);
    }
    // alpha
    float al = amat[3];
    if (actrl & 2) {
        float lacc[4] = {0, 0, 0, aamb[3]};
        light_channel(ctx, actrl, pos, nrm, lacc, true);
        al = amat[3] * std::clamp(lacc[3], 0.0f, 1.0f);
    }
#ifdef __vita__
    auto f2u8 = [](float x) -> uint32_t {
        if (x <= 0.0f) return 0u;
        if (x >= 1.0f) return 255u;
        return (uint32_t)(x * 255.0f + 0.5f);
    };
    return (f2u8(rgb[0]) << 24) | (f2u8(rgb[1]) << 16) | (f2u8(rgb[2]) << 8) | f2u8(al);
#else
    float out[4] = {rgb[0], rgb[1], rgb[2], al};
    uint32_t r = 0;
    for (int k = 0; k < 4; k++) r = (r << 8) | (uint32_t)lrintf(std::clamp(out[k], 0.0f, 1.0f) * 255.0f);
    return r;
#endif
}

// ---------------------------------------------------------------------------
// Transform one vertex
// ---------------------------------------------------------------------------

static void forget_matrices(XfCtx& ctx) {
    ctx.mtx_cached = 0xFFFFFFFFu;
    memset(ctx.texmtx_idx, 0xFF, sizeof(ctx.texmtx_idx));
#ifdef __vita__
    ctx.posmtx_valid[0] = ctx.posmtx_valid[1] = 0;
    ctx.nrmmtx_valid = 0;
#endif
}

static void load_matrices(XfCtx& ctx, uint8_t pnmtx) {
    const uint32_t m = (pnmtx & 63) * 4;
    for (int i = 0; i < 12; i++) ctx.posmtx[i] = tf(ctx, XF_MTX, m + i);
    const uint32_t n = (pnmtx & 31) * 3;
    for (int i = 0; i < 9; i++) ctx.nrmmtx[i] = tf(ctx, XF_NRM, n + i);
    ctx.mtx_cached = pnmtx;
}

#ifdef __vita__
static inline const float* get_posmtx(XfCtx& ctx, uint8_t pnmtx) {
    const uint32_t idx = pnmtx & 63u;
    const uint32_t word = idx >> 5;
    const uint32_t bit = 1u << (idx & 31u);
    if (!(ctx.posmtx_valid[word] & bit)) {
        const uint32_t m = idx * 4u;
        float* dst = ctx.posmtx_tbl[idx];
        for (int i = 0; i < 12; i++) dst[i] = tf(ctx, XF_MTX, m + i);
        ctx.posmtx_valid[word] |= bit;
    }
    return ctx.posmtx_tbl[idx];
}
static inline const float* get_nrmmtx(XfCtx& ctx, uint8_t pnmtx) {
    const uint32_t idx = pnmtx & 31u;
    const uint32_t bit = 1u << idx;
    if (!(ctx.nrmmtx_valid & bit)) {
        const uint32_t n = idx * 3u;
        float* dst = ctx.nrmmtx_tbl[idx];
        for (int i = 0; i < 9; i++) dst[i] = tf(ctx, XF_NRM, n + i);
        ctx.nrmmtx_valid |= bit;
    }
    return ctx.nrmmtx_tbl[idx];
}
#endif

static inline const float* texgen_matrix(XfCtx& ctx, uint32_t t, uint8_t texmtx) {
    const uint8_t idx = texmtx & 63;
    if (ctx.texmtx_idx[t] != idx) {
        const uint32_t tm = (uint32_t)idx * 4;
        for (int i = 0; i < 12; i++) ctx.texmtx[t][i] = tf(ctx, XF_MTX, tm + i);
        ctx.texmtx_idx[t] = idx;
#ifdef __vita__
        const float* M = ctx.texmtx[t];
        ctx.texmtx_ident[t] = (M[0] == 1.0f && M[1] == 0.0f && M[2] == 0.0f && M[3] == 0.0f &&
                               M[4] == 0.0f && M[5] == 1.0f && M[6] == 0.0f && M[7] == 0.0f);
#endif
    }
    return ctx.texmtx[t];
}

static inline const float* post_matrix(XfCtx& ctx, uint32_t t, uint32_t post) {
    if (!(ctx.post_loaded & (1u << t))) {
        const uint32_t ptm = post * 4;
        for (int i = 0; i < 12; i++) ctx.postmtx[t][i] = tf(ctx, XF_POST, ptm + i);
        ctx.post_loaded |= 1u << t;
    }
    return ctx.postmtx[t];
}

// The matrix indices a vertex falls back to are needed when it is decoded, on the guest
// thread, from the live registers. Called once per draw, before decoding.
static void load_decode_defaults() {
    const uint32_t mi0 = g_state.xf_regs[0x18], mi1 = g_state.xf_regs[0x19];
#ifdef __vita__
    static bool s_init = false;
    static uint32_t s_mi0 = 0u, s_mi1 = 0u;
    if (__builtin_expect(s_init && mi0 == s_mi0 && mi1 == s_mi1, 1)) return;
    s_init = true; s_mi0 = mi0; s_mi1 = mi1;
#endif
    g_defpnmtx = (uint8_t)(mi0 & 63);
    g_deftex[0] = (uint8_t)((mi0 >> 6) & 63);  g_deftex[1] = (uint8_t)((mi0 >> 12) & 63);
    g_deftex[2] = (uint8_t)((mi0 >> 18) & 63); g_deftex[3] = (uint8_t)((mi0 >> 24) & 63);
    g_deftex[4] = (uint8_t)(mi1 & 63);         g_deftex[5] = (uint8_t)((mi1 >> 6) & 63);
    g_deftex[6] = (uint8_t)((mi1 >> 12) & 63); g_deftex[7] = (uint8_t)((mi1 >> 18) & 63);
}

// Called once per draw, before the vertex loop, with ctx.xf pointing at the draw's
// snapshots.
static void load_xf_plan(XfCtx& ctx) {
    ctx.numcol = tw(ctx, XF_REGS, 0x09) & 3;
    ctx.ntex = tw(ctx, XF_REGS, 0x3F) & 15;
    ctx.dualtex = tw(ctx, XF_REGS, 0x12) & 1;
    ctx.need_tangents = false;
    for (uint32_t t = 0; t < ctx.ntex && t < 8; t++) {
        const uint32_t info = tw(ctx, XF_REGS, 0x40 + t);
        const uint32_t post = tw(ctx, XF_REGS, 0x50 + t);
        GenParams& G = ctx.gen[t];
        G.proj = (info >> 1) & 1;
        G.form = (info >> 2) & 1;
        G.type = (info >> 4) & 7;
        G.row = (info >> 7) & 31;
        G.srcrow = (info >> 12) & 7;
        G.light = (info >> 15) & 7;
        G.post = post & 63;
        G.postnorm = (post >> 8) & 1;
        if (G.type == 1) ctx.need_tangents = true;   // emboss
    }
    load_chan(ctx, 0);
    load_chan(ctx, 1);
#ifdef __vita__
    bool nn = false;
    if (ctx.numcol > 0 && ((ctx.chan[0].cctrl | ctx.chan[0].actrl) & 2)) nn = true;
    if (ctx.numcol > 1 && ((ctx.chan[1].cctrl | ctx.chan[1].actrl) & 2)) nn = true;
    if (!nn) {
        for (uint32_t t = 0; t < ctx.ntex && t < 4; t++)
            if (ctx.gen[t].row == 1) { nn = true; break; }
    }
    ctx.need_nrm = nn;
#endif
    ctx.lights_loaded = 0;
    ctx.post_loaded = 0;
    forget_matrices(ctx);
}

static uint32_t g_draw_seq;  // front-end draws so far, stamped into each vertex

static void transform_vertex(XfCtx& ctx, const InVertex& v, GpuVertex& o, bool has_nrm) {
#ifndef __vita__
    o.src_idx = v.pos_idx;
    o.src_draw = ctx.draw_seq;
    if (v.pnmtx != ctx.mtx_cached) load_matrices(ctx, v.pnmtx);
    const float* pm = ctx.posmtx;
#else
    const float* pm = get_posmtx(ctx, v.pnmtx);
#endif
    const float px = v.pos[0], py = v.pos[1], pz = v.pos[2];
    Vec3 pos = v3(pm[0] * px + pm[1] * py + pm[2] * pz + pm[3],
                  pm[4] * px + pm[5] * py + pm[6] * pz + pm[7],
                  pm[8] * px + pm[9] * py + pm[10] * pz + pm[11]);
    o.pos[0] = pos.x; o.pos[1] = pos.y; o.pos[2] = pos.z;
#ifdef __vita__
    const bool do_nrm = has_nrm && ctx.need_nrm;
    Vec3 nrm = v3(0, 0, 1);
    if (do_nrm) {
        const float* nm = get_nrmmtx(ctx, v.pnmtx);
        nrm = normalize(v3(nm[0] * v.nrm[0] + nm[1] * v.nrm[1] + nm[2] * v.nrm[2],
                           nm[3] * v.nrm[0] + nm[4] * v.nrm[1] + nm[5] * v.nrm[2],
                           nm[6] * v.nrm[0] + nm[7] * v.nrm[1] + nm[8] * v.nrm[2]));
    }
    Vec3 bin = v3(0, 0, 0), tan = v3(0, 0, 0);
#else
    const float* nm = ctx.nrmmtx;
    auto nmul = [&](const float* a) {
        return normalize(v3(nm[0] * a[0] + nm[1] * a[1] + nm[2] * a[2],
                            nm[3] * a[0] + nm[4] * a[1] + nm[5] * a[2],
                            nm[6] * a[0] + nm[7] * a[1] + nm[8] * a[2]));
    };
    Vec3 nrm = has_nrm ? nmul(v.nrm) : v3(0, 0, 1);
    Vec3 bin = v3(0, 0, 0), tan = v3(0, 0, 0);
    if (ctx.need_tangents) {
        auto mul = [&](const float* a) {
            return v3(nm[0] * a[0] + nm[1] * a[1] + nm[2] * a[2], nm[3] * a[0] + nm[4] * a[1] + nm[5] * a[2],
                      nm[6] * a[0] + nm[7] * a[1] + nm[8] * a[2]);
        };
        bin = mul(v.bin);
        tan = mul(v.tan);
    }
#endif

    const uint32_t numcol = ctx.numcol;
    for (int ch = 0; ch < 2; ch++) {
        uint32_t c = ch < (int)numcol ? compute_color(ctx, ch, v, pos, nrm) : 0xFFFFFFFF;
        o.col[ch][0] = c >> 24; o.col[ch][1] = c >> 16; o.col[ch][2] = c >> 8; o.col[ch][3] = (uint8_t)c;
    }

    const uint32_t ntex = ctx.ntex;
    const bool dualtex = ctx.dualtex;
#ifdef __vita__
    const uint32_t kMaxTex = ntex < 4 ? ntex : 4;
#else
    constexpr uint32_t kMaxTex = 8;
#endif
    for (uint32_t t = 0; t < kMaxTex; t++) {
#ifndef __vita__
        if (t >= ntex) { o.tex[t][0] = o.tex[t][1] = 0; o.tex[t][2] = 1; continue; }
#endif
        const GenParams& G = ctx.gen[t];
        const uint32_t proj = G.proj, form = G.form, type = G.type, row = G.row;
#ifdef __vita__
        if (type == 0 && !dualtex && !proj && row >= 5 && row <= 8) {
            const float* M = texgen_matrix(ctx, t, v.texmtx[t]);
            const float s0 = v.tex[row - 5][0], t0 = v.tex[row - 5][1];
            if (ctx.texmtx_ident[t]) {
                o.tex[t][0] = s0; o.tex[t][1] = t0; o.tex[t][2] = 1.0f;
            } else {
                const float z0 = (form == 0) ? 1.0f : 0.0f;
                o.tex[t][0] = M[0] * s0 + M[1] * t0 + M[2] * z0 + M[3];
                o.tex[t][1] = M[4] * s0 + M[5] * t0 + M[6] * z0 + M[7];
                o.tex[t][2] = 1.0f;
            }
            continue;
        }
#endif
        float src[4] = {0, 0, 1, 1};
        switch (row) {
        case 0: src[0] = v.pos[0]; src[1] = v.pos[1]; src[2] = v.pos[2]; break;
        case 1: src[0] = v.nrm[0]; src[1] = v.nrm[1]; src[2] = v.nrm[2]; break;
        case 2: break;  // colors (used by color texgens)
#ifndef __vita__
        case 3: src[0] = v.bin[0]; src[1] = v.bin[1]; src[2] = v.bin[2]; break;  // binormal T
        case 4: src[0] = v.tan[0]; src[1] = v.tan[1]; src[2] = v.tan[2]; break;  // binormal B
        default: if (row >= 5 && row <= 12) { src[0] = v.tex[row - 5][0]; src[1] = v.tex[row - 5][1]; } break;
#else
        default: if (row >= 5 && row <= 8) { src[0] = v.tex[row - 5][0]; src[1] = v.tex[row - 5][1]; } break;
#endif
        }
        if (form == 0) src[2] = 1.0f;  // AB11
        float s = 0, tt = 0, q = 1;
        if (type == 0) {  // regular
            const float* M = texgen_matrix(ctx, t, v.texmtx[t]);
            s = M[0] * src[0] + M[1] * src[1] + M[2] * src[2] + M[3];
            tt = M[4] * src[0] + M[5] * src[1] + M[6] * src[2] + M[7];
            if (proj) q = M[8] * src[0] + M[9] * src[1] + M[10] * src[2] + M[11];
        } else if (type == 1) {  // emboss
            const uint32_t srcrow = G.srcrow, light = G.light;
            if (!(ctx.lights_loaded & (1u << light))) {
                load_light(ctx, (int)light);
                ctx.lights_loaded |= 1u << light;
            }
            Vec3 ldir = normalize(sub(ctx.lights[light].pos, pos));
            s = o.tex[srcrow][0] + dot(ldir, tan);
            tt = o.tex[srcrow][1] + dot(ldir, bin);
            q = o.tex[srcrow][2];
        } else {  // color0/color1 -> s,t
            int ch = type == 2 ? 0 : 1;
            s = kU8toF[o.col[ch][0]];
            tt = kU8toF[o.col[ch][1]];
        }
        if (dualtex && type == 0) {
            const float* P = post_matrix(ctx, t, G.post);
            float in[3] = {s, tt, q};
            if (G.postnorm) {
                float l = sqrtf(in[0] * in[0] + in[1] * in[1] + in[2] * in[2]);
                if (l > 0) { in[0] /= l; in[1] /= l; in[2] /= l; }
            }
            s = P[0] * in[0] + P[1] * in[1] + P[2] * in[2] + P[3];
            tt = P[4] * in[0] + P[5] * in[1] + P[6] * in[2] + P[7];
            q = P[8] * in[0] + P[9] * in[1] + P[10] * in[2] + P[11];
        }
        o.tex[t][0] = s; o.tex[t][1] = tt; o.tex[t][2] = q;
    }
}

// ---------------------------------------------------------------------------
// Pixel state snapshot
// ---------------------------------------------------------------------------
static void resolve_texture(PixelState& st, int map) {
    const uint32_t* bp = g_state.bp;
    uint32_t base = map < 4 ? 0x80 + map : 0xA0 + (map - 4);
    uint32_t mode0 = bp[base], mode1 = bp[base + 4], img0 = bp[base + 8], img3 = bp[base + 0x14], tlut = bp[base + 0x18];
    TexParams p{};
    p.addr = (img3 & 0x1FFFFF) << 5;
    p.width = (img0 & 0x3FF) + 1;
    p.height = ((img0 >> 10) & 0x3FF) + 1;
    p.fmt = (img0 >> 20) & 0xF;
    bool mips = (mode0 >> 5) & 3;
    uint32_t levels = 1;
    if (mips) {
        uint32_t maxlod = ((mode1 >> 8) & 0xFF) / 16;
        uint32_t w = p.width, h = p.height;
        while (levels <= maxlod && (w > 1 || h > 1)) { w = w > 1 ? w / 2 : 1; h = h > 1 ? h / 2 : 1; levels++; }
    }
    p.levels = levels;
    p.tlut_off = (tlut & 0x3FF) << 9;
    p.tlut_fmt = (tlut >> 10) & 3;
    const auto t0 = frametime_on() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    TexLookup r = texture_lookup(p, batch().new_textures);
    if (frametime_on()) g_tex_ms += ms_since(t0);
    st.tex_id[map] = r.id;
    st.tex_is_efb[map] = r.efb;
    st.tex_efb_fmt[map] = (uint8_t)r.efb_fmt;
    st.tex_pal[map] = r.pal_id;
    st.tex_pal_bits[map] = (uint8_t)r.pal_bits;
}

static PixelState g_last_state;
static bool g_have_last_state;
static uint32_t g_last_state_idx;
#ifdef __vita__
static TexLookup g_vita_res_tex[8];
static uint32_t g_p1_st_skip = 0, g_p1_st_dedup = 0, g_p1_st_emit = 0;
#endif

// Whether position matrix `pnmtx` leaves the view-space Y axis alone -- it may turn the
// object about that axis, but not tilt it -- which is how a thing the game has placed in
// front of the camera is told from world geometry.
//
// Translation is not tested: the countdown rig is placed at (0, 30, -160), and something
// held a fixed distance in front of the camera is as much a part of the HUD as something
// at the origin.
//
// The rotation used to have to be the identity, which is true of the rig only once it has
// finished arriving. It spins in about the vertical axis over ten frames -- cos running
// 0.833 to 1 while it descends -- and for those ten frames it was read as world geometry,
// drawn with the world's pitch taken out of it, and then snapped onto the HUD frame the
// moment the spin stopped. Allowing the turn is what makes it arrive the way it does on a
// television.
//
// Nothing in the world passes this. A frame's worth of matrices at the start of a race --
// 6,464 of them over sixteen frames -- holds three that leave the Y axis alone: the two
// 2D layers at the origin, and the rig. World geometry cannot, because its matrix carries
// the camera, and this game's chase camera is pitched some 23 degrees down at all times.
//
// The matrix is taken from the draw's first vertex. A draw whose vertices indexed
// different position matrices would be judged by that one; none in this game does.
static bool pos_matrix_is_view_space(uint8_t pnmtx) {
    // GCN_VS_YAW=0 goes back to demanding the identity rotation, which is what this did
    // before it was taught to allow a turn. For telling apart "the rig is misplaced" from
    // "something else was reclassified by the wider test".
    static const bool allow_yaw = !(getenv("GCN_VS_YAW") && atoi(getenv("GCN_VS_YAW")) == 0);
    const uint32_t m = (pnmtx & 63) * 4;
    if (!allow_yaw) {
        for (int i = 0; i < 9; i++) {
            const float want = (i % 4 == 0) ? 1.0f : 0.0f;
            if (fabsf(xf_f(m + (i / 3) * 4 + (i % 3)) - want) > 1e-4f) return false;
        }
        return true;
    }
    const float m00 = xf_f(m + 0), m01 = xf_f(m + 1), m02 = xf_f(m + 2);
    const float m10 = xf_f(m + 4), m11 = xf_f(m + 5), m12 = xf_f(m + 6);
    const float m21 = xf_f(m + 9);
    // The Y axis is untouched: no tilt in, and none out.
    if (fabsf(m01) > 1e-4f || fabsf(m10) > 1e-4f || fabsf(m12) > 1e-4f ||
        fabsf(m21) > 1e-4f || fabsf(m11 - 1.0f) > 1e-4f)
        return false;
    // And what is left is a rotation rather than a scale or a skew that happens to keep
    // the Y axis, which no draw in this game produces but which would be read as a HUD
    // element if it ever did.
    return fabsf(m00 * m00 + m02 * m02 - 1.0f) < 1e-3f;
}

// `view_space` is pos_matrix_is_view_space() for the draw: the game put these vertices in
// view space itself instead of placing them in the world. See PixelState.
static uint32_t snapshot_state(bool view_space) {
    // Nothing the state is built from has changed since the last draw, so the answer is
    // the last answer. This is the common case by a wide margin -- see State::pixel_dirty.
    if (g_have_last_state && !g_state.pixel_dirty && g_last_state.view_space == view_space) {
#ifdef __vita__
        g_p1_st_skip++;
#endif
        return g_last_state_idx;
    }
    g_state.pixel_dirty = false;
#ifdef __vita__
    auto& sts = batch().states;
    if (sts.capacity() <= sts.size()) sts.reserve(sts.size() + 256u);
    sts.emplace_back();
    PixelState& st = sts.back();
    // Copy ONLY the ~26 BP registers VitaGXM reads (saves ~900 bytes/draw = ~800 KB/frame!)
    const uint32_t* gbp = g_state.bp;
    const uint32_t genmode = gbp[0x00];
    const uint32_t nstages = ((genmode >> 10) & 15u) + 1u;
    st.bp[0x00] = genmode;
    memcpy(st.bp + 0x28, gbp + 0x28, ((nstages + 1u) >> 1) * 4u);
    st.bp[0x40] = gbp[0x40];
    st.bp[0x41] = gbp[0x41];
    st.bp[0x59] = gbp[0x59];
    memcpy(st.bp + 0xC0, gbp + 0xC0, nstages * 8u);
    st.bp[0xF3] = gbp[0xF3];
    memcpy(st.bp + 0xF6, gbp + 0xF6, 32u);
    memcpy(st.tev_reg, g_tev_reg, sizeof(g_tev_reg));
    memcpy(st.tev_konst, g_tev_konst, sizeof(g_tev_konst));
    memcpy(st.proj, g_state.xf_regs + 0x20, 24u);
    st.proj[6] = (float)g_state.xf_regs[0x26];
    memcpy(st.viewport, g_state.xf_regs + 0x1A, 24u);
    memset(st.tex_id, 0, sizeof(st.tex_id));
    st.num_texgens = g_state.xf_regs[0x3F] & 15;
    st.num_colors = g_state.xf_regs[0x09] & 3;
    st.view_space = view_space;
    st.clip_disable = g_state.xf_regs[0x05] & 1;
    st.tag = g_draw_tag;
    st.tev_serial = g_state.bp_tev_serial;
    uint32_t used = 0;
    for (uint32_t s = 0; s < nstages; s++) {
        uint32_t order = gbp[0x28 + s / 2] >> ((s & 1) * 12);
        if (order & 0x40) used |= 1u << (order & 7);
    }
    uint32_t nind = (genmode >> 16) & 7;
    for (uint32_t i = 0; i < nind; i++) used |= 1u << ((gbp[0x27] >> (6 * i)) & 7);
    for (uint32_t um = used; um; um &= um - 1u) {
        const int m = __builtin_ctz(um);
        const uint32_t m0 = (m < 4 ? 0x80u : 0xA0u) + (uint32_t)(m & 3);
        st.bp[m0] = gbp[m0];
        if ((g_state.tex_bp_dirty & (1u << m)) != 0u) {
            resolve_texture(st, m);
            g_vita_res_tex[m].id = st.tex_id[m];
            g_vita_res_tex[m].efb = st.tex_is_efb[m];
            g_vita_res_tex[m].efb_fmt = st.tex_efb_fmt[m];
            g_vita_res_tex[m].pal_id = st.tex_pal[m];
            g_vita_res_tex[m].pal_bits = st.tex_pal_bits[m];
            g_state.tex_bp_dirty &= (uint8_t)~(1u << m);
        } else {
            const TexLookup& r = g_vita_res_tex[m];
            st.tex_id[m] = r.id;
            st.tex_is_efb[m] = r.efb;
            st.tex_efb_fmt[m] = (uint8_t)r.efb_fmt;
            st.tex_pal[m] = r.pal_id;
            st.tex_pal_bits[m] = (uint8_t)r.pal_bits;
        }
    }
    if (g_have_last_state && g_last_state_idx + 1u < sts.size()) {
        const PixelState& prev = sts[g_last_state_idx];
        if (st.tev_serial == prev.tev_serial &&
            st.bp[0x00] == prev.bp[0x00] &&
            st.bp[0x40] == prev.bp[0x40] &&
            st.bp[0x41] == prev.bp[0x41] &&
            st.bp[0x59] == prev.bp[0x59] &&
            st.bp[0xF3] == prev.bp[0xF3] &&
            memcmp(st.tex_id, prev.tex_id, sizeof(st.tex_id)) == 0 &&
            memcmp(st.tev_reg, prev.tev_reg, sizeof(st.tev_reg)) == 0 &&
            memcmp(st.tev_konst, prev.tev_konst, sizeof(st.tev_konst)) == 0 &&
            memcmp(st.bp + 0xF6, prev.bp + 0xF6, 32u) == 0 &&
            memcmp(st.proj, prev.proj, sizeof(st.proj)) == 0 &&
            memcmp(st.viewport, prev.viewport, sizeof(st.viewport)) == 0) {
            bool wrap_same = true;
            for (int m = 0; m < 8; m++) {
                if (used & (1u << m)) {
                    uint32_t m0 = (m < 4 ? 0x80u : 0xA0u) + (uint32_t)(m & 3);
                    if (st.bp[m0] != prev.bp[m0]) { wrap_same = false; break; }
                }
            }
            if (wrap_same) {
                sts.pop_back();
                g_p1_st_dedup++;
                return g_last_state_idx;
            }
        }
    }
    g_p1_st_emit++;
    g_last_state.view_space = view_space;
    g_have_last_state = true;
    g_last_state_idx = (uint32_t)sts.size() - 1u;
    return g_last_state_idx;
#else
    PixelState st;
    memset(&st, 0, sizeof(st));
    st.view_space = view_space;
    memcpy(st.bp, g_state.bp, sizeof(st.bp));
    memcpy(st.tev_reg, g_tev_reg, sizeof(g_tev_reg));
    memcpy(st.tev_konst, g_tev_konst, sizeof(g_tev_konst));
    for (int i = 0; i < 6; i++) st.proj[i] = xfr_f(0x20 + i);
    st.proj[6] = (float)g_state.xf_regs[0x26];
    for (int i = 0; i < 6; i++) st.viewport[i] = xfr_f(0x1A + i);
    st.num_texgens = g_state.xf_regs[0x3F] & 15;
    st.num_colors = g_state.xf_regs[0x09] & 3;
    st.clip_disable = g_state.xf_regs[0x05] & 1;
    st.tag = g_draw_tag;
    // Textures referenced by TEV stages and indirect stages.
    uint32_t genmode = g_state.bp[0x00];
    uint32_t nstages = ((genmode >> 10) & 15) + 1;
    uint32_t used = 0;
    for (uint32_t s = 0; s < nstages; s++) {
        uint32_t order = g_state.bp[0x28 + s / 2] >> ((s & 1) * 12);
        if (order & 0x40) used |= 1u << (order & 7);
    }
    uint32_t nind = (genmode >> 16) & 7;
    for (uint32_t i = 0; i < nind; i++) used |= 1u << ((g_state.bp[0x27] >> (6 * i)) & 7);
    for (int m = 0; m < 8; m++)
        if (used & (1u << m)) resolve_texture(st, m);
    if (g_have_last_state && memcmp(&st, &g_last_state, sizeof(st)) == 0) return g_last_state_idx;
    g_last_state = st;
    g_have_last_state = true;
    auto& sts = batch().states;
    g_last_state_idx = (uint32_t)sts.size();
    sts.push_back(st);
    return g_last_state_idx;
#endif
}

// ---------------------------------------------------------------------------
// Deferred transform
//
// Decoding a vertex reads guest memory -- the arrays its indices point into -- which the
// game may change as soon as the draw is issued, so it happens when the draw arrives, on
// the guest thread. Transforming and lighting it reads only the decoded vertex and XF
// state, and that XF state is small and changes rarely within a frame. So each draw
// records its decoded vertices and which snapshot of each XF region it saw (a region is
// copied only when it has changed since the last draw), and the transform runs after the
// frame is submitted, on worker threads, while the guest gets on with the next frame. The
// output is the same either way.
//
// GCN_XF_SYNC=1 transforms each draw as it arrives instead, which the diagnostics that
// read transformed vertices on the guest thread (GCN_TRACE_FRAME, GCN_GXSTATS,
// GCN_MTXLOG) also select. GCN_XF_THREADS sets how many threads share a frame (default 2).
// ---------------------------------------------------------------------------
struct XfDraw {
    uint32_t first_in, first_out, count, seq;
    uint32_t snap[XF_REGIONS];   // offsets into Pending::snap
    bool has_nrm;
    uint32_t cmd;                // the Batch::cmds entry drawing it; ~0 if none
    uint8_t col_desc[2], col_fmt[2];   // how each colour was read, for GCN_LIGHTLOG
};

struct Pending {
    std::vector<InVertex> in;
    std::vector<XfDraw> draws;
    std::vector<uint32_t> snap;
    // Each region's latest page table, and the generation it was built at; each block's
    // latest copy, and the generation that was. ~0 is a generation never seen.
    uint32_t snap_gen[XF_REGIONS];
    uint32_t snap_off[XF_REGIONS];
    uint32_t blk_gen[XF_REGIONS][17];
    uint32_t blk_off[XF_REGIONS][17];
    Pending() { clear(); }
    void clear() {
        in.clear();
        draws.clear();
        snap.clear();
        memset(snap_gen, 0xFF, sizeof(snap_gen));
        memset(blk_gen, 0xFF, sizeof(blk_gen));
    }
};

static bool xf_sync() {
#ifdef __vita__
    return false;
#else
    static const bool sync = getenv("GCN_XF_SYNC") || getenv("GCN_TRACE_FRAME") ||
                             getenv("GCN_GXSTATS") || getenv("GCN_MTXLOG");
    return sync;
#endif
}

// Pendings are recycled with their capacity, as batches are.
static std::mutex g_pend_pool_mutex;
static std::vector<std::unique_ptr<Pending>> g_pend_pool;

static Pending& pending() {
    if (!g_pending) {
        std::lock_guard<std::mutex> lk(g_pend_pool_mutex);
        if (!g_pend_pool.empty()) {
            g_pending = std::move(g_pend_pool.back());
            g_pend_pool.pop_back();
        } else {
            g_pending = std::make_unique<Pending>();
        }
    }
    return *g_pending;
}

static void recycle_pending(std::unique_ptr<Pending> p) {
    p->clear();
    std::lock_guard<std::mutex> lk(g_pend_pool_mutex);
#ifdef __vita__
    if (g_pend_pool.size() < 2) g_pend_pool.push_back(std::move(p));
#else
    if (g_pend_pool.size() < 4) g_pend_pool.push_back(std::move(p));
#endif
}

// Where vertex `v` of a command goes in Batch::packed, and at what stride; null for a
// command with no draw to pack.
static uint8_t* packed_dest(Batch& b, uint32_t cmd, uint32_t v, uint32_t& stride) {
    if (cmd == ~0u || b.packed.empty()) return nullptr;
    const Cmd& c = b.cmds[cmd];
    stride = packed_stride(draw_ntex(b.states[c.state]));
    return b.packed.data() + (size_t)((int64_t)c.base_vertex + v) * stride;
}

// Lays out Batch::packed (see there): a region per texture coordinate count, each draw's
// vertices in it in the order they were drawn, and each command's base_vertex. Packing
// itself is done as the vertices are transformed, while they are still in cache.
static void layout_packed(Batch& b) {
    size_t count[9] = {};
    for (const Cmd& c : b.cmds)
        if (c.type == CmdType::Draw) count[draw_ntex(b.states[c.state])] += c.vcount;
    size_t bytes = 0, next[9];
    for (uint32_t n = 0; n < 9; n++) {
        const uint32_t s = packed_stride(n);
        bytes = (bytes + s - 1) / s * s;
        next[n] = bytes / s;  // the region's first vertex, in vertices of its own stride
        bytes += count[n] * s;
    }
    for (Cmd& c : b.cmds) {
        if (c.type != CmdType::Draw) continue;
        size_t& at = next[draw_ntex(b.states[c.state])];
        c.base_vertex = (int32_t)((int64_t)at - c.vfirst);
        at += c.vcount;
    }
    b.packed.resize(bytes);
}

// GX's texture offsets for lines and points (GXEnableTexOffsets with GXSetLineWidth's or
// GXSetPointSize's offset): the rasteriser widens a line into a quad and runs a texture
// coordinate's s from its value to value + 1/n across the width (SU_LPSIZE bits 16-18 for
// lines and 19-21 for points give n as 16, 8, 4, 2 or 1; s and t both, for a point),
// per coordinate enabled in its SU_SSIZE register (bit 18 lines, 19 points). A game draws
// antialiased lines this way, from a texture whose alpha is a profile across u that is
// clear at both edges. GL draws a line one pixel wide with no coordinate across it, so
// each line samples the middle of its range instead -- with s at the edge, as it was, every
// such line drew fully transparent.
static void line_point_tex_offset(const Batch& b, uint32_t cmd, uint8_t* dst, uint32_t stride, uint32_t n) {
    const Cmd& c = b.cmds[cmd];
    if (c.prim != 1 && c.prim != 2) return;
    const PixelState& st = b.states[c.state];
    static const float kOffset[8] = {0.0f, 1.0f / 16, 1.0f / 8, 1.0f / 4, 1.0f / 2, 1.0f, 1.0f, 1.0f};
    const uint32_t lp = st.bp[0x22];
    const float off = kOffset[c.prim == 1 ? (lp >> 16) & 7 : (lp >> 19) & 7] * 0.5f;
    if (off == 0.0f) return;
    const uint32_t ntex = draw_ntex(st), bit = c.prim == 1 ? 18 : 19;
    for (uint32_t t = 0; t < ntex; t++) {
        if (!((st.bp[0x30 + 2 * t] >> bit) & 1)) continue;
        uint8_t* p = dst + kPackedHead + 12 * t;
        for (uint32_t i = 0; i < n; i++, p += stride) {
            float tc[3];
            memcpy(tc, p, sizeof(tc));
            tc[0] += off * tc[2];
            if (c.prim == 2) tc[1] += off * tc[2];
            memcpy(p, tc, sizeof(tc));
        }
    }
}

// For a batch whose vertices were transformed as they arrived (xf_sync): packs them all.
static void pack_all(Batch& b) {
#ifdef __vita__
    (void)b;
    return;
#endif
    layout_packed(b);
    for (size_t i = 0; i < b.cmds.size(); i++) {
        if (b.cmds[i].type != CmdType::Draw) continue;
        const Cmd& c = b.cmds[i];
        uint32_t stride;
        uint8_t* dst = packed_dest(b, (uint32_t)i, c.vfirst, stride);
        uint8_t* const first = dst;
        for (uint32_t v = c.vfirst; v < c.vfirst + c.vcount; v++, dst += stride) memcpy(dst, &b.verts[v], stride);
        line_point_tex_offset(b, (uint32_t)i, first, stride, c.vcount);
    }
}

// The snapshot offsets the current plan was loaded from (see transform_draw). A frame's
// draws are mostly runs of small primitives under one set of registers -- a room's
// display lists are thousands of four-vertex fans -- so the plan, the cached matrices and
// the lights are each kept until the snapshot they came from changes. Forgotten at the
// start of each frame's share (transform_range), since snapshots are reused.
static bool xfstats_on() {  // on first use: the app sets its environment after static init
    static const bool on = getenv("GCN_XFSTATS") != nullptr;
    return on;
}
static std::mutex g_stats_mutex;
static XfStats g_stats;

static void count_draw_stats(XfCtx& ctx, const XfDraw& d) {
    XfStats& S = ctx.stats;
    const uint64_t n = d.count;
    S.verts += n;
    if (d.has_nrm) S.nrm += n;
    auto nlights = [](uint32_t ctrl) {
        return (uint64_t)__builtin_popcount(((ctrl >> 2) & 0xF) | (((ctrl >> 11) & 0xF) << 4));
    };
    for (uint32_t ch = 0; ch < ctx.numcol; ch++) {
        if (ctx.chan[ch].cctrl & 2) { S.lit += n; S.lights += n * nlights(ctx.chan[ch].cctrl); }
        if (ctx.chan[ch].actrl & 2) { S.alit += n; S.lights += n * nlights(ctx.chan[ch].actrl); }
    }
    S.texgens += n * ctx.ntex;
    for (uint32_t t = 0; t < ctx.ntex && t < 8; t++) {
        if (ctx.gen[t].type == 1) S.emboss += n;
        else if (ctx.gen[t].type == 0 && ctx.dualtex) S.post += n;
    }
}

static void flush_draw_stats(XfCtx& ctx) {
    std::lock_guard<std::mutex> lk(g_stats_mutex);
    g_stats.verts += ctx.stats.verts; g_stats.nrm += ctx.stats.nrm; g_stats.lit += ctx.stats.lit;
    g_stats.alit += ctx.stats.alit; g_stats.lights += ctx.stats.lights; g_stats.texgens += ctx.stats.texgens;
    g_stats.post += ctx.stats.post; g_stats.emboss += ctx.stats.emboss;
    ctx.stats = XfStats{};
}

static void transform_draw(XfCtx& ctx, const Pending& pd, const XfDraw& d, Batch& b) {
    ctx.xf.base = pd.snap.data();
    for (int r = 0; r < XF_REGIONS; r++) ctx.xf.pt[r] = pd.snap.data() + d.snap[r];
    ctx.draw_seq = d.seq;
    if (!ctx.plan_valid || d.snap[XF_REGS] != ctx.plan_snap[XF_REGS]) {
        load_xf_plan(ctx);
    } else {
        if (d.snap[XF_MTX] != ctx.plan_snap[XF_MTX] || d.snap[XF_NRM] != ctx.plan_snap[XF_NRM]) forget_matrices(ctx);
        if (d.snap[XF_POST] != ctx.plan_snap[XF_POST]) ctx.post_loaded = 0;
        if (d.snap[XF_LIGHT] != ctx.plan_snap[XF_LIGHT]) ctx.lights_loaded = 0;
    }
#ifndef __vita__
    {
    static const int lightlog = getenv("GCN_LIGHTLOG") ? atoi(getenv("GCN_LIGHTLOG")) : 0;
    if (lightlog && (int)d.count >= lightlog) {
        uint64_t h = ctx.numcol;
        auto mix = [&](uint32_t w) { h = (h ^ w) * 0x100000001B3ull; };
        for (int c = 0; c < 2; c++) {
            mix(ctx.chan[c].cctrl); mix(ctx.chan[c].actrl); mix(tw(ctx, XF_REGS, 0x0C + c)); mix(tw(ctx, XF_REGS, 0x0A + c));
            uint32_t ctrl = ctx.chan[c].cctrl | ctx.chan[c].actrl;
            uint32_t mask = ((ctrl >> 2) & 0xF) | (((ctrl >> 11) & 0xF) << 4);
            for (int i = 0; i < 8; i++)
                if (mask & (1u << i))
                    for (int w = 3; w < 10; w++) mix(tw(ctx, XF_LIGHT, i * 0x10 + w));
        }
        static std::mutex seen_mutex;
        static std::unordered_set<uint64_t> seen;
        bool fresh;
        {
            std::lock_guard<std::mutex> lk(seen_mutex);
            fresh = seen.insert(h).second;
        }
        if (fresh) {
            const InVertex& v0 = pd.in[d.first_in];
            std::unordered_set<uint32_t> alphas;
            for (uint32_t i = 0; i < d.count; i++) alphas.insert(pd.in[d.first_in + i].col[0] & 0xFF);
            fprintf(stderr, "[light]   raw col0:");
            for (uint32_t i = 0; i < d.count && i < 8; i++) fprintf(stderr, " %08X", pd.in[d.first_in + i].col[0]);
            fprintf(stderr, "  distinct alphas=%zu  col0 desc=%u fmt=%u col1 desc=%u fmt=%u arrays %08X/%u %08X/%u\n", alphas.size(),
                    d.col_desc[0], d.col_fmt[0], d.col_desc[1], d.col_fmt[1],
                    g_state.cp[0xA2], g_state.cp[0xB2], g_state.cp[0xA3], g_state.cp[0xB3]);
            fprintf(stderr, "[light] draw of %u verts (numcol %u, v0 col %08X %08X): chan0 cctrl=%04X actrl=%04X mat=%08X amb=%08X | chan1 cctrl=%04X actrl=%04X mat=%08X amb=%08X\n", d.count,
                    ctx.numcol, v0.col[0], v0.col[1], ctx.chan[0].cctrl, ctx.chan[0].actrl, tw(ctx, XF_REGS, 0x0C), tw(ctx, XF_REGS, 0x0A), ctx.chan[1].cctrl, ctx.chan[1].actrl, tw(ctx, XF_REGS, 0x0D), tw(ctx, XF_REGS, 0x0B));
            for (int c = 0; c < 2; c++) {
                uint32_t ctrl = ctx.chan[c].cctrl | ctx.chan[c].actrl;
                uint32_t mask = ((ctrl >> 2) & 0xF) | (((ctrl >> 11) & 0xF) << 4);
                for (int i = 0; i < 8; i++) {
                    if (!(mask & (1u << i))) continue;
                    load_light(ctx, i);
                    const LightParams& L = ctx.lights[i];
                    fprintf(stderr, "[light]   chan%d light%d col=%08X pos=%.1f,%.1f,%.1f dir=%.2f,%.2f,%.2f cos=%.2f,%.2f,%.2f dist=%.2f,%.2f,%.2f\n", c, i, tw(ctx, XF_LIGHT, i * 0x10 + 3),
                            L.pos.x, L.pos.y, L.pos.z, L.dir.x, L.dir.y, L.dir.z, L.cosatt.x, L.cosatt.y, L.cosatt.z, L.distatt.x, L.distatt.y, L.distatt.z);
                }
            }
        }
    }
    }
#endif
    ctx.plan_valid = true;
    memcpy(ctx.plan_snap, d.snap, sizeof(ctx.plan_snap));
    if (xfstats_on()) count_draw_stats(ctx, d);
    const InVertex* in = pd.in.data() + d.first_in;
    GpuVertex* out = b.verts.data() + d.first_out;
    uint32_t stride = 0;
    uint8_t* dst = packed_dest(b, d.cmd, d.first_out, stride);
    if (!dst) {
#ifdef __vita__
        // Fast bulk path for unlit 2D/UI draws (e.g. Name Entry & text boxes: 164 draws / 3,275 verts):
        // hoists matrix, color channel, and texgen checks outside the vertex loop.
        if (!d.has_nrm && ctx.numcol <= 1u && !ctx.dualtex && ctx.ntex <= 1u &&
            (ctx.numcol == 0u || !((ctx.chan[0].cctrl | ctx.chan[0].actrl) & 2u)) &&
            (ctx.ntex == 0u || (ctx.gen[0].type == 0u && !ctx.gen[0].proj && ctx.gen[0].row == 5u))) {
            const uint32_t cctrl = ctx.numcol ? ctx.chan[0].cctrl : 0u;
            const uint32_t actrl = ctx.numcol ? ctx.chan[0].actrl : 0u;
            const bool const_col = (ctx.numcol == 0u || ctx.chan[0].const_unlit);
            const uint32_t fixed_col = ctx.numcol ? ctx.chan[0].packed_const : 0xFFFFFFFFu;
            const bool vtx_rgba = (ctx.numcol == 1u && ((cctrl & 1u) != 0u) && ((actrl & 1u) != 0u));
            const bool has_tex0 = (ctx.ntex == 1u);
            const float z0 = (has_tex0 && ctx.gen[0].form == 0u) ? 1.0f : 0.0f;
            uint32_t cur_pm_id = ~0u;
            const float* pm = nullptr;
            uint32_t cur_tm_id = ~0u;
            const float* tm = nullptr;
            bool tm_ident = false;
            for (uint32_t i = 0; i < d.count; i++) {
                const InVertex& v = in[i];
                GpuVertex& o = out[i];
                const uint32_t pid = v.pnmtx & 63u;
                if (pid != cur_pm_id) {
                    cur_pm_id = pid;
                    pm = get_posmtx(ctx, v.pnmtx);
                }
                const float vx = v.pos[0], vy = v.pos[1], vz = v.pos[2];
                o.pos[0] = pm[0] * vx + pm[1] * vy + pm[2] * vz + pm[3];
                o.pos[1] = pm[4] * vx + pm[5] * vy + pm[6] * vz + pm[7];
                o.pos[2] = pm[8] * vx + pm[9] * vy + pm[10] * vz + pm[11];
                uint32_t c0;
                if (const_col) c0 = fixed_col;
                else if (vtx_rgba) c0 = v.col[0];
                else c0 = compute_color(ctx, 0, v, Vec3{o.pos[0], o.pos[1], o.pos[2]}, Vec3{0, 0, 1});
                o.col[0][0] = (uint8_t)(c0 >> 24);
                o.col[0][1] = (uint8_t)(c0 >> 16);
                o.col[0][2] = (uint8_t)(c0 >> 8);
                o.col[0][3] = (uint8_t)c0;
                o.col[1][0] = o.col[1][1] = o.col[1][2] = o.col[1][3] = 255u;
                if (has_tex0) {
                    const uint32_t tid = v.texmtx[0];
                    if (tid != cur_tm_id) {
                        cur_tm_id = tid;
                        tm = texgen_matrix(ctx, 0, v.texmtx[0]);
                        tm_ident = ctx.texmtx_ident[0];
                    }
                    const float s0 = v.tex[0][0], t0 = v.tex[0][1];
                    if (tm_ident) {
                        o.tex[0][0] = s0; o.tex[0][1] = t0; o.tex[0][2] = 1.0f;
                    } else {
                        o.tex[0][0] = tm[0] * s0 + tm[1] * t0 + tm[2] * z0 + tm[3];
                        o.tex[0][1] = tm[4] * s0 + tm[5] * t0 + tm[6] * z0 + tm[7];
                        o.tex[0][2] = 1.0f;
                    }
                }
            }
            return;
        }
#endif
        for (uint32_t i = 0; i < d.count; i++) transform_vertex(ctx, in[i], out[i], d.has_nrm);
        return;
    }
    uint8_t* const first = dst;
    for (uint32_t i = 0; i < d.count; i++, dst += stride) {
        transform_vertex(ctx, in[i], out[i], d.has_nrm);
        memcpy(dst, &out[i], stride);
    }
    line_point_tex_offset(b, d.cmd, first, stride, d.count);
}

static void transform_range(XfCtx& ctx, const Pending& pd, size_t lo, size_t hi, Batch& b) {
    ctx.plan_valid = false;
    for (size_t i = lo; i < hi; i++) transform_draw(ctx, pd, pd.draws[i], b);
    if (xfstats_on()) flush_draw_stats(ctx);
}

#ifndef __vita__
static void transform_range(const Pending& pd, size_t lo, size_t hi, Batch& b) {
    transform_range(t_xf_ctx, pd, lo, hi, b);
}
#else
static void transform_range(const Pending& pd, size_t lo, size_t hi, Batch& b) {
    transform_range(g_vita_ctx[0], pd, lo, hi, b);
}
#endif

// A frame's draws, handed out a chunk at a time to whichever of the worker and its helpers
// is free. They were split into equal shares of vertices, one per thread, but a vertex's
// cost varies severalfold with its lighting and texgens: in a scene of lit, skinned models
// beside plain ones one share took two and a half times the other, and the thread with the
// light share sat idle while the frame waited on the heavy one.
struct XfShare {
    const Pending* pd;
    Batch* batch;
    size_t n;
    std::atomic<size_t> next{0};
};
static void transform_share(XfShare& s) {
    constexpr size_t kChunk = 128;   // draws: most are 4-8 vertices, a few thousands
    for (;;) {
        const size_t lo = s.next.fetch_add(kChunk, std::memory_order_relaxed);
        if (lo >= s.n) return;
        transform_range(*s.pd, lo, std::min(s.n, lo + kChunk), *s.batch);
    }
}

#ifdef __vita__
static SceUID g_vh_start_sema = -1;
static SceUID g_vh_done_sema = -1;
static XfShare* g_vh_share = nullptr;

static void vita_xf_helper_loop() {
    plat_thread_role(ThreadRole::RenderWorker, "gx-xf-h");
    for (;;) {
        sceKernelWaitSema(g_vh_start_sema, 1, nullptr);
        XfShare* s = g_vh_share;
        if (s) {
            constexpr size_t kChunk = 32;
            for (;;) {
                const size_t lo = s->next.fetch_add(kChunk, std::memory_order_relaxed);
                if (lo >= s->n) break;
                transform_range(g_vita_ctx[1], *s->pd, lo, std::min(s->n, lo + kChunk), *s->batch);
            }
        }
        sceKernelSignalSema(g_vh_done_sema, 1);
    }
}

static void vita_clear_pending(Pending* pd) {
    if (pd) pd->clear();
}

#ifdef __vita__
static uint32_t g_p1_dl_hit = 0, g_p1_dl_miss = 0, g_p1_dl_verts = 0, g_p1_cpu_verts = 0, g_p1_dl_fallback = 0;
static uint32_t g_p1_fb_r[8] = {}; // 0:sz, 1:dual_pn, 2:ntex, 3:tg, 4:nl, 5:prim, 6:pnmtx, 7:texmtx
static uint32_t g_p1_fb_tg_sample = 0, g_p1_lc_hit = 0, g_p1_lc_miss = 0, g_p1_tg_hit = 0, g_p1_tg_miss = 0;
#endif
static std::atomic<uint32_t> g_vita_xf_us{0};
static std::atomic<uint32_t> g_vita_ndraws{0};
uint32_t vita_take_xf_us() { return g_vita_xf_us.exchange(0, std::memory_order_relaxed); }
uint32_t vita_take_ndraws() { return g_vita_ndraws.exchange(0, std::memory_order_relaxed); }

static void vita_parallel_transform(Pending* pdp, Batch& b) {
    if (!pdp || pdp->draws.empty()) return;
    auto t0 = std::chrono::steady_clock::now();
    const Pending& pd = *pdp;
    const size_t n = pd.draws.size();
    g_vita_ndraws.store((uint32_t)n, std::memory_order_relaxed);
    // Dedicated Core 2 async xf_worker: run single-threaded on Core 2 so Core 0 (Guest PPC)
    // and Core 1 (FE decode + GPU render) never suffer helper-thread preemption!
    transform_range(g_vita_ctx[0], pd, 0, n, b);
    pdp->clear();
    g_vita_xf_us.fetch_add((uint32_t)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
}
#endif

// Helpers that take a share of each frame alongside the worker.
struct XfHelper {
    std::thread thread;
    std::mutex m;
    std::condition_variable cv;
    XfShare* share = nullptr;
    bool busy = false;
};
static std::vector<std::unique_ptr<XfHelper>> g_helpers;

static void helper_main(XfHelper* h) {
    plat_thread_role(ThreadRole::RenderWorker, "gx-transform");
    for (;;) {
        std::unique_lock<std::mutex> lk(h->m);
        h->cv.wait(lk, [h] { return h->busy && h->share; });
        XfShare* share = h->share;
        lk.unlock();
        transform_share(*share);
        lk.lock();
        h->share = nullptr;
        h->busy = false;
        h->cv.notify_all();
    }
}

static void transform_pending(const Pending& pd, Batch& b) {
    static const int threads = [] {
#ifdef __vita__
        return 1;
#else
        const char* e = getenv("GCN_XF_THREADS");
        const int n = e ? atoi(e) : 2;
        return n < 1 ? 1 : n > 8 ? 8 : n;
#endif
    }();
    while ((int)g_helpers.size() < threads - 1) {
        auto h = std::make_unique<XfHelper>();
        h->thread = std::thread(helper_main, h.get());
        h->thread.detach();
        g_helpers.push_back(std::move(h));
    }
    const size_t n = pd.draws.size();
#ifndef __vita__
    layout_packed(b);
#endif
    if (threads == 1 || n < 64) {
        transform_range(pd, 0, n, b);
        return;
    }
    XfShare share;
    share.pd = &pd;
    share.batch = &b;
    share.n = n;
    for (int k = 1; k < threads; k++) {
        XfHelper* h = g_helpers[k - 1].get();
        std::lock_guard<std::mutex> lk(h->m);
        h->share = &share;
        h->busy = true;
        h->cv.notify_all();
    }
    transform_share(share);
    for (int k = 1; k < threads; k++) {
        XfHelper* h = g_helpers[k - 1].get();
        std::unique_lock<std::mutex> lk(h->m);
        h->cv.wait(lk, [h] { return !h->busy; });
    }
}

// The worker: transforms each submitted frame, then hands it to the renderer, in order.
struct XfJob {
    std::unique_ptr<Batch> batch;
    std::unique_ptr<Pending> pending;
};
static std::mutex g_xf_mutex;
static std::condition_variable g_xf_cv;
static std::deque<XfJob> g_xf_jobs;
static constexpr size_t kMaxXfJobs = 1;
#ifdef __vita__
static SceUID g_xf_work_sema = -1;
static SceUID g_xf_space_sema = -1;
static void xf_vita_semas_init() {
    if (g_xf_work_sema < 0) g_xf_work_sema = sceKernelCreateSema("gcn_xfw", 0, 0, 1, nullptr);
    if (g_xf_space_sema < 0) g_xf_space_sema = sceKernelCreateSema("gcn_xfs", 0, 0, 1, nullptr);
}
#endif

static void xf_worker() {
    plat_thread_role(ThreadRole::RenderWorker, "gx-transform");
    for (;;) {
        XfJob job;
        {
            std::unique_lock<std::mutex> lk(g_xf_mutex);
#ifdef __vita__
            while (g_xf_jobs.empty()) {
                lk.unlock();
                sceKernelWaitSema(g_xf_work_sema, 1, nullptr);
                lk.lock();
            }
#else
            g_xf_cv.wait(lk, [] { return !g_xf_jobs.empty(); });
#endif
            job = std::move(g_xf_jobs.front());
        }
        if (!job.pending) {  // nothing to transform; queued to keep its place (flush_batch)
            submit_batch(std::move(job.batch));
            std::lock_guard<std::mutex> lk(g_xf_mutex);
            g_xf_jobs.pop_front();
#ifdef __vita__
            sceKernelSignalSema(g_xf_space_sema, 1);
#else
            g_xf_cv.notify_all();
#endif
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
#ifdef __vita__
        vita_parallel_transform(job.pending.get(), *job.batch);
#else
        transform_pending(*job.pending, *job.batch);
#endif
        if (frametime_on())
            fprintf(stderr, "[xf] %zu draws, %zu vertices transformed in %.2fms\n",
                    job.pending->draws.size(), job.pending->in.size(), ms_since(t0));
        if (xfstats_on()) {
            static uint32_t frames;
            if (++frames % 64 == 0) {
                std::lock_guard<std::mutex> lk(g_stats_mutex);
                const XfStats& S = g_stats;
                const double k = 1.0 / 64;
                fprintf(stderr, "[xfstats] per frame: verts %.0f (nrm %.0f lit %.0f alit %.0f) light evals %.0f  texgens %.0f (post %.0f emboss %.0f)\n",
                        S.verts * k, S.nrm * k, S.lit * k, S.alit * k, S.lights * k, S.texgens * k, S.post * k, S.emboss * k);
                g_stats = XfStats{};
            }
        }
        recycle_pending(std::move(job.pending));
        submit_batch(std::move(job.batch));
        {
            std::lock_guard<std::mutex> lk(g_xf_mutex);
            g_xf_jobs.pop_front();
#ifdef __vita__
            sceKernelSignalSema(g_xf_space_sema, 1);
#else
            g_xf_cv.notify_all();
#endif
        }
    }
}

// Hands a finished frame to the worker, waiting while it has kMaxXfJobs in hand: like the
// render queue, a bound and not a hint.
static void submit_for_transform(std::unique_ptr<Batch> b, std::unique_ptr<Pending> pd) {
    static const bool started = [] {
#ifdef __vita__
        xf_vita_semas_init();
        plat_thread_start([](void*) -> void* { xf_worker(); return nullptr; }, nullptr, 512 << 10);
#else
        std::thread(xf_worker).detach();
#endif
        return true;
    }();
    (void)started;
    std::unique_lock<std::mutex> lk(g_xf_mutex);
    StallTimer stall(Stall::XfFull);
#ifdef __vita__
    while (g_xf_jobs.size() >= kMaxXfJobs) {
        lk.unlock();
        sceKernelWaitSema(g_xf_space_sema, 1, nullptr);
        lk.lock();
    }
#else
    g_xf_cv.wait(lk, [] { return g_xf_jobs.size() < kMaxXfJobs; });
#endif
    g_xf_jobs.push_back({std::move(b), std::move(pd)});
#ifdef __vita__
    sceKernelSignalSema(g_xf_work_sema, 1);
#else
    g_xf_cv.notify_all();
#endif
}

// ---------------------------------------------------------------------------
// Phase 1: Static Display-List VBO Cache + GPU-Side XF State Builder (Vita)
// ---------------------------------------------------------------------------
#ifdef __vita__
struct StaticDlKey {
    uint32_t addr, size, vat;
    uint32_t vcd_lo, vcd_hi, vat_a, vat_b, vat_c;
    uint64_t arr_hash;
    uint64_t content_hash;
    bool operator==(const StaticDlKey& o) const {
        return memcmp(this, &o, sizeof(*this)) == 0;
    }
};
struct StaticDlKeyHash {
    size_t operator()(const StaticDlKey& k) const {
        const uint32_t* p = (const uint32_t*)&k;
        size_t h = 2166136261u;
        for (size_t i = 0; i < sizeof(k) / 4; i++) {
            h ^= p[i];
            h *= 16777619u;
        }
        return h;
    }
};
struct StaticDlEntry {
    uint32_t mesh_id = 0;
    uint32_t vert_count = 0;
    uint32_t index_count = 0;
    uint32_t last_frame = 0;
    uint8_t  mtx_count = 0;      // 0 = rigid (g_defpnmtx); 1 = single per-vtx pnmtx; 2..10 = skinned palette
    uint8_t  mtx_slots[10] = {}; // distinct raw v.pnmtx values mapped to local slot 0..mtx_count-1
};
struct StaticDlFast {
    uint32_t addr, size, vat;
    uint32_t vcd_lo, vcd_hi, vat_a, vat_b, vat_c;
    uint32_t s0, s1, s2, pos_s0;
    uint64_t arr_hash;
    StaticDlEntry* entry_ptr;
    uint32_t has_nrm;
    float last_nrm[3];
};
static constexpr uint32_t kDlFastSets = 512u;
static constexpr uint32_t kDlFastWays = 4u;
static StaticDlFast* g_dl_fast = nullptr;
static uint8_t g_dl_fast_rr[kDlFastSets] = {};
static inline StaticDlFast* dl_fast_table() {
    if (!g_dl_fast) g_dl_fast = new StaticDlFast[kDlFastSets * kDlFastWays]();
    return g_dl_fast;
}
static std::unordered_map<StaticDlKey, StaticDlEntry, StaticDlKeyHash> g_static_dl_cache;
static std::vector<uint32_t> g_dead_meshes;
static uint32_t g_next_static_mesh_id = 1;
static constexpr size_t kMaxStaticMeshes = 2048;

static void static_mesh_take_dead(std::vector<uint32_t>& out) {
    if (g_dead_meshes.empty()) return;
    out.insert(out.end(), g_dead_meshes.begin(), g_dead_meshes.end());
    g_dead_meshes.clear();
}

static void static_mesh_evict() {
    if ((g_frame_counter & 31u) != 0u) return;
    if (g_static_dl_cache.size() <= 512) return;
    bool evicted = false;
    const uint32_t cutoff = (g_frame_counter > 240) ? (g_frame_counter - 240) : 0;
    for (auto it = g_static_dl_cache.begin(); it != g_static_dl_cache.end(); ) {
        if (it->second.last_frame < cutoff) {
            g_dead_meshes.push_back(it->second.mesh_id);
            it = g_static_dl_cache.erase(it);
            evicted = true;
        } else {
            ++it;
        }
    }
    if (g_static_dl_cache.size() > kMaxStaticMeshes) {
        // Hard cap: evict oldest entries
        uint32_t oldest = g_frame_counter;
        for (const auto& kv : g_static_dl_cache)
            if (kv.second.last_frame < oldest) oldest = kv.second.last_frame;
        const uint32_t cut2 = oldest + 30;
        for (auto it = g_static_dl_cache.begin(); it != g_static_dl_cache.end() && g_static_dl_cache.size() > kMaxStaticMeshes - 128; ) {
            if (it->second.last_frame <= cut2) {
                g_dead_meshes.push_back(it->second.mesh_id);
                it = g_static_dl_cache.erase(it);
                evicted = true;
            } else {
                ++it;
            }
        }
    }
    if (evicted && g_dl_fast) {
        memset(g_dl_fast, 0, sizeof(StaticDlFast) * kDlFastSets * kDlFastWays);
        memset(g_dl_fast_rr, 0, sizeof(g_dl_fast_rr));
    }
}

static inline uint64_t fnv64_bytes(uint64_t h, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static inline uint8_t decode_raw_vertex(const Layout& L, const uint8_t*& p, RawGpuVertex& rv) {
    InVertex v;
    decode_vertex(L, p, v);
    rv.pos[0] = v.pos[0]; rv.pos[1] = v.pos[1]; rv.pos[2] = v.pos[2];
    rv.nrm[0] = v.nrm[0]; rv.nrm[1] = v.nrm[1]; rv.nrm[2] = v.nrm[2];
    rv.col0[0] = (uint8_t)(v.col[0] >> 24);
    rv.col0[1] = (uint8_t)(v.col[0] >> 16);
    rv.col0[2] = (uint8_t)(v.col[0] >> 8);
    rv.col0[3] = (uint8_t)(v.col[0]);
    rv.col1[0] = (uint8_t)(v.col[1] >> 24);
    rv.col1[1] = (uint8_t)(v.col[1] >> 16);
    rv.col1[2] = (uint8_t)(v.col[1] >> 8);
    rv.col1[3] = (uint8_t)(v.col[1]);
    for (int t = 0; t < 4; t++) {
        rv.uv[t][0] = v.tex[t][0];
        rv.uv[t][1] = v.tex[t][1];
    }
    rv.mtx_idx = 0.0f;
    return v.pnmtx;
}

struct GpuXfRegInfo {
    bool dualtex;
    uint32_t ntex;
    uint32_t numcol;
    uint32_t c0c, a0c, c1c, a1c;
    uint32_t m_c0, m_a0, m_c1, m_a1, all_lmask;
};

static inline bool gpu_xf_regs_compatible(GpuXfRegInfo& out, int* fail_reason = nullptr) {
    const uint32_t* xfr = g_state.xf_regs;
    out.dualtex = (xfr[0x12] & 1) != 0;
    out.ntex = xfr[0x3F] & 15;
    if (out.ntex > 4) { if (fail_reason) *fail_reason = 2; return false; }
    for (uint32_t t = 0; t < out.ntex; t++) {
        const uint32_t info = xfr[0x40 + t];
        const uint32_t type = (info >> 4) & 7;
        const uint32_t row  = (info >> 7) & 31;
        if (type == 2 || type == 3) continue; // GX_TG_SRTG (color0/color1 -> s,t)
        if (type == 1) {
            // On Vita, bin/tan are 0 in transform_vertex(), so emboss copies o.tex[srcrow].
            const uint32_t srcrow = (info >> 12) & 7u;
            if (srcrow < t) continue;
            if (fail_reason) {
                *fail_reason = 3;
                g_p1_fb_tg_sample = ((type & 0xFu) << 24) | ((row & 0xFFu) << 16) |
                                    ((out.ntex & 0xFu) << 8) | (out.dualtex ? 1u : 0u);
            }
            return false;
        }
        if (type != 0 || (row != 0 && row != 1 && (row < 5 || row > 8))) {
            if (fail_reason) {
                *fail_reason = 3;
                g_p1_fb_tg_sample = ((type & 0xFu) << 24) | ((row & 0xFFu) << 16) |
                                    ((out.ntex & 0xFu) << 8) | (out.dualtex ? 1u : 0u);
            }
            return false;
        }
        if (out.dualtex) {
            const uint32_t post_reg = xfr[0x50 + t];
            if ((post_reg >> 8) & 1) { if (fail_reason) *fail_reason = 1; return false; }
        }
    }
    out.numcol = xfr[0x09] & 3;
    out.c0c = (out.numcol > 0) ? xfr[0x0E] : 0;
    out.a0c = (out.numcol > 0) ? xfr[0x10] : 0;
    out.c1c = (out.numcol > 1) ? xfr[0x0F] : 0;
    out.a1c = (out.numcol > 1) ? xfr[0x11] : 0;
    auto lmask_of = [](uint32_t ctrl) -> uint32_t {
        if (!(ctrl & 2)) return 0;
        return ((ctrl >> 2) & 0xF) | (((ctrl >> 11) & 0xF) << 4);
    };
    out.m_c0 = lmask_of(out.c0c); out.m_a0 = lmask_of(out.a0c);
    out.m_c1 = lmask_of(out.c1c); out.m_a1 = lmask_of(out.a1c);
    out.all_lmask = out.m_c0 | out.m_a0 | out.m_c1 | out.m_a1;
    if (__builtin_popcount(out.all_lmask) > 8) { if (fail_reason) *fail_reason = 4; return false; }
    return true;
}

static uint32_t emit_gpu_xf_state(Batch& b, const GpuXfRegInfo& ri, uint8_t mtx_count,
                                  const uint8_t* mtx_slots, bool has_nrm_attr) {
    const uint32_t* xfr = g_state.xf_regs;
    if (b.xf_states.capacity() <= b.xf_states.size())
        b.xf_states.reserve(b.xf_states.size() + 256);
    b.xf_states.emplace_back();
    GpuXfState& xf = b.xf_states.back();
    if (mtx_count <= 1) {
        const uint8_t pnm = (mtx_count == 1) ? mtx_slots[0] : g_defpnmtx;
        const uint32_t pm_idx = (pnm & 63u) * 4u;
        memcpy(xf.posmtx, g_state.xf_mem + pm_idx, 48u);
        const uint32_t nm_idx = 0x400u + (pnm & 31u) * 3u;
        memcpy(xf.nrmmtx + 0, g_state.xf_mem + nm_idx + 0, 12u);
        memcpy(xf.nrmmtx + 4, g_state.xf_mem + nm_idx + 3, 12u);
        memcpy(xf.nrmmtx + 8, g_state.xf_mem + nm_idx + 6, 12u);
        xf.skin_offset = 0;
        xf.skin_count = 0;
    } else {
        xf.skin_offset = (uint32_t)b.skin_mtxs.size();
        xf.skin_count = mtx_count;
        if (b.skin_mtxs.capacity() < b.skin_mtxs.size() + mtx_count)
            b.skin_mtxs.reserve(b.skin_mtxs.size() + 256);
        for (uint8_t s = 0; s < mtx_count; s++) {
            GpuSkinMtx sm;
            const uint8_t pnm = mtx_slots[s];
            const uint32_t pm_idx = (pnm & 63u) * 4u;
            memcpy(sm.pm, g_state.xf_mem + pm_idx, 48u);
            const uint32_t nm_idx = 0x400u + (pnm & 31u) * 3u;
            memcpy(sm.nm + 0, g_state.xf_mem + nm_idx + 0, 12u); sm.nm[3] = 0.0f;
            memcpy(sm.nm + 4, g_state.xf_mem + nm_idx + 3, 12u); sm.nm[7] = 0.0f;
            memcpy(sm.nm + 8, g_state.xf_mem + nm_idx + 6, 12u); sm.nm[11] = 0.0f;
            b.skin_mtxs.push_back(sm);
        }
    }
    xf.nrmmtx[3] = has_nrm_attr ? 1.0f : 0.0f;
    xf.nrmmtx[7] = (float)ri.numcol;

    struct ChanCache {
        uint32_t c0c, a0c, c1c, a1c, m0, m1, ab0, ab1;
        bool valid;
        float mat[2][4], amb[2][4], cf[2][4], af[2][4], lattn[4];
    };
    static ChanCache s_cc{};
    const uint32_t rm0 = xfr[0x0C], rm1 = xfr[0x0D], ra0 = xfr[0x0A], ra1 = xfr[0x0B];
    if (!s_cc.valid || s_cc.c0c != ri.c0c || s_cc.a0c != ri.a0c || s_cc.c1c != ri.c1c || s_cc.a1c != ri.a1c ||
        s_cc.m0 != rm0 || s_cc.m1 != rm1 || s_cc.ab0 != ra0 || s_cc.ab1 != ra1) {
        auto fill_c = [&](int ch, uint32_t cc, uint32_t ac, uint32_t mr, uint32_t ar) {
            unpack_rgba(mr, s_cc.mat[ch]);
            unpack_rgba(ar, s_cc.amb[ch]);
            s_cc.cf[ch][0] = (cc & 1) ? 1.0f : 0.0f;
            s_cc.cf[ch][1] = (cc & 0x40) ? 1.0f : 0.0f;
            s_cc.cf[ch][2] = (cc & 2) ? 1.0f : 0.0f;
            s_cc.cf[ch][3] = (float)((cc >> 7) & 3);
            s_cc.af[ch][0] = (ac & 1) ? 1.0f : 0.0f;
            s_cc.af[ch][1] = (ac & 0x40) ? 1.0f : 0.0f;
            s_cc.af[ch][2] = (ac & 2) ? 1.0f : 0.0f;
            s_cc.af[ch][3] = (float)((ac >> 7) & 3);
        };
        fill_c(0, ri.c0c, ri.a0c, rm0, ra0);
        fill_c(1, ri.c1c, ri.a1c, rm1, ra1);
        s_cc.lattn[0] = (float)((ri.c0c >> 9) & 3);
        s_cc.lattn[1] = (float)((ri.a0c >> 9) & 3);
        s_cc.lattn[2] = (float)((ri.c1c >> 9) & 3);
        s_cc.lattn[3] = (float)((ri.a1c >> 9) & 3);
        s_cc.c0c = ri.c0c; s_cc.a0c = ri.a0c; s_cc.c1c = ri.c1c; s_cc.a1c = ri.a1c;
        s_cc.m0 = rm0; s_cc.m1 = rm1; s_cc.ab0 = ra0; s_cc.ab1 = ra1;
        s_cc.valid = true;
    }
    memcpy(xf.mat, s_cc.mat, sizeof(xf.mat));
    memcpy(xf.amb, s_cc.amb, sizeof(xf.amb));
    memcpy(xf.cf, s_cc.cf, sizeof(xf.cf));
    memcpy(xf.af, s_cc.af, sizeof(xf.af));
    memcpy(xf.lattn, s_cc.lattn, sizeof(xf.lattn));

    if (ri.all_lmask == 0u) {
        xf.light_set = ~0u;
        xf.nrmmtx[11] = 0.0f;
    } else {
        struct OneLightCache {
            uint32_t gen;
            bool have_dan;
            float col[4], pos_dir[4], dir[4], cos_att[4], dist_att[4], dist_att_n[4];
        };
        static OneLightCache s_l1[8] = {
            {~0u, false}, {~0u, false}, {~0u, false}, {~0u, false},
            {~0u, false}, {~0u, false}, {~0u, false}, {~0u, false}
        };
        struct LightCacheEntry {
            uint32_t gen, c0, a0, c1, a1;
            uint32_t n, frame, idx;
            GpuXfLightSet set;
        };
        static constexpr uint32_t kLCacheN = 8u;
        static LightCacheEntry s_lc[kLCacheN] = {};
        static uint32_t s_lc_rr = 0u;
        const uint32_t lgen = g_state.xf_gen[XF_LIGHT];
        LightCacheEntry* hit = nullptr;
        for (uint32_t i = 0; i < kLCacheN; i++) {
            if (s_lc[i].n != 0u && s_lc[i].gen == lgen &&
                s_lc[i].c0 == ri.c0c && s_lc[i].a0 == ri.a0c &&
                s_lc[i].c1 == ri.c1c && s_lc[i].a1 == ri.a1c) {
                hit = &s_lc[i];
                break;
            }
        }
        auto push_light_set = [&](const GpuXfLightSet& src, uint32_t n) -> uint32_t {
            if (b.light_sets.capacity() <= b.light_sets.size())
                b.light_sets.reserve(b.light_sets.size() + 64u);
            b.light_sets.emplace_back();
            GpuXfLightSet& dst = b.light_sets.back();
            dst.count = n;
            memcpy(dst.lights, src.lights, n * sizeof(GpuXfLight));
            return (uint32_t)b.light_sets.size() - 1u;
        };
        if (hit) {
            g_p1_lc_hit++;
            if (hit->frame != g_frame_counter || hit->idx >= b.light_sets.size()) {
                hit->idx = push_light_set(hit->set, hit->n);
                hit->frame = g_frame_counter;
            }
            xf.light_set = hit->idx;
            xf.nrmmtx[11] = (float)hit->n;
        } else {
            g_p1_lc_miss++;
            uint32_t slot = s_lc_rr++ & (kLCacheN - 1u);
            for (uint32_t i = 0; i < kLCacheN; i++) {
                if (s_lc[i].n == 0u) { slot = i; break; }
            }
            LightCacheEntry& le = s_lc[slot];
            uint32_t nlights = 0;
            for (uint32_t mm = ri.all_lmask; mm && nlights < 8; mm &= mm - 1) {
                const int li = __builtin_ctz(mm);
                OneLightCache& c1 = s_l1[li];
                const uint32_t bgen = g_state.xf_block_gen[0x60u + (uint32_t)li];
                if (c1.gen != bgen) {
                    const uint32_t lb = 0x600u + (uint32_t)li * 0x10u;
                    unpack_rgba(g_state.xf_mem[lb + 3], c1.col);
                    Vec3 lpos = v3(xf_f(lb + 10), xf_f(lb + 11), xf_f(lb + 12));
                    float d2 = dot(lpos, lpos);
                    if (d2 > 1e8f) {
                        Vec3 fn = normalize(lpos);
                        float dist = sqrtf(d2);
                        if (!(dist < 1e15f)) dist = 1e15f;
                        c1.pos_dir[0] = fn.x; c1.pos_dir[1] = fn.y; c1.pos_dir[2] = fn.z; c1.pos_dir[3] = dist;
                    } else {
                        c1.pos_dir[0] = lpos.x; c1.pos_dir[1] = lpos.y; c1.pos_dir[2] = lpos.z; c1.pos_dir[3] = 0.0f;
                    }
                    c1.dir[0] = xf_f(lb + 13); c1.dir[1] = xf_f(lb + 14); c1.dir[2] = xf_f(lb + 15); c1.dir[3] = 0.0f;
                    c1.cos_att[0] = xf_f(lb + 4); c1.cos_att[1] = xf_f(lb + 5); c1.cos_att[2] = xf_f(lb + 6); c1.cos_att[3] = 0.0f;
                    c1.dist_att[0] = xf_f(lb + 7); c1.dist_att[1] = xf_f(lb + 8); c1.dist_att[2] = xf_f(lb + 9); c1.dist_att[3] = 0.0f;
                    c1.have_dan = false;
                    c1.gen = bgen;
                }
                GpuXfLight& gl = le.set.lights[nlights++];
                memcpy(gl.pos_dir, c1.pos_dir, 16u);
                memcpy(gl.col, c1.col, 16u);
                memcpy(gl.dir, c1.dir, 16u);
                memcpy(gl.cos_att, c1.cos_att, 16u);
                const bool spec_norm = (((ri.m_c0 & (1u << li)) && ((ri.c0c >> 9) & 3) == 1 && ((ri.c0c >> 7) & 3) != 0) ||
                                        ((ri.m_a0 & (1u << li)) && ((ri.a0c >> 9) & 3) == 1 && ((ri.a0c >> 7) & 3) != 0) ||
                                        ((ri.m_c1 & (1u << li)) && ((ri.c1c >> 9) & 3) == 1 && ((ri.c1c >> 7) & 3) != 0) ||
                                        ((ri.m_a1 & (1u << li)) && ((ri.a1c >> 9) & 3) == 1 && ((ri.a1c >> 7) & 3) != 0));
                if (spec_norm) {
                    if (!c1.have_dan) {
                        Vec3 dan = normalize(v3(c1.dist_att[0], c1.dist_att[1], c1.dist_att[2]));
                        c1.dist_att_n[0] = dan.x; c1.dist_att_n[1] = dan.y; c1.dist_att_n[2] = dan.z; c1.dist_att_n[3] = 0.0f;
                        c1.have_dan = true;
                    }
                    memcpy(gl.dist_att, c1.dist_att_n, 16u);
                } else {
                    memcpy(gl.dist_att, c1.dist_att, 16u);
                }
                gl.mask[0] = (ri.m_c0 & (1u << li)) ? 1.0f : 0.0f;
                gl.mask[1] = (ri.m_a0 & (1u << li)) ? 1.0f : 0.0f;
                gl.mask[2] = (ri.m_c1 & (1u << li)) ? 1.0f : 0.0f;
                gl.mask[3] = (ri.m_a1 & (1u << li)) ? 1.0f : 0.0f;
            }
            le.set.count = nlights;
            le.gen = lgen;
            le.c0 = ri.c0c; le.a0 = ri.a0c; le.c1 = ri.c1c; le.a1 = ri.a1c;
            le.n = nlights;
            uint32_t reuse_idx = ~0u;
            const size_t ls_sz = b.light_sets.size();
            const size_t scan_lo = ls_sz > 4u ? (ls_sz - 4u) : 0u;
            for (size_t k = ls_sz; k > scan_lo; k--) {
                const GpuXfLightSet& prev = b.light_sets[k - 1u];
                if (prev.count == nlights &&
                    memcmp(prev.lights, le.set.lights, nlights * sizeof(GpuXfLight)) == 0) {
                    reuse_idx = (uint32_t)(k - 1u);
                    break;
                }
            }
            if (reuse_idx != ~0u) {
                le.idx = reuse_idx;
            } else {
                le.idx = push_light_set(le.set, nlights);
            }
            le.frame = g_frame_counter;
            xf.light_set = le.idx;
            xf.nrmmtx[11] = (float)nlights;
        }
    }

    struct TgSlotCache {
        bool valid;
        bool dualtex;
        uint32_t info, tm, tm_g0, tm_g1, pm, pm_g0, pm_g1;
        float tg[4];
        float mtx[12];
    };
    static TgSlotCache s_tg[4] = {};

    for (uint32_t t = 0; t < 4; t++) {
        if (t >= ri.ntex) {
            xf.texgen[t][0] = -1.0f; xf.texgen[t][1] = 0.0f; xf.texgen[t][2] = 0.0f; xf.texgen[t][3] = 0.0f;
            continue;
        }
        const uint32_t info = xfr[0x40 + t];
        const uint32_t type = (info >> 4) & 7;
        if (type == 2 || type == 3) {
            xf.texgen[t][0] = (type == 2) ? 16.0f : 17.0f;
            xf.texgen[t][1] = 0.0f;
            xf.texgen[t][2] = 0.0f;
            xf.texgen[t][3] = 1.0f;
            continue;
        }
        if (type == 1) {
            const uint32_t srcrow = (info >> 12) & 7u;
            memcpy(xf.texgen[t], xf.texgen[srcrow], 16u);
            if (xf.texgen[t][0] >= -0.5f && xf.texgen[t][0] < 15.5f && xf.texgen[t][3] < 0.5f) {
                memcpy(xf.texmtx[t], xf.texmtx[srcrow], 48u);
            }
            continue;
        }
        const uint32_t tm = (g_deftex[t] & 63u) * 4u;
        const uint32_t tm_g0 = g_state.xf_block_gen[tm >> 4];
        const uint32_t tm_g1 = g_state.xf_block_gen[(tm + 11u) >> 4];
        const uint32_t pm = ri.dualtex ? (0x500u + ((xfr[0x50 + t] & 63u) * 4u)) : 0u;
        const uint32_t pm_g0 = ri.dualtex ? g_state.xf_block_gen[pm >> 4] : 0u;
        const uint32_t pm_g1 = ri.dualtex ? g_state.xf_block_gen[(pm + 11u) >> 4] : 0u;
        TgSlotCache& tc = s_tg[t];
        if (__builtin_expect(tc.valid && tc.dualtex == ri.dualtex && tc.info == info &&
                             tc.tm == tm && tc.tm_g0 == tm_g0 && tc.tm_g1 == tm_g1 &&
                             tc.pm == pm && tc.pm_g0 == pm_g0 && tc.pm_g1 == pm_g1, 1)) {
            g_p1_tg_hit++;
            memcpy(xf.texgen[t], tc.tg, 16u);
            if (tc.tg[3] < 0.5f) memcpy(xf.texmtx[t], tc.mtx, 48u);
            continue;
        }
        g_p1_tg_miss++;
        uint32_t proj = (info >> 1) & 1;
        const uint32_t form = (info >> 2) & 1;
        const uint32_t row  = (info >> 7) & 31;
        const uint32_t* tmu = g_state.xf_mem + tm;
        if (!ri.dualtex && !proj && row >= 5u && row <= 8u) {
            if (tmu[0] == 0x3F800000u && tmu[1] == 0u && tmu[2] == 0u && tmu[3] == 0u &&
                tmu[4] == 0u && tmu[5] == 0x3F800000u && tmu[6] == 0u && tmu[7] == 0u) {
                xf.texgen[t][0] = (float)row;
                xf.texgen[t][1] = (form == 0) ? 1.0f : 0.0f;
                xf.texgen[t][2] = 0.0f;
                xf.texgen[t][3] = 1.0f;
                tc.valid = true; tc.dualtex = false; tc.info = info;
                tc.tm = tm; tc.tm_g0 = tm_g0; tc.tm_g1 = tm_g1;
                tc.pm = 0u; tc.pm_g0 = 0u; tc.pm_g1 = 0u;
                memcpy(tc.tg, xf.texgen[t], 16u);
                continue;
            }
        }
        float M0[12];
        memcpy(M0, tmu, 48u);
        if (!proj) { M0[8] = 0.0f; M0[9] = 0.0f; M0[10] = 0.0f; M0[11] = 1.0f; }
        float* M = xf.texmtx[t];
        if (ri.dualtex) {
            float P[12];
            memcpy(P, g_state.xf_mem + pm, 48u);
            for (int r = 0; r < 3; r++) {
                const float p0 = P[r * 4 + 0], p1 = P[r * 4 + 1], p2 = P[r * 4 + 2], p3 = P[r * 4 + 3];
                M[r * 4 + 0] = p0 * M0[0] + p1 * M0[4] + p2 * M0[8];
                M[r * 4 + 1] = p0 * M0[1] + p1 * M0[5] + p2 * M0[9];
                M[r * 4 + 2] = p0 * M0[2] + p1 * M0[6] + p2 * M0[10];
                M[r * 4 + 3] = p0 * M0[3] + p1 * M0[7] + p2 * M0[11] + p3;
            }
            if (M[8] != 0.0f || M[9] != 0.0f || M[10] != 0.0f || M[11] != 1.0f) proj = 1;
        } else {
            memcpy(M, M0, sizeof(M0));
        }
        bool ident = (!proj && row >= 5 && row <= 8 &&
                      M[0] == 1.0f && M[1] == 0.0f && M[2] == 0.0f && M[3] == 0.0f &&
                      M[4] == 0.0f && M[5] == 1.0f && M[6] == 0.0f && M[7] == 0.0f);
        xf.texgen[t][0] = (float)row;
        xf.texgen[t][1] = (form == 0) ? 1.0f : 0.0f;
        xf.texgen[t][2] = (float)proj;
        xf.texgen[t][3] = ident ? 1.0f : 0.0f;
        tc.valid = true; tc.dualtex = ri.dualtex; tc.info = info;
        tc.tm = tm; tc.tm_g0 = tm_g0; tc.tm_g1 = tm_g1;
        tc.pm = pm; tc.pm_g0 = pm_g0; tc.pm_g1 = pm_g1;
        memcpy(tc.tg, xf.texgen[t], 16u);
        if (!ident) memcpy(tc.mtx, M, 48u);
    }

    return (uint32_t)b.xf_states.size() - 1u;
}

bool renderer_try_display_list(uint32_t addr, uint32_t size) {
    if (size < 16 || size > 0x200000) { g_p1_dl_fallback++; g_p1_fb_r[0]++; return false; }
    GpuXfRegInfo ri{};
    int fail_reason = 0;
    if (!gpu_xf_regs_compatible(ri, &fail_reason)) {
        g_p1_dl_fallback++; g_p1_fb_r[fail_reason]++;
        return false;
    }

    const uint8_t* dp = phys_ptr(addr);
    const uint32_t* cp = g_state.cp;
    uint32_t s0, s1, s2;
    memcpy(&s0, dp, 4);
    memcpy(&s1, dp + (size >> 1), 4);
    memcpy(&s2, dp + size - 4, 4);

    // 512-set x 4-way set-associative fast-hit path: skips full DL byte walk, FNV-1a hashing, and unordered_map lookup!
    const uint32_t fset = ((addr >> 5) ^ (size >> 2) ^ (addr >> 16)) & (kDlFastSets - 1u);
    StaticDlFast* fbase = dl_fast_table() + fset * kDlFastWays;
    Batch& b = batch();
    load_decode_defaults();
    StaticDlEntry entry{};
    bool has_nrm_attr = false;
    bool fast_hit = false;

    for (uint32_t fw = 0; fw < kDlFastWays; fw++) {
        StaticDlFast& fe = fbase[fw];
        if (fe.entry_ptr && fe.addr == addr && fe.size == size &&
            fe.vcd_lo == cp[0x50] && fe.vcd_hi == cp[0x60] &&
            fe.vat_a == cp[0x70 + fe.vat] && fe.vat_b == cp[0x80 + fe.vat] && fe.vat_c == cp[0x90 + fe.vat] &&
            fe.s0 == s0 && fe.s1 == s1 && fe.s2 == s2) {
            const Layout& Lf = layout_for((int)fe.vat);
            uint32_t ah32 = 2166136261u;
            auto mix32 = [&](uint32_t x) { ah32 = (ah32 ^ x) * 16777619u; };
            if (Lf.pos_desc >= 2) { mix32(cp[0xA0]); mix32(cp[0xB0]); }
            if (Lf.nrm_desc >= 2) { mix32(cp[0xA1]); mix32(cp[0xB1]); }
            if (Lf.col_desc[0] >= 2) { mix32(cp[0xA2]); mix32(cp[0xB2]); }
            if (Lf.col_desc[1] >= 2) { mix32(cp[0xA3]); mix32(cp[0xB3]); }
            for (int t = 0; t < 4; t++) {
                if (Lf.tex_desc[t] >= 2) { mix32(cp[0xA4 + t]); mix32(cp[0xB4 + t]); }
            }
            uint32_t ps0 = 0;
            if (Lf.pos_desc >= 2 && Lf.arr_base[0]) memcpy(&ps0, Lf.arr_base[0], 4);
            if ((uint64_t)ah32 == fe.arr_hash && ps0 == fe.pos_s0) {
                fe.entry_ptr->last_frame = g_frame_counter;
                entry = *fe.entry_ptr;
                has_nrm_attr = (fe.has_nrm != 0);
                if (has_nrm_attr) memcpy(g_last_nrm, fe.last_nrm, sizeof(g_last_nrm));
                g_p1_dl_hit++;
                fast_hit = true;
                break;
            }
        }
    }

    if (!fast_hit) {
    // Scan DL headers to get vat, vertex count, index count, and purity
    int vat = -1;
    uint32_t total_verts = 0, total_indices = 0;
    uint32_t dpos = 0;
    while (dpos < size) {
        const uint8_t op = dp[dpos];
        if (op == 0x00 || op == 0x48 || op == 0x44) { dpos += 1; continue; }
        const uint8_t prim = op & 0xF8;
        if (prim < 0x80 || prim > 0xA0) { g_p1_dl_fallback++; g_p1_fb_r[5]++; return false; }
        if (dpos + 3 > size) { g_p1_dl_fallback++; g_p1_fb_r[5]++; return false; }
        const int v = op & 7;
        if (vat < 0) vat = v;
        else if (vat != v) { g_p1_dl_fallback++; g_p1_fb_r[5]++; return false; }
        const uint32_t cnt = ((uint32_t)dp[dpos + 1] << 8) | dp[dpos + 2];
        const uint32_t vsz = vertex_size(v);
        const uint32_t n = 3 + vsz * cnt;
        if (dpos + n > size) { g_p1_dl_fallback++; g_p1_fb_r[5]++; return false; }
        total_verts += cnt;
        switch (prim) {
        case PRIM_QUADS: case PRIM_QUADS2: total_indices += (cnt / 4) * 6; break;
        case PRIM_TRIANGLES:               total_indices += (cnt / 3) * 3; break;
        case PRIM_TRISTRIP: case PRIM_TRIFAN: total_indices += (cnt >= 3) ? (cnt - 2) * 3 : 0; break;
        }
        dpos += n;
    }
    if (vat < 0 || total_verts == 0 || total_verts > 65535 || total_indices == 0) {
        g_p1_dl_fallback++; g_p1_fb_r[5]++;
        return false;
    }

    const Layout& L = layout_for(vat);
    if (L.texmtx) { g_p1_dl_fallback++; g_p1_fb_r[7]++; return false; }
    has_nrm_attr = (L.nrm_desc != 0);

    // Build cache key + lightweight content stamp
    uint32_t ah32 = 2166136261u;
    auto mix32 = [&](uint32_t x) { ah32 = (ah32 ^ x) * 16777619u; };
    if (L.pos_desc >= 2) { mix32(cp[0xA0]); mix32(cp[0xB0]); }
    if (L.nrm_desc >= 2) { mix32(cp[0xA1]); mix32(cp[0xB1]); }
    if (L.col_desc[0] >= 2) { mix32(cp[0xA2]); mix32(cp[0xB2]); }
    if (L.col_desc[1] >= 2) { mix32(cp[0xA3]); mix32(cp[0xB3]); }
    for (int t = 0; t < 4; t++) {
        if (L.tex_desc[t] >= 2) { mix32(cp[0xA4 + t]); mix32(cp[0xB4 + t]); }
    }
    const uint64_t ah = (uint64_t)ah32;
    uint64_t ch = 14695981039346656037ull;
    ch = fnv64_bytes(ch, dp, size < 32 ? size : 32);
    if (size > 64) ch = fnv64_bytes(ch, dp + (size >> 1), 32);
    if (size > 32) ch = fnv64_bytes(ch, dp + size - 32, 32);
    if (L.pos_desc >= 2 && L.arr_base[0]) ch = fnv64_bytes(ch, L.arr_base[0], 32);

    StaticDlKey key{};
    key.addr = addr;
    key.size = size;
    key.vat = (uint32_t)vat;
    key.vcd_lo = cp[0x50];
    key.vcd_hi = cp[0x60];
    key.vat_a = cp[0x70 + vat];
    key.vat_b = cp[0x80 + vat];
    key.vat_c = cp[0x90 + vat];
    key.arr_hash = ah;
    key.content_hash = ch;

    auto it = g_static_dl_cache.find(key);
    StaticDlEntry* eptr = nullptr;
    if (it != g_static_dl_cache.end()) {
        it->second.last_frame = g_frame_counter;
        entry = it->second;
        eptr = &it->second;
        g_p1_dl_hit++;
    } else {
        // Decode DL once into RawGpuVertex + uint16_t indices
        StaticMeshUpload up;
        up.verts.resize(total_verts);
        up.indices.resize(total_indices);
        uint8_t mtx_slots[10] = {};
        uint8_t mtx_count = 0;
        bool mtx_overflow = false;
        uint32_t vbase = 0;
        uint16_t* ip = up.indices.data();
        const uint32_t vsz = vertex_size(vat);
        dpos = 0;
        while (dpos < size && !mtx_overflow) {
            const uint8_t op = dp[dpos];
            if (op == 0x00 || op == 0x48 || op == 0x44) { dpos += 1; continue; }
            const uint8_t prim = op & 0xF8;
            const uint32_t cnt = ((uint32_t)dp[dpos + 1] << 8) | dp[dpos + 2];
            const uint8_t* vp = dp + dpos + 3;
            for (uint32_t i = 0; i < cnt; i++) {
                uint8_t pnm = decode_raw_vertex(L, vp, up.verts[vbase + i]);
                if (L.pnmtx) {
                    uint8_t slot = 0xFF;
                    for (uint8_t k = 0; k < mtx_count; k++) {
                        if (mtx_slots[k] == pnm) { slot = k; break; }
                    }
                    if (slot == 0xFF) {
                        if (mtx_count < 10) {
                            slot = mtx_count;
                            mtx_slots[mtx_count++] = pnm;
                        } else {
                            mtx_overflow = true;
                            break;
                        }
                    }
                    up.verts[vbase + i].mtx_idx = (float)slot;
                }
            }
            if (mtx_overflow) break;
            auto push = [&](uint32_t idx) { *ip++ = (uint16_t)(vbase + idx); };
            switch (prim) {
            case PRIM_QUADS: case PRIM_QUADS2:
                for (uint32_t i = 0; i + 3 < cnt; i += 4) { push(i); push(i + 1); push(i + 2); push(i); push(i + 2); push(i + 3); }
                break;
            case PRIM_TRIANGLES:
                for (uint32_t i = 0; i + 2 < cnt; i += 3) { push(i); push(i + 1); push(i + 2); }
                break;
            case PRIM_TRISTRIP:
                for (uint32_t i = 0; i + 2 < cnt; i++) {
                    if (i & 1) { push(i + 1); push(i); push(i + 2); }
                    else { push(i); push(i + 1); push(i + 2); }
                }
                break;
            case PRIM_TRIFAN:
                for (uint32_t i = 1; i + 1 < cnt; i++) { push(0); push(i); push(i + 1); }
                break;
            }
            vbase += cnt;
            dpos += 3 + vsz * cnt;
        }
        if (mtx_overflow) {
            g_p1_dl_fallback++; g_p1_fb_r[6]++;
            return false;
        }
        if (L.nrm_desc && total_verts > 0) {
            memcpy(g_last_nrm, up.verts[total_verts - 1].nrm, sizeof(g_last_nrm));
        }
        up.mesh_id = g_next_static_mesh_id++;
        const uint32_t actual_idx = (uint32_t)(ip - up.indices.data());
        up.indices.resize(actual_idx);
        entry.mesh_id = up.mesh_id;
        entry.vert_count = total_verts;
        entry.index_count = actual_idx;
        entry.last_frame = g_frame_counter;
        entry.mtx_count = mtx_count;
        memcpy(entry.mtx_slots, mtx_slots, sizeof(entry.mtx_slots));
        auto ins = g_static_dl_cache.emplace(key, entry);
        eptr = &ins.first->second;
        b.new_meshes.push_back(std::move(up));
        g_p1_dl_miss++;
    }
    uint32_t victim = g_dl_fast_rr[fset] & (kDlFastWays - 1u);
    for (uint32_t fw = 0; fw < kDlFastWays; fw++) {
        if (!fbase[fw].entry_ptr) { victim = fw; break; }
    }
    g_dl_fast_rr[fset] = (uint8_t)((victim + 1u) & (kDlFastWays - 1u));
    StaticDlFast& fe = fbase[victim];
    fe.addr = addr; fe.size = size; fe.vat = (uint32_t)vat;
    fe.vcd_lo = key.vcd_lo; fe.vcd_hi = key.vcd_hi;
    fe.vat_a = key.vat_a; fe.vat_b = key.vat_b; fe.vat_c = key.vat_c;
    fe.s0 = s0; fe.s1 = s1; fe.s2 = s2;
    fe.pos_s0 = 0;
    if (L.pos_desc >= 2 && L.arr_base[0]) memcpy(&fe.pos_s0, L.arr_base[0], 4);
    fe.arr_hash = ah;
    fe.entry_ptr = eptr;
    fe.has_nrm = L.nrm_desc ? 1u : 0u;
    memcpy(fe.last_nrm, g_last_nrm, sizeof(fe.last_nrm));
    }

    const uint32_t xf_idx = emit_gpu_xf_state(b, ri, entry.mtx_count, entry.mtx_slots, has_nrm_attr);

    uint32_t st_idx = snapshot_state(false);
    Cmd c{};
    c.type = CmdType::Draw;
    c.prim = 0;
    c.state = st_idx;
    c.first = 0;
    c.count = entry.index_count;
    c.vfirst = 0;
    c.vcount = entry.vert_count;
    c.static_mesh_id = entry.mesh_id;
    c.xf_state = xf_idx;
    b.cmds.push_back(c);
    g_p1_dl_verts += entry.vert_count;
    return true;
}

static bool try_draw_dynamic_gpu_xf(const DrawCall& dc, const Layout& L) {
    // Route large 3D perspective immediate GXBegin draws (e.g. Cobalt Coast shape-animated ocean)
    // directly through VitaGXM's GPU XF vertex shaders instead of CPU xf::transform_vertex().
    if (dc.count < 24u || dc.count > 65535u) return false;
    if (L.texmtx) return false;
    if ((g_state.xf_regs[0x26] & 3u) != 0u) return false; // keep 2D/UI ortho/persp on CPU XF

    uint32_t nidx = 0;
    switch (dc.prim) {
    case PRIM_QUADS: case PRIM_QUADS2: nidx = (dc.count / 4u) * 6u; break;
    case PRIM_TRIANGLES:               nidx = (dc.count / 3u) * 3u; break;
    case PRIM_TRISTRIP: case PRIM_TRIFAN: nidx = (dc.count >= 3u) ? (dc.count - 2u) * 3u : 0u; break;
    default: return false;
    }
    if (nidx == 0u) return false;

    GpuXfRegInfo ri{};
    if (!gpu_xf_regs_compatible(ri)) return false;

    Batch& b = batch();
    const uint32_t vfirst = (uint32_t)b.dyn_raw_verts.size();
    if (b.dyn_raw_verts.capacity() < vfirst + dc.count) {
        size_t need = ((size_t)(vfirst + dc.count) + 4095u) & ~size_t(4095u);
        b.dyn_raw_verts.reserve(need);
    }
    b.dyn_raw_verts.resize(vfirst + dc.count);
    RawGpuVertex* vdst = b.dyn_raw_verts.data() + vfirst;

    uint8_t mtx_slots[10] = {};
    uint8_t mtx_count = 0;
    const uint8_t* vp = dc.data;
    if (!L.pnmtx) {
        const bool fast_f32_sa =
            (L.pos_desc == 1u && L.pos_fmt == 4u && L.pos_cnt == 3u &&
             !L.nbt && (L.nrm_desc == 0u || (L.nrm_desc == 1u && L.nrm_fmt == 4u)) &&
             L.col_desc[0] <= 3u && L.col_desc[1] == 0u &&
             (L.tex_used & ~3u) == 0u);
        if (fast_f32_sa) {
            auto rd_f32_be = [](const uint8_t* q) -> float {
                uint32_t u;
                memcpy(&u, q, 4);
                u = __builtin_bswap32(u);
                float f;
                memcpy(&f, &u, 4);
                return f;
            };
            const bool has_nrm = (L.nrm_desc == 1u);
            const uint32_t c0d = L.col_desc[0];
            const uint32_t c0f = L.col_fmt[0];
            const uint32_t c0sz = L.col_size[0];
            const uint8_t* c0_base = L.arr_base[2];
            const uint32_t c0_str  = L.arr_stride[2];
            const bool has_t0 = (L.tex_used & 1u) != 0u;
            const bool has_t1 = (L.tex_used & 2u) != 0u;
            const uint32_t t0d = L.tex_desc[0], t0cnt = L.tex_cnt[0], t0sz = L.tex_size[0];
            const float t0sc = L.tex_scale[0];
            const CompReader t0rd = L.tex_rd[0];
            const uint8_t* t0_base = L.arr_base[4];
            const uint32_t t0_str  = L.arr_stride[4];
            const uint32_t t0f     = L.tex_fmt[0];
            const uint32_t t1d = L.tex_desc[1], t1cnt = L.tex_cnt[1], t1sz = L.tex_size[1];
            const uint32_t t1f     = L.tex_fmt[1];
            const float t1sc = L.tex_scale[1];
            const CompReader t1rd = L.tex_rd[1];
            const uint8_t* t1_base = L.arr_base[5];
            const uint32_t t1_str  = L.arr_stride[5];
            const float def_nrm[3] = { g_last_nrm[0], g_last_nrm[1], g_last_nrm[2] };
            for (uint32_t i = 0; i < dc.count; i++) {
                RawGpuVertex& rv = vdst[i];
                rv.pos[0] = rd_f32_be(vp + 0);
                rv.pos[1] = rd_f32_be(vp + 4);
                rv.pos[2] = rd_f32_be(vp + 8);
                vp += 12u;
                if (has_nrm) {
                    rv.nrm[0] = rd_f32_be(vp + 0);
                    rv.nrm[1] = rd_f32_be(vp + 4);
                    rv.nrm[2] = rd_f32_be(vp + 8);
                    vp += 12u;
                } else {
                    rv.nrm[0] = def_nrm[0]; rv.nrm[1] = def_nrm[1]; rv.nrm[2] = def_nrm[2];
                }
                if (c0d != 0u) {
                    const uint8_t* cp = vp;
                    if (c0d == 1u) { vp += c0sz; }
                    else if (c0d == 2u) { cp = c0_base + (*vp++) * c0_str; }
                    else { uint32_t idx = ((uint32_t)vp[0] << 8) | vp[1]; vp += 2u; cp = c0_base + idx * c0_str; }
                    if (c0f == 5u) {
                        rv.col0[0] = cp[0]; rv.col0[1] = cp[1]; rv.col0[2] = cp[2]; rv.col0[3] = cp[3];
                    } else if (c0f == 1u) {
                        rv.col0[0] = cp[0]; rv.col0[1] = cp[1]; rv.col0[2] = cp[2]; rv.col0[3] = 255u;
                    } else {
                        uint32_t rgba = read_color(cp, c0f);
                        rv.col0[0] = (uint8_t)(rgba >> 24); rv.col0[1] = (uint8_t)(rgba >> 16);
                        rv.col0[2] = (uint8_t)(rgba >> 8);  rv.col0[3] = (uint8_t)(rgba);
                    }
                } else {
                    rv.col0[0] = 255u; rv.col0[1] = 255u; rv.col0[2] = 255u; rv.col0[3] = 255u;
                }
                rv.col1[0] = 255u; rv.col1[1] = 255u; rv.col1[2] = 255u; rv.col1[3] = 255u;
                if (has_t0) {
                    const uint8_t* tp = vp;
                    if (t0d == 1u) { vp += t0sz * t0cnt; }
                    else if (t0d == 2u) { tp = t0_base + (*vp++) * t0_str; }
                    else { uint32_t idx = ((uint32_t)vp[0] << 8) | vp[1]; vp += 2u; tp = t0_base + idx * t0_str; }
                    if (t0f == 4u && t0cnt == 2u) {
                        rv.uv[0][0] = rd_f32_be(tp + 0);
                        rv.uv[0][1] = rd_f32_be(tp + 4);
                    } else {
                        rv.uv[0][1] = 0.0f;
                        t0rd(tp, rv.uv[0], t0sc);
                    }
                } else {
                    rv.uv[0][0] = 0.0f; rv.uv[0][1] = 0.0f;
                }
                if (has_t1) {
                    const uint8_t* tp = vp;
                    if (t1d == 1u) { vp += t1sz * t1cnt; }
                    else if (t1d == 2u) { tp = t1_base + (*vp++) * t1_str; }
                    else { uint32_t idx = ((uint32_t)vp[0] << 8) | vp[1]; vp += 2u; tp = t1_base + idx * t1_str; }
                    if (t1f == 4u && t1cnt == 2u) {
                        rv.uv[1][0] = rd_f32_be(tp + 0);
                        rv.uv[1][1] = rd_f32_be(tp + 4);
                    } else {
                        rv.uv[1][1] = 0.0f;
                        t1rd(tp, rv.uv[1], t1sc);
                    }
                } else {
                    rv.uv[1][0] = 0.0f; rv.uv[1][1] = 0.0f;
                }
                rv.uv[2][0] = 0.0f; rv.uv[2][1] = 0.0f;
                rv.uv[3][0] = 0.0f; rv.uv[3][1] = 0.0f;
                rv.mtx_idx = 0.0f;
            }
        } else {
            for (uint32_t i = 0; i < dc.count; i++) {
                decode_raw_vertex(L, vp, vdst[i]);
            }
        }
    } else {
        for (uint32_t i = 0; i < dc.count; i++) {
            uint8_t pnm = decode_raw_vertex(L, vp, vdst[i]);
            uint8_t slot = 0xFF;
            for (uint8_t k = 0; k < mtx_count; k++) {
                if (mtx_slots[k] == pnm) { slot = k; break; }
            }
            if (slot == 0xFF) {
                if (mtx_count < 10) {
                    slot = mtx_count;
                    mtx_slots[mtx_count++] = pnm;
                } else {
                    b.dyn_raw_verts.resize(vfirst);
                    return false;
                }
            }
            vdst[i].mtx_idx = (float)slot;
        }
    }

    if (L.nrm_desc) {
        memcpy(g_last_nrm, vdst[dc.count - 1u].nrm, sizeof(g_last_nrm));
    }

    const uint32_t ifirst = (uint32_t)b.dyn_raw_indices.size();
    if (b.dyn_raw_indices.capacity() < ifirst + nidx) {
        size_t need = ((size_t)(ifirst + nidx) + 8191u) & ~size_t(8191u);
        b.dyn_raw_indices.reserve(need);
    }
    b.dyn_raw_indices.resize(ifirst + nidx);
    uint16_t* ip = b.dyn_raw_indices.data() + ifirst;
    switch (dc.prim) {
    case PRIM_QUADS: case PRIM_QUADS2:
        for (uint32_t i = 0; i + 3 < dc.count; i += 4) {
            *ip++ = (uint16_t)(i);     *ip++ = (uint16_t)(i + 1); *ip++ = (uint16_t)(i + 2);
            *ip++ = (uint16_t)(i);     *ip++ = (uint16_t)(i + 2); *ip++ = (uint16_t)(i + 3);
        }
        break;
    case PRIM_TRIANGLES:
        for (uint32_t i = 0; i + 2 < dc.count; i += 3) {
            *ip++ = (uint16_t)(i); *ip++ = (uint16_t)(i + 1); *ip++ = (uint16_t)(i + 2);
        }
        break;
    case PRIM_TRISTRIP:
        for (uint32_t i = 0; i + 2 < dc.count; i++) {
            if (i & 1) { *ip++ = (uint16_t)(i + 1); *ip++ = (uint16_t)(i); *ip++ = (uint16_t)(i + 2); }
            else       { *ip++ = (uint16_t)(i);     *ip++ = (uint16_t)(i + 1); *ip++ = (uint16_t)(i + 2); }
        }
        break;
    case PRIM_TRIFAN:
        for (uint32_t i = 1; i + 1 < dc.count; i++) {
            *ip++ = 0u; *ip++ = (uint16_t)(i); *ip++ = (uint16_t)(i + 1);
        }
        break;
    }
    const uint32_t actual_idx = (uint32_t)(ip - (b.dyn_raw_indices.data() + ifirst));
    b.dyn_raw_indices.resize(ifirst + actual_idx);

    const uint32_t xf_idx = emit_gpu_xf_state(b, ri, mtx_count, mtx_slots, L.nrm_desc != 0);
    const uint32_t st_idx = snapshot_state(false);
    Cmd c{};
    c.type = CmdType::Draw;
    c.prim = 0;
    c.state = st_idx;
    c.first = ifirst;
    c.count = actual_idx;
    c.vfirst = vfirst;
    c.vcount = dc.count;
    c.static_mesh_id = Cmd::kDynRawMeshId;
    c.xf_state = xf_idx;
    b.cmds.push_back(c);
    g_p1_dl_verts += dc.count;
    return true;
}

extern "C" {
alignas(16) float g_vita_sa_ring[262144];
}

void renderer_draw_shape_dl(uint32_t dl_addr, uint32_t dl_size, uint32_t pos_off,
                            uint32_t nrm_off, uint8_t sa_flags, uint8_t tail_bytes) {
    const uint8_t* const dl = phys_ptr(dl_addr);
    const bool p16     = (sa_flags & 1u) != 0u;
    const bool has_nrm = (sa_flags & 2u) != 0u;
    const bool n16     = (sa_flags & 4u) != 0u;
    const uint32_t idx_bytes = (p16 ? 2u : 1u) + (has_nrm ? (n16 ? 2u : 1u) : 0u);
    const uint32_t in_stride = idx_bytes + (uint32_t)tail_bytes;
    const float* const pos_le = g_vita_sa_ring + pos_off;
    const float* const nrm_le = has_nrm ? (g_vita_sa_ring + nrm_off) : nullptr;

    // Pre-scan primitive headers in static DL to batch all strips/tris into ONE GPU draw call
    uint32_t total_verts = 0u, total_idx = 0u;
    int single_vat = -1;
    bool batch_ok = true;
    {
        uint32_t off = 0u;
        while (off + 3u <= dl_size) {
            const uint8_t cmd = dl[off];
            if ((cmd & 0xF8u) == 0u) break;
            const uint8_t prim = cmd & 0xF8u;
            const int vat = (int)(cmd & 7u);
            const uint32_t nv = ((uint32_t)dl[off + 1u] << 8) | (uint32_t)dl[off + 2u];
            off += 3u;
            if (off + nv * in_stride > dl_size) { batch_ok = false; break; }
            if (single_vat < 0) single_vat = vat;
            else if (single_vat != vat) batch_ok = false;
            switch (prim) {
            case PRIM_QUADS: case PRIM_QUADS2: total_idx += (nv / 4u) * 6u; break;
            case PRIM_TRIANGLES:               total_idx += (nv / 3u) * 3u; break;
            case PRIM_TRISTRIP: case PRIM_TRIFAN:
                if (nv >= 3u) total_idx += (nv - 2u) * 3u;
                break;
            default: batch_ok = false; break;
            }
            total_verts += nv;
            off += nv * in_stride;
        }
    }
    if (total_verts == 0u) return;

    const Layout& L = layout_for(single_vat >= 0 ? single_vat : 0);
    load_decode_defaults();
    g_draw_seq++;

    GpuXfRegInfo ri{};
    const bool gpu_ok =
        batch_ok && total_idx > 0u && total_verts <= 65535u &&
        !L.texmtx && !L.pnmtx && !L.nbt &&
        (g_state.xf_regs[0x26] & 3u) == 0u &&
        L.pos_desc == 1u && L.pos_fmt == 4u && L.pos_cnt == 3u &&
        (has_nrm ? (L.nrm_desc == 1u && L.nrm_fmt == 4u) : (L.nrm_desc == 0u)) &&
        L.col_desc[0] <= 3u && L.col_desc[1] == 0u &&
        (L.tex_used & ~3u) == 0u &&
        gpu_xf_regs_compatible(ri);

    if (gpu_ok) {
        auto rd_f32_be = [](const uint8_t* q) -> float {
            uint32_t u;
            memcpy(&u, q, 4);
            u = __builtin_bswap32(u);
            float f;
            memcpy(&f, &u, 4);
            return f;
        };
        Batch& b = batch();
        const uint32_t vfirst = (uint32_t)b.dyn_raw_verts.size();
        if (b.dyn_raw_verts.capacity() < vfirst + total_verts) {
            size_t need = ((size_t)(vfirst + total_verts) + 4095u) & ~size_t(4095u);
            b.dyn_raw_verts.reserve(need);
        }
        b.dyn_raw_verts.resize(vfirst + total_verts);
        RawGpuVertex* const vdst = b.dyn_raw_verts.data() + vfirst;

        const uint32_t ifirst = (uint32_t)b.dyn_raw_indices.size();
        if (b.dyn_raw_indices.capacity() < ifirst + total_idx) {
            size_t need = ((size_t)(ifirst + total_idx) + 8191u) & ~size_t(8191u);
            b.dyn_raw_indices.reserve(need);
        }
        b.dyn_raw_indices.resize(ifirst + total_idx);
        uint16_t* ip = b.dyn_raw_indices.data() + ifirst;

        const uint32_t c0d = L.col_desc[0], c0f = L.col_fmt[0], c0sz = L.col_size[0];
        const uint8_t* const c0_base = L.arr_base[2];
        const uint32_t c0_str = L.arr_stride[2];
        const bool has_t0 = (L.tex_used & 1u) != 0u;
        const bool has_t1 = (L.tex_used & 2u) != 0u;
        const uint32_t t0d = L.tex_desc[0], t0cnt = L.tex_cnt[0], t0sz = L.tex_size[0], t0f = L.tex_fmt[0];
        const float t0sc = L.tex_scale[0];
        const CompReader t0rd = L.tex_rd[0];
        const uint8_t* const t0_base = L.arr_base[4];
        const uint32_t t0_str = L.arr_stride[4];
        const uint32_t t1d = L.tex_desc[1], t1cnt = L.tex_cnt[1], t1sz = L.tex_size[1], t1f = L.tex_fmt[1];
        const float t1sc = L.tex_scale[1];
        const CompReader t1rd = L.tex_rd[1];
        const uint8_t* const t1_base = L.arr_base[5];
        const uint32_t t1_str = L.arr_stride[5];
        const float def_nrm[3] = { g_last_nrm[0], g_last_nrm[1], g_last_nrm[2] };

        const bool super_fast_ocean = (has_nrm && p16 && n16 && c0d == 0u && has_t0 && !has_t1 &&
                                       t0d == 3u && t0f == 4u && t0cnt == 2u);
        uint32_t vbase = 0u;
        uint32_t off = 0u;
        while (off + 3u <= dl_size) {
            const uint8_t cmd = dl[off];
            if ((cmd & 0xF8u) == 0u) break;
            const uint8_t prim = cmd & 0xF8u;
            const uint32_t nv = ((uint32_t)dl[off + 1u] << 8) | (uint32_t)dl[off + 2u];
            off += 3u;
            const uint8_t* sp = dl + off;
            RawGpuVertex* const out_v = vdst + vbase;
            if (super_fast_ocean) {
                for (uint32_t i = 0; i < nv; i++) {
                    const uint32_t pi = ((uint32_t)sp[0] << 8) | sp[1];
                    const uint32_t ni = ((uint32_t)sp[2] << 8) | sp[3];
                    const uint32_t ti = ((uint32_t)sp[4] << 8) | sp[5];
                    sp += 6u;
                    RawGpuVertex& rv = out_v[i];
                    const float* pp = pos_le + pi * 3u;
                    const float* np = nrm_le + ni * 3u;
                    rv.pos[0] = pp[0]; rv.pos[1] = pp[1]; rv.pos[2] = pp[2];
                    rv.nrm[0] = np[0]; rv.nrm[1] = np[1]; rv.nrm[2] = np[2];
                    rv.col0[0] = 255u; rv.col0[1] = 255u; rv.col0[2] = 255u; rv.col0[3] = 255u;
                    rv.col1[0] = 255u; rv.col1[1] = 255u; rv.col1[2] = 255u; rv.col1[3] = 255u;
                    const uint8_t* tp = t0_base + ti * t0_str;
                    rv.uv[0][0] = rd_f32_be(tp + 0);
                    rv.uv[0][1] = rd_f32_be(tp + 4);
                    rv.uv[1][0] = 0.0f; rv.uv[1][1] = 0.0f;
                    rv.uv[2][0] = 0.0f; rv.uv[2][1] = 0.0f;
                    rv.uv[3][0] = 0.0f; rv.uv[3][1] = 0.0f;
                    rv.mtx_idx = 0.0f;
                }
            } else {
                for (uint32_t i = 0; i < nv; i++) {
                    const uint32_t pi = p16 ? (((uint32_t)sp[0] << 8) | sp[1]) : (uint32_t)sp[0];
                    sp += p16 ? 2u : 1u;
                    RawGpuVertex& rv = out_v[i];
                    const float* pp = pos_le + pi * 3u;
                    rv.pos[0] = pp[0]; rv.pos[1] = pp[1]; rv.pos[2] = pp[2];
                    if (has_nrm) {
                        const uint32_t ni = n16 ? (((uint32_t)sp[0] << 8) | sp[1]) : (uint32_t)sp[0];
                        sp += n16 ? 2u : 1u;
                        const float* np = nrm_le + ni * 3u;
                        rv.nrm[0] = np[0]; rv.nrm[1] = np[1]; rv.nrm[2] = np[2];
                    } else {
                        rv.nrm[0] = def_nrm[0]; rv.nrm[1] = def_nrm[1]; rv.nrm[2] = def_nrm[2];
                    }
                    if (c0d != 0u) {
                        const uint8_t* cp = sp;
                        if (c0d == 1u) { sp += c0sz; }
                        else if (c0d == 2u) { cp = c0_base + (*sp++) * c0_str; }
                        else { uint32_t idx = ((uint32_t)sp[0] << 8) | sp[1]; sp += 2u; cp = c0_base + idx * c0_str; }
                        if (c0f == 5u) {
                            rv.col0[0] = cp[0]; rv.col0[1] = cp[1]; rv.col0[2] = cp[2]; rv.col0[3] = cp[3];
                        } else if (c0f == 1u) {
                            rv.col0[0] = cp[0]; rv.col0[1] = cp[1]; rv.col0[2] = cp[2]; rv.col0[3] = 255u;
                        } else {
                            uint32_t rgba = read_color(cp, c0f);
                            rv.col0[0] = (uint8_t)(rgba >> 24); rv.col0[1] = (uint8_t)(rgba >> 16);
                            rv.col0[2] = (uint8_t)(rgba >> 8);  rv.col0[3] = (uint8_t)(rgba);
                        }
                    } else {
                        rv.col0[0] = 255u; rv.col0[1] = 255u; rv.col0[2] = 255u; rv.col0[3] = 255u;
                    }
                    rv.col1[0] = 255u; rv.col1[1] = 255u; rv.col1[2] = 255u; rv.col1[3] = 255u;
                    if (has_t0) {
                        const uint8_t* tp = sp;
                        if (t0d == 1u) { sp += t0sz * t0cnt; }
                        else if (t0d == 2u) { tp = t0_base + (*sp++) * t0_str; }
                        else { uint32_t idx = ((uint32_t)sp[0] << 8) | sp[1]; sp += 2u; tp = t0_base + idx * t0_str; }
                        if (t0f == 4u && t0cnt == 2u) {
                            rv.uv[0][0] = rd_f32_be(tp + 0); rv.uv[0][1] = rd_f32_be(tp + 4);
                        } else {
                            rv.uv[0][1] = 0.0f; t0rd(tp, rv.uv[0], t0sc);
                        }
                    } else {
                        rv.uv[0][0] = 0.0f; rv.uv[0][1] = 0.0f;
                    }
                    if (has_t1) {
                        const uint8_t* tp = sp;
                        if (t1d == 1u) { sp += t1sz * t1cnt; }
                        else if (t1d == 2u) { tp = t1_base + (*sp++) * t1_str; }
                        else { uint32_t idx = ((uint32_t)sp[0] << 8) | sp[1]; sp += 2u; tp = t1_base + idx * t1_str; }
                        if (t1f == 4u && t1cnt == 2u) {
                            rv.uv[1][0] = rd_f32_be(tp + 0); rv.uv[1][1] = rd_f32_be(tp + 4);
                        } else {
                            rv.uv[1][1] = 0.0f; t1rd(tp, rv.uv[1], t1sc);
                        }
                    } else {
                        rv.uv[1][0] = 0.0f; rv.uv[1][1] = 0.0f;
                    }
                    rv.uv[2][0] = 0.0f; rv.uv[2][1] = 0.0f;
                    rv.uv[3][0] = 0.0f; rv.uv[3][1] = 0.0f;
                    rv.mtx_idx = 0.0f;
                }
            }
            switch (prim) {
            case PRIM_QUADS: case PRIM_QUADS2:
                for (uint32_t i = 0; i + 3u < nv; i += 4u) {
                    *ip++ = (uint16_t)(vbase + i);     *ip++ = (uint16_t)(vbase + i + 1u); *ip++ = (uint16_t)(vbase + i + 2u);
                    *ip++ = (uint16_t)(vbase + i);     *ip++ = (uint16_t)(vbase + i + 2u); *ip++ = (uint16_t)(vbase + i + 3u);
                }
                break;
            case PRIM_TRIANGLES:
                for (uint32_t i = 0; i + 2u < nv; i += 3u) {
                    *ip++ = (uint16_t)(vbase + i); *ip++ = (uint16_t)(vbase + i + 1u); *ip++ = (uint16_t)(vbase + i + 2u);
                }
                break;
            case PRIM_TRISTRIP:
                for (uint32_t i = 0; i + 2u < nv; i++) {
                    if (i & 1u) { *ip++ = (uint16_t)(vbase + i + 1u); *ip++ = (uint16_t)(vbase + i);      *ip++ = (uint16_t)(vbase + i + 2u); }
                    else        { *ip++ = (uint16_t)(vbase + i);      *ip++ = (uint16_t)(vbase + i + 1u); *ip++ = (uint16_t)(vbase + i + 2u); }
                }
                break;
            case PRIM_TRIFAN:
                for (uint32_t i = 1u; i + 1u < nv; i++) {
                    *ip++ = (uint16_t)(vbase); *ip++ = (uint16_t)(vbase + i); *ip++ = (uint16_t)(vbase + i + 1u);
                }
                break;
            }
            vbase += nv;
            off += nv * in_stride;
        }
        if (has_nrm) memcpy(g_last_nrm, vdst[vbase - 1u].nrm, sizeof(g_last_nrm));
        const uint32_t actual_idx = (uint32_t)(ip - (b.dyn_raw_indices.data() + ifirst));
        b.dyn_raw_indices.resize(ifirst + actual_idx);

        uint8_t mtx_slots[10] = {};
        const uint32_t xf_idx = emit_gpu_xf_state(b, ri, 0u, mtx_slots, has_nrm);
        const uint32_t st_idx = snapshot_state(false);
        Cmd c{};
        c.type = CmdType::Draw;
        c.prim = 0;
        c.state = st_idx;
        c.first = ifirst;
        c.count = actual_idx;
        c.vfirst = vfirst;
        c.vcount = vbase;
        c.static_mesh_id = Cmd::kDynRawMeshId;
        c.xf_state = xf_idx;
        b.cmds.push_back(c);
        g_p1_dl_verts += vbase;
        return;
    }

    // Fallback (rare ortho/2D or CPU-XF shape-anim): reconstruct BE GX_DIRECT buffer and call renderer_draw
    static std::vector<uint8_t> s_fb;
    const uint32_t out_vsz = 12u + (has_nrm ? 12u : 0u) + (uint32_t)tail_bytes;
    uint32_t off = 0u;
    while (off + 3u <= dl_size) {
        const uint8_t cmd = dl[off];
        if ((cmd & 0xF8u) == 0u) break;
        const uint32_t nv = ((uint32_t)dl[off + 1u] << 8) | (uint32_t)dl[off + 2u];
        off += 3u;
        if (off + nv * in_stride > dl_size) break;
        s_fb.resize(nv * out_vsz);
        const uint8_t* sp = dl + off;
        uint8_t* dst = s_fb.data();
        for (uint32_t i = 0; i < nv; i++) {
            const uint32_t pi = p16 ? (((uint32_t)sp[0] << 8) | sp[1]) : (uint32_t)sp[0];
            sp += p16 ? 2u : 1u;
            const uint32_t* pp = reinterpret_cast<const uint32_t*>(pos_le + pi * 3u);
            uint32_t w0 = __builtin_bswap32(pp[0]), w1 = __builtin_bswap32(pp[1]), w2 = __builtin_bswap32(pp[2]);
            memcpy(dst + 0, &w0, 4); memcpy(dst + 4, &w1, 4); memcpy(dst + 8, &w2, 4);
            dst += 12u;
            if (has_nrm) {
                const uint32_t ni = n16 ? (((uint32_t)sp[0] << 8) | sp[1]) : (uint32_t)sp[0];
                sp += n16 ? 2u : 1u;
                const uint32_t* np = reinterpret_cast<const uint32_t*>(nrm_le + ni * 3u);
                w0 = __builtin_bswap32(np[0]); w1 = __builtin_bswap32(np[1]); w2 = __builtin_bswap32(np[2]);
                memcpy(dst + 0, &w0, 4); memcpy(dst + 4, &w1, 4); memcpy(dst + 8, &w2, 4);
                dst += 12u;
            }
            if (tail_bytes > 0u) { memcpy(dst, sp, tail_bytes); dst += tail_bytes; sp += tail_bytes; }
        }
        DrawCall dc{(uint8_t)(cmd & 0xF8u), (uint8_t)(cmd & 7u), (uint16_t)nv, s_fb.data(), out_vsz};
        renderer_draw(dc);
        off += nv * in_stride;
    }
}
#endif

// ---------------------------------------------------------------------------
// Draw
// ---------------------------------------------------------------------------

static void draw_impl(const DrawCall& dc);

void renderer_draw(const DrawCall& dc) {
    if (!frametime_on()) { draw_impl(dc); return; }
    const auto t0 = std::chrono::steady_clock::now();
    draw_impl(dc);
    g_fe_ms += ms_since(t0);
    g_fe_draws++;
}

static void draw_impl(const DrawCall& dc) {
    if (dc.count == 0) return;
    const Layout& L = layout_for(dc.vat);
    load_decode_defaults();
    const uint8_t* p = dc.data;
    g_draw_seq++;
#ifdef __vita__
    if (try_draw_dynamic_gpu_xf(dc, L)) return;
#endif
    Pending& pd = pending();
#ifdef __vita__
    g_p1_cpu_verts += dc.count;
#endif
    const uint32_t first_in = (uint32_t)pd.in.size();
#ifdef __vita__
    if (pd.in.capacity() < first_in + dc.count) {
        size_t need = ((size_t)(first_in + dc.count) + 8191u) & ~size_t(8191u);
        pd.in.reserve(need);
    }
#endif
    pd.in.resize(first_in + dc.count);
    InVertex* const g_in = pd.in.data() + first_in;
    for (uint32_t i = 0; i < dc.count; i++) decode_vertex(L, p, g_in[i]);
    if (L.nrm_desc) {
        const InVertex& last = g_in[dc.count - 1];
        memcpy(g_last_nrm, last.nrm, sizeof(g_last_nrm));
#ifndef __vita__
        if (L.nbt) { memcpy(g_last_bin, last.bin, sizeof(g_last_bin)); memcpy(g_last_tan, last.tan, sizeof(g_last_tan)); }
#endif
    }
#ifndef __vita__
    // GCN_VTXLOG=<frame> prints each draw of that frame as the front end sees it: the
    // primitive, vertex layout, the first vertices' raw indices and positions, and the
    // position matrix each of them selects -- what the renderer's draw log cannot show,
    // since it only sees the transformed result.
    static const uint32_t vtxlog = getenv("GCN_VTXLOG") ? (uint32_t)atoi(getenv("GCN_VTXLOG")) : 0;
    if (vtxlog && g_frame_counter == vtxlog) {
        static uint32_t n;
        fprintf(stderr, "[vtx] %u prim=%02X vat=%u count=%u pnmtx=%u pos(desc=%u fmt=%u cnt=%u scale=%g) nrm(desc=%u) tex0(desc=%u) base0=%08X stride0=%u tex0addr=%08X\n",
                n++, dc.prim, dc.vat, dc.count, L.pnmtx, L.pos_desc, L.pos_fmt, L.pos_cnt, L.pos_scale, L.nrm_desc,
                L.tex_desc[0], g_state.cp[0xA0], g_state.cp[0xB0], (g_state.bp[0x94] & 0x1FFFFF) << 5);
        {
            // The first bytes of the position array, so a vertex buffer full of nonsense
            // can be told from an index pointing at the wrong one.
            const uint8_t* q = phys_ptr(g_state.cp[0xA0]);
            fprintf(stderr, "      posarray:");
            for (int i = 0; i < 32; i++) fprintf(stderr, "%s%02X", (i % 4) ? "" : " ", q[i]);
            fprintf(stderr, "\n");
        }
        // Near-duplicate positions within the draw: two vertices closer than 0.05 units
        // but not identical. Printed with their raw bytes, so a pair the model really
        // holds can be told from one the decode produced.
        for (uint32_t i = 0; i < dc.count; i++)
            for (uint32_t j = i + 1; j < dc.count; j++) {
                const float dx = g_in[i].pos[0] - g_in[j].pos[0], dy = g_in[i].pos[1] - g_in[j].pos[1], dz = g_in[i].pos[2] - g_in[j].pos[2];
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 0.0f && d2 < 0.05f * 0.05f && L.pos_desc >= 2 && g_in[i].pos_idx != g_in[j].pos_idx) {
                    const uint8_t* a = phys_ptr(g_state.cp[0xA0] + g_in[i].pos_idx * g_state.cp[0xB0]);
                    const uint8_t* bq = phys_ptr(g_state.cp[0xA0] + g_in[j].pos_idx * g_state.cp[0xB0]);
                    fprintf(stderr, "      neardup v%u(idx %u) v%u(idx %u) d=%.4f raw %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X | %02X%02X%02X%02X %02X%02X%02X%02X %02X%02X%02X%02X\n",
                            i, g_in[i].pos_idx, j, g_in[j].pos_idx, sqrtf(d2),
                            a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11],
                            bq[0], bq[1], bq[2], bq[3], bq[4], bq[5], bq[6], bq[7], bq[8], bq[9], bq[10], bq[11]);
                }
            }
        uint32_t seen = 0xFFFFFFFF;
        for (uint32_t i = 0; i < dc.count && i < 12; i++) {
            const InVertex& v = g_in[i];
            fprintf(stderr, "      v%u pnmtx=%u idx=%u pos=%.2f,%.2f,%.2f\n", i, v.pnmtx, v.pos_idx, v.pos[0], v.pos[1], v.pos[2]);
            if (v.pnmtx != seen) {
                seen = v.pnmtx;
                const uint32_t m = (v.pnmtx & 63) * 4;
                fprintf(stderr, "      mtx%u | %.3f %.3f %.3f %.2f | %.3f %.3f %.3f %.2f | %.3f %.3f %.3f %.2f\n", v.pnmtx,
                        xf_f(m), xf_f(m + 1), xf_f(m + 2), xf_f(m + 3), xf_f(m + 4), xf_f(m + 5), xf_f(m + 6), xf_f(m + 7),
                        xf_f(m + 8), xf_f(m + 9), xf_f(m + 10), xf_f(m + 11));
            }
        }
    }
#endif
    // Transformed straight into the batch, each vertex once; the primitive's shape is
    // expressed by the indices below.
    Batch& b = batch();
    const uint32_t base = (uint32_t)b.verts.size();
#ifdef __vita__
    if (b.verts.capacity() < base + dc.count) {
        size_t need = ((size_t)(base + dc.count) + 8191u) & ~size_t(8191u);
        b.verts.reserve(need);
    }
#endif
    b.verts.resize(base + dc.count);
    XfDraw d;
    d.first_in = first_in;
    d.first_out = base;
    d.count = dc.count;
    d.seq = g_draw_seq;
    d.has_nrm = L.nrm_desc != 0;
    for (int c = 0; c < 2; c++) { d.col_desc[c] = (uint8_t)L.col_desc[c]; d.col_fmt[c] = (uint8_t)L.col_fmt[c]; }
    d.cmd = ~0u;
    for (int r = 0; r < XF_REGIONS; r++) {
        if (pd.snap_gen[r] != g_state.xf_gen[r]) {
            const uint32_t* src = (r == XF_REGS ? g_state.xf_regs : g_state.xf_mem) + kXfBase[r];
            const uint32_t* gens = g_state.xf_block_gen + (r == XF_REGS ? kXfRegBlocks : 0) + kXfBase[r] / 16;
            const uint32_t nb = kXfLen[r] / 16;
            for (uint32_t k = 0; k < nb; k++) {
                if (pd.blk_gen[r][k] == gens[k]) continue;
                pd.blk_off[r][k] = (uint32_t)pd.snap.size();
                pd.snap.insert(pd.snap.end(), src + 16 * k, src + 16 * k + 16);
                pd.blk_gen[r][k] = gens[k];
            }
            pd.snap_off[r] = (uint32_t)pd.snap.size();
            pd.snap.insert(pd.snap.end(), pd.blk_off[r], pd.blk_off[r] + nb);
            pd.snap_gen[r] = g_state.xf_gen[r];
        }
        d.snap[r] = pd.snap_off[r];
    }
    pd.draws.push_back(d);
    if (xf_sync()) {
#ifdef __vita__
        g_vita_ctx[0].plan_valid = false;
        transform_draw(g_vita_ctx[0], pd, d, b);
#else
        t_xf_ctx.plan_valid = false;
        transform_draw(t_xf_ctx, pd, d, b);
#endif
    }
    GpuVertex* out = b.verts.data() + base;

    // GCN_MTXLOG=<n> prints the position matrix and projection of every draw in the nth
    // presented frame. The timebase is wall-clock driven, so frame N is a slightly
    // different moment in every run; pick a frame well inside a steady scene.
    // Whether the draw's position matrix places it in view space, and which entry of the
    // batch's matrix list it is: both functions of the matrix alone, so they are kept while
    // neither the matrix index nor XF's matrix memory has changed -- the common case, since
    // a model's draws follow one another under one matrix.
#ifdef __vita__
    uint32_t state = snapshot_state(false);
    uint32_t mtx = 0;
#else
    static uint32_t c_gen = 0, c_pnmtx = ~0u, c_mtx = 0;
    static size_t c_mtxs_size = ~(size_t)0;
    static bool c_view_space = false;
    const uint32_t pnmtx0 = g_in[0].pnmtx;
    const bool mtx_cached = c_gen == g_state.xf_gen[XF_MTX] && c_pnmtx == pnmtx0 && c_mtxs_size == b.mtxs.size();
    if (!mtx_cached) c_view_space = pos_matrix_is_view_space(pnmtx0);
    uint32_t state = snapshot_state(c_view_space);
    if (g_mtxlog) {
        // GCN_WATCH=a,b,c prints those guest addresses every frame. Sparse snapshots cannot
        // tell a steady flag from one that blinks, so this samples every frame.
        static const char* watch = getenv("GCN_WATCH");
        static uint32_t watch_last_frame = ~0u;
        if (watch && g_frame_counter != watch_last_frame) {
            watch_last_frame = g_frame_counter;
            fprintf(stderr, "[watch] f%u", g_frame_counter);
            for (const char* s = watch; s && *s;) {
                const uint32_t a = (uint32_t)strtoul(s, nullptr, 0);
                fprintf(stderr, " %#x=%08x", a, mem_r32(a));
                const char* c = strchr(s, ',');
                s = c ? c + 1 : nullptr;
            }
            fprintf(stderr, "\n");
        }
        if (g_frame_counter == g_mtxlog) g_mtx_draw = 0;
    }
    if (mtxlog_frame()) {
        const uint32_t m = (g_in[0].pnmtx & 63) * 4;
        const PixelState& ps = b.states[state];
        fprintf(stderr, "[mtx] %3u n=%4u pnmtx=%2u st=%u | %8.3f %8.3f %8.3f %10.2f | %8.3f %8.3f %8.3f %10.2f"
                " | %8.3f %8.3f %8.3f %10.2f | out0=%.1f,%.1f,%.1f |",
                g_mtx_draw, dc.count, g_in[0].pnmtx & 63, state,
                xf_f(m + 0), xf_f(m + 1), xf_f(m + 2), xf_f(m + 3),
                xf_f(m + 4), xf_f(m + 5), xf_f(m + 6), xf_f(m + 7),
                xf_f(m + 8), xf_f(m + 9), xf_f(m + 10), xf_f(m + 11),
                out[0].pos[0], out[0].pos[1], out[0].pos[2]);
        // The textures too: a model is recognised by what it is textured with, so this
        // is what ties a draw in one pass to the same model drawn in another.
        for (int i = 0; i < 8; i++)
            if (ps.tex_id[i]) fprintf(stderr, " t%d=%u%s", i, ps.tex_id[i], ps.tex_is_efb[i] ? "*" : "");
        fprintf(stderr, "\n");
        fprintf(stderr, "[prj] %3u type=%d %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f\n", g_mtx_draw,
                (int)g_state.xf_regs[0x26], xfr_f(0x20), xfr_f(0x21), xfr_f(0x22),
                xfr_f(0x23), xfr_f(0x24), xfr_f(0x25));
        g_mtx_draw++;
    }

    // GCN_PNMLOG=a-b lists the position matrices a frame actually uses, one line each time
    // the matrix changes, over a window of frames. What it is for: an object the game
    // places in front of the camera is told apart from world geometry by its rotation
    // being identity, so anything camera-attached that *animates* is misread as world
    // geometry for as long as it moves. This is how to see that happen.
    static int pnm_lo = -1, pnm_hi = -1;
    static bool pnm_parsed = false;
    if (!pnm_parsed) {
        pnm_parsed = true;
        if (const char* r = getenv("GCN_PNMLOG")) {
            pnm_lo = atoi(r);
            const char* dash = strchr(r, '-');
            pnm_hi = dash ? atoi(dash + 1) : pnm_lo;
        }
    }
    if (pnm_lo >= 0 && (int)g_frame_counter >= pnm_lo && (int)g_frame_counter <= pnm_hi &&
        dc.count) {
        const uint32_t m = (g_in[0].pnmtx & 63) * 4;
        static float last[12];
        static uint32_t last_frame = ~0u;
        float cur[12];
        for (int i = 0; i < 12; i++) cur[i] = xf_f(m + i);
        if (g_frame_counter != last_frame || memcmp(cur, last, sizeof(cur)) != 0) {
            memcpy(last, cur, sizeof(cur));
            last_frame = g_frame_counter;
            fprintf(stderr, "[pnm] f%u n=%4u id=%2u ident=%d | %7.3f %7.3f %7.3f %9.2f |"
                            " %7.3f %7.3f %7.3f %9.2f | %7.3f %7.3f %7.3f %9.2f\n",
                    g_frame_counter, dc.count, g_in[0].pnmtx & 63,
                    (int)pos_matrix_is_view_space(g_in[0].pnmtx), cur[0], cur[1], cur[2], cur[3],
                    cur[4], cur[5], cur[6], cur[7], cur[8], cur[9], cur[10], cur[11]);
        }
    }
    // The draw's position matrix, from its first vertex -- see pos_matrix_is_view_space
    // for why that one stands for the draw. Appended only when it differs from the last
    // one appended, so the draws of one rigid object share an index.
    uint32_t mtx;
    if (mtx_cached) {
        mtx = c_mtx;
    } else {
        mtx = (uint32_t)b.mtxs.size() / 12;
        const uint32_t m = (g_in[0].pnmtx & 63) * 4;
        float cur[12];
        for (int i = 0; i < 12; i++) cur[i] = xf_f(m + i);
        if (mtx > 0 && memcmp(cur, &b.mtxs[(mtx - 1) * 12], sizeof(cur)) == 0) {
            mtx--;
        } else {
            b.mtxs.insert(b.mtxs.end(), cur, cur + 12);
        }
        c_gen = g_state.xf_gen[XF_MTX];
        c_pnmtx = pnmtx0;
        c_mtx = mtx;
        c_mtxs_size = b.mtxs.size();
    }
#endif
    uint32_t first = (uint32_t)b.indices.size();
    uint8_t prim = 0;
    // Sized once and written through a pointer: a push_back per index, with its capacity
    // check, was a measurable part of a frame of twenty thousand small draws.
    uint32_t nidx = 0;
    switch (dc.prim) {
    case PRIM_QUADS: case PRIM_QUADS2: nidx = dc.count / 4 * 6; break;
    case PRIM_TRIANGLES: nidx = dc.count / 3 * 3; break;
    case PRIM_TRISTRIP: case PRIM_TRIFAN: nidx = dc.count >= 3 ? (dc.count - 2) * 3 : 0; break;
    case PRIM_LINES: nidx = dc.count / 2 * 2; break;
    case PRIM_LINESTRIP: nidx = dc.count >= 2 ? (dc.count - 1) * 2 : 0; break;
    case PRIM_POINTS: nidx = dc.count; break;
    }
#ifdef __vita__
    if (b.indices.capacity() < first + nidx) {
        size_t need = ((size_t)(first + nidx) + 16383u) & ~size_t(16383u);
        b.indices.reserve(need);
    }
#endif
    b.indices.resize(first + nidx);
    uint32_t* ip = b.indices.data() + first;
    auto push = [&](uint32_t i) { *ip++ = base + i; };
    switch (dc.prim) {
    case PRIM_QUADS: case PRIM_QUADS2:
        for (uint32_t i = 0; i + 3 < dc.count; i += 4) { push(i); push(i + 1); push(i + 2); push(i); push(i + 2); push(i + 3); }
        break;
    case PRIM_TRIANGLES:
        for (uint32_t i = 0; i + 2 < dc.count; i += 3) { push(i); push(i + 1); push(i + 2); }
        break;
    case PRIM_TRISTRIP:
        for (uint32_t i = 0; i + 2 < dc.count; i++) {
            if (i & 1) { push(i + 1); push(i); push(i + 2); }
            else { push(i); push(i + 1); push(i + 2); }
        }
        break;
    case PRIM_TRIFAN:
        for (uint32_t i = 1; i + 1 < dc.count; i++) { push(0); push(i); push(i + 1); }
        break;
    case PRIM_LINES:
        prim = 1;
        for (uint32_t i = 0; i + 1 < dc.count; i += 2) { push(i); push(i + 1); }
        break;
    case PRIM_LINESTRIP:
        prim = 1;
        for (uint32_t i = 0; i + 1 < dc.count; i++) { push(i); push(i + 1); }
        break;
    case PRIM_POINTS:
        prim = 2;
        for (uint32_t i = 0; i < dc.count; i++) push(i);
        break;
    }
    uint32_t count = (uint32_t)(ip - (b.indices.data() + first));
    b.indices.resize(first + count);
    if (!count) return;
    // Merge with the previous draw when state and primitive type match.
    if (!b.cmds.empty()) {
        Cmd& last = b.cmds.back();
        if (last.type == CmdType::Draw &&
#ifdef __vita__
            last.static_mesh_id == 0 &&
#endif
            last.state == state && last.prim == prim &&
            last.mtx == mtx && last.first + last.count == first && last.vfirst + last.vcount == base) {
            last.count += count;
            last.vcount += dc.count;
            pd.draws.back().cmd = (uint32_t)b.cmds.size() - 1;
            return;
        }
    }
    Cmd c{};
    c.type = CmdType::Draw;
    c.prim = prim;
    c.state = state;
    c.first = first;
    c.count = count;
    c.mtx = mtx;
    c.vfirst = base;
    c.vcount = dc.count;
    pd.draws.back().cmd = (uint32_t)b.cmds.size();
    b.cmds.push_back(c);
}

// ---------------------------------------------------------------------------
// BP side effects
// ---------------------------------------------------------------------------
void renderer_bp_write(uint32_t reg, uint32_t v) {
    if (reg >= 0xE0 && reg <= 0xE7) {
        uint32_t r = (reg - 0xE0) / 2, half = (reg - 0xE0) & 1;
#ifdef __vita__
        uint32_t& dst = ((v >> 23) & 1) ? g_tev_konst[r][half] : g_tev_reg[r][half];
        if (dst != v) {
            dst = v;
            g_state.pixel_dirty = true;
        }
#else
        if ((v >> 23) & 1) g_tev_konst[r][half] = v;
        else g_tev_reg[r][half] = v;
#endif
        return;
    }
    if (reg == 0x65) {  // load TLUT
        uint32_t src = (g_state.bp[0x64] & 0x1FFFFF) << 5;
        uint32_t tmem = (v & 0x3FF) << 9;
        uint32_t count = ((v >> 10) & 0x7FF) * 16 * 2;
        tlut_load(src, tmem, count);
        return;
    }
    if (reg == 0x66) {  // GXInvalidateTexAll
        texture_invalidate_fast();
        return;
    }
}

#ifdef __vita__
extern "C" __attribute__((weak)) int vita_p1_dev_log_enabled() { return 0; }
__attribute__((noinline))
static void vita_p1_frame_log(const Batch& p1b) {
    uint32_t tc = 0, tfs = 0, tfb = 0, tfsm = 0, tlc = 0, tlch = 0;
    vita_tex_stats_take(tc, tfs, tfb, tfsm, tlc, tlch);
    if (!vita_p1_dev_log_enabled()) return;
    if (g_frame_counter % 60 == 0 || (g_frame_counter >= 750 && g_frame_counter % 30 == 0)) {
        fprintf(stderr, "  [p1-cache] f%u dl_hit=%u dl_miss=%u dl_fb=%u(sz:%u,dpn:%u,nt:%u,tg:%u,nl:%u,pr:%u,pn:%u,tm:%u) dl_v=%u cpu_v=%u dyn_rv=%u new_tex=%u\n",
                g_frame_counter, g_p1_dl_hit, g_p1_dl_miss, g_p1_dl_fallback,
                g_p1_fb_r[0], g_p1_fb_r[1], g_p1_fb_r[2], g_p1_fb_r[3],
                g_p1_fb_r[4], g_p1_fb_r[5], g_p1_fb_r[6], g_p1_fb_r[7],
                g_p1_dl_verts, g_p1_cpu_verts, (unsigned)p1b.dyn_raw_verts.size(), (unsigned)p1b.new_textures.size());
        if (g_frame_counter % 60 == 0) {
            fprintf(stderr, "  [c1-stat] f%u tex=%u(same:%u,big:%u,sm:%u) tlut=%u(chg:%u) lc=%u/%u(ls:%u) tg=%u/%u st=%u/%u/%u tg_fb=%08X\n",
                    g_frame_counter, tc, tfs, tfb, tfsm, tlc, tlch,
                    g_p1_lc_hit, g_p1_lc_miss, (unsigned)p1b.light_sets.size(),
                    g_p1_tg_hit, g_p1_tg_miss,
                    g_p1_st_emit, g_p1_st_dedup, g_p1_st_skip, g_p1_fb_tg_sample);
        }
    }
}
#endif

// Whether a display copy finishes a frame, which is where a batch ends. A game whose EFB
// cannot hold a whole frame renders it in parts and copies each to its place in the XFB
// (render_gl.cpp assembles them, see Xfb there); ending a batch at every part handed a
// frontend several batches per game frame, and one that takes a batch per display frame
// ran the game at a fraction of its speed, while an eye drew each part as a frame of its
// own. So the rows each XFB has had written are tracked here as the renderer tracks them,
// and only the copy that completes one, or a copy of the whole frame, ends the batch.
// Copies to an address that never fills up (strips to a scratch buffer) then simply ride
// along in the next batch.
namespace {
struct XfbRows {
    uint32_t base, stride, h, n;
    std::vector<uint8_t> written;
};
std::vector<XfbRows> g_xfb_rows;
}  // namespace

static bool display_copy_ends_frame(const EfbCopyCmd& cc) {
    const uint32_t h = vi_display_height();
    if (!h || cc.dst_h >= h) return true;
    const uint32_t stride = cc.dst_w * 2;
    XfbRows* x = nullptr;
    for (auto& r : g_xfb_rows)
        if (r.stride == stride && r.h == h && cc.dest >= r.base && cc.dest < r.base + stride * h) x = &r;
    if (!x) {
        g_xfb_rows.push_back({cc.dest, stride, h, 0, std::vector<uint8_t>(h, 0)});
        if (g_xfb_rows.size() > 8) g_xfb_rows.erase(g_xfb_rows.begin());
        x = &g_xfb_rows.back();
    }
    const uint32_t row0 = (cc.dest - x->base) / stride;
    const uint32_t rows = std::min(cc.dst_h, h - row0);
    for (uint32_t r = row0; r < row0 + rows; r++)
        if (!x->written[r]) { x->written[r] = 1; x->n++; }
    if (x->n < h) return false;
    std::fill(x->written.begin(), x->written.end(), 0);
    x->n = 0;
    return true;
}

// Copies a game's CPU reads (set_copy_writeback in gx.h). The front end lists each as it
// meets it, with the display copies made before it; the renderer hands over its bytes as it
// makes it (copy_writeback_done); and the guest thread lands them in RAM at the display
// copy kWritebackLag after the copy's own frame's (copy_writebacks_land).
//
// It used to be done at once: the front end sent the batch so far to the renderer and waited
// for the bytes, so that the guest's next draw-done found them. But a frontend draws a batch
// as a frame, so each such copy cut the frame in two, and every piece became a frame of its
// own: a headset showed the frame before the copy, then the frame after it, each in a display
// frame of its own, and a game copying three buffers a frame flickered through four pieces at
// a quarter of its speed, the eyes never seeing the frame whole. Landing them later keeps the
// frame whole and never waits in practice: two display copies on, the renderer has had a
// frame's time to make them. The guest thread lands them at the same guest instruction in
// a replay, so replays stay exact.
struct Writeback {
    uint32_t ticket, frame, dest, w, h, format;
    bool ready = false;
    std::vector<uint8_t> bytes;
};
static std::mutex g_wb_mutex;
static std::condition_variable g_wb_cv;
static std::deque<Writeback> g_wb;
static uint32_t g_wb_ticket;
static constexpr uint32_t kWritebackLag = 2;

std::atomic<bool> g_renderer_writes_back{false};
static CopyWritebackFilter g_copy_writeback;
void set_copy_writeback(CopyWritebackFilter filter) { g_copy_writeback = filter; }

void copy_writeback_done(uint32_t ticket, std::vector<uint8_t>&& bytes) {
    std::lock_guard<std::mutex> lk(g_wb_mutex);
    for (auto& w : g_wb)
        if (w.ticket == ticket) {
            w.bytes = std::move(bytes);
            w.ready = true;
            break;
        }
    g_wb_cv.notify_all();
}

// On the guest thread, at the display copy that makes `frames` of them. A copy made after
// the display copy numbered f (its Writeback::frame) belongs to frame f + 1, and lands now
// if f + 1 + kWritebackLag <= frames. The filter is asked again first: in the frames since,
// the game may have let the memory go -- left the room whose buffers they were, say -- and
// the bytes are then dropped rather than written over whatever has it now.
void copy_writebacks_land(uint32_t frames) {
    std::unique_lock<std::mutex> lk(g_wb_mutex);
    while (!g_wb.empty() && g_wb.front().frame + 1 + kWritebackLag <= frames) {
        Writeback& w = g_wb.front();
        if (!w.ready) {
            StallTimer stall(Stall::Finish);
            if (!g_wb_cv.wait_for(lk, std::chrono::seconds(2), [&w] { return w.ready; })) {
                fprintf(stderr, "[copy] write-back of %08X not done after 2 s; going on without it\n", w.dest);
                g_wb.pop_front();
                continue;
            }
        }
        const uint32_t phys = w.dest & 0x01FFFFFF;
        const bool land = !w.bytes.empty() && phys + w.bytes.size() <= RAM_SIZE && g_copy_writeback &&
                          g_copy_writeback(w.dest, w.w, w.h, w.format, false);
        if (land) {
            memcpy(phys_ptr(w.dest), w.bytes.data(), w.bytes.size());
            texture_invalidate_efb_copy(w.dest);
            debug_guard_dma("EFB copy write-back", w.dest, (uint32_t)w.bytes.size());
        }
        // GCN_COPYLOG: each write-back as it lands, or is dropped, with how many of its bytes
        // are not zero (an id buffer with nothing in it is all zero).
        static const bool copylog = getenv("GCN_COPYLOG") != nullptr;
        if (copylog) {
            size_t nz = 0;
            for (uint8_t b : w.bytes) nz += b != 0;
            fprintf(stderr, "[copy] write-back of %08X from frame %u %s at %u: %zu bytes, %zu not zero\n", w.dest,
                    w.frame + 1, land ? "landed" : "dropped", frames, w.bytes.size(), nz);
        }
        g_wb.pop_front();
    }
}

bool copy_writeback_want_sync() {
    if (!g_copy_writeback || !g_renderer_writes_back.load(std::memory_order_relaxed)) return false;
    return g_copy_writeback(0u, 640u, 480u, 4u, true);
}

void copy_writebacks_drain_now() {
    {
        std::lock_guard<std::mutex> lk(g_wb_mutex);
        if (g_wb.empty()) return;
    }
    if (g_batch && !g_batch->cmds.empty()) {
        g_batch->no_present = true;
        flush_batch();
    }
    std::unique_lock<std::mutex> lk(g_wb_mutex);
    while (!g_wb.empty()) {
        Writeback& w = g_wb.front();
        if (!w.ready) {
            StallTimer stall(Stall::Finish);
            if (!g_wb_cv.wait_for(lk, std::chrono::seconds(3), [&w] { return w.ready; })) {
                fprintf(stderr, "[copy] sync write-back of %08X timed out\n", w.dest);
                g_wb.pop_front();
                continue;
            }
        }
        const uint32_t phys = w.dest & 0x01FFFFFFu;
        const bool land = !w.bytes.empty() && phys + w.bytes.size() <= RAM_SIZE && g_copy_writeback &&
                          g_copy_writeback(w.dest, w.w, w.h, w.format, false);
        if (land) {
            memcpy(phys_ptr(w.dest), w.bytes.data(), w.bytes.size());
            texture_invalidate_efb_copy(w.dest);
            debug_guard_dma("EFB copy sync write-back", w.dest, (uint32_t)w.bytes.size());
        }
        g_wb.pop_front();
    }
}

void renderer_efb_copy(uint32_t dest_addr, bool /*unused*/) {
    const uint32_t* bp = g_state.bp;
    uint32_t v = bp[0x52];
    EfbCopyCmd cc{};
    cc.src_x = bp[0x49] & 0x3FF;
    cc.src_y = (bp[0x49] >> 10) & 0x3FF;
    cc.src_w = (bp[0x4A] & 0x3FF) + 1;
    cc.src_h = ((bp[0x4A] >> 10) & 0x3FF) + 1;
    cc.to_xfb = (v >> 14) & 1;
    cc.dest = dest_addr;
    bool half = (v >> 9) & 1;
    cc.dst_w = half ? cc.src_w / 2 : cc.src_w;
    cc.dst_h = half ? cc.src_h / 2 : cc.src_h;
    uint32_t tf = (v >> 3) & 0xF;
    cc.format = tf / 2 + (tf & 1) * 8;
    if ((v >> 15) & 1) cc.format |= 0x10;
    cc.depth = (bp[0x43] & 7) == 3;
    cc.clear = (v >> 11) & 1;
    cc.clear_color = (bp[0x41] >> 3) & 1;
    cc.clear_alpha = (bp[0x41] >> 4) & 1;
    cc.clear_z = (bp[0x40] >> 4) & 1;
    cc.clear_rgba = ((bp[0x4F] & 0xFF) << 24) | ((bp[0x50] >> 8 & 0xFF) << 16) | ((bp[0x50] & 0xFF) << 8) | ((bp[0x4F] >> 8) & 0xFF);
    cc.clear_z_value = bp[0x51] & 0xFFFFFF;
    // Logged after the fields are filled in; it used to print cc.clear before it was
    // assigned, so every copy appeared not to clear.
    static const bool copylog = getenv("GCN_COPYLOG") != nullptr;
    if (copylog) {
        // How many draw commands the batch holds since its last copy: what this copy can show.
        uint32_t draws = 0;
        const Batch& cb = batch();
        for (size_t i = cb.cmds.size(); i-- > 0 && cb.cmds[i].type == CmdType::Draw;) draws++;
        fprintf(stderr, "[copy] f%u xfb=%d dest=%08X dst=%ux%u src=%ux%u@%u,%u fmt=%X clear=%d "
                "half=%d pe=%06X pixfmt=%u depth=%d draws=%u seq=%u\n", g_frame_counter, cc.to_xfb, dest_addr, cc.dst_w, cc.dst_h,
                cc.src_w, cc.src_h, cc.src_x, cc.src_y, cc.format, cc.clear, (int)half, v, bp[0x43] & 7, (int)cc.depth, draws, (uint32_t)g_draw_seq);
    }
    if (!cc.to_xfb) cc.tex_id = texture_register_efb_copy(dest_addr, cc.dst_w, cc.dst_h, cc.format);
    // In the GCN_MTXLOG dump, so the draws it lists can be read against the pass
    // boundaries: which were drawn into an off-screen target and which into the scene.
    if (mtxlog_frame())
        fprintf(stderr, "[cpy] after draw %u: xfb=%d tex=%u dst=%ux%u src=%ux%u@%u,%u clear=%d\n",
                g_mtx_draw, cc.to_xfb, cc.tex_id, cc.dst_w, cc.dst_h, cc.src_w, cc.src_h,
                cc.src_x, cc.src_y, cc.clear);
    // For display copies the presentation must see the EFB before the copy's clear.
    if (cc.to_xfb) {
        Cmd pc{};
        pc.type = CmdType::Present;
        pc.copy = cc;
        batch().cmds.push_back(pc);
    }
    cc.writeback = !cc.to_xfb && g_copy_writeback && g_renderer_writes_back.load() &&
                   g_copy_writeback(dest_addr, cc.dst_w, cc.dst_h, cc.format, cc.clear);
    Cmd c{};
    c.type = CmdType::EfbCopy;
    c.copy = cc;
    if (cc.writeback) {
        std::lock_guard<std::mutex> lk(g_wb_mutex);
        c.copy.writeback_ticket = ++g_wb_ticket;
        Writeback w;
        w.ticket = g_wb_ticket;
        w.frame = g_frame_counter;
        w.dest = dest_addr;
        w.w = cc.dst_w;
        w.h = cc.dst_h;
        w.format = cc.format;
        g_wb.push_back(std::move(w));
    }
    batch().cmds.push_back(c);
    static int trace_frame = getenv("GCN_TRACE_FRAME") ? atoi(getenv("GCN_TRACE_FRAME")) : -1;
    if ((int)g_frame_counter == trace_frame) {
        Batch& bb = batch();
        fprintf(stderr, "[trace] frame %u copy xfb=%d fmt=%X src %ux%u@%u,%u dst %ux%u\n", g_frame_counter, cc.to_xfb, cc.format, cc.src_w, cc.src_h,
                cc.src_x, cc.src_y, cc.dst_w, cc.dst_h);
        for (size_t i = 0; i < bb.cmds.size(); i++) {
            const Cmd& cmd = bb.cmds[i];
            if (cmd.type != CmdType::Draw) { fprintf(stderr, "  [%zu] copy/present\n", i); continue; }
            const PixelState& ps = bb.states[cmd.state];
            uint32_t ns = ((ps.bp[0] >> 10) & 15) + 1;
            fprintf(stderr, "  [%zu] draw n=%u stages=%u tex0=%u%s blend=%06X z=%06X pixfmt=%X order0=%06X c0=%06X a0=%06X c1=%06X a1=%06X kc0=%08X/%08X\n", i, cmd.count, ns,
                    ps.tex_id[0], ps.tex_is_efb[0] ? "(efb)" : "", ps.bp[0x41], ps.bp[0x40], ps.bp[0x43], ps.bp[0x28], ps.bp[0xC0], ps.bp[0xC1], ps.bp[0xC2], ps.bp[0xC3],
                    ps.tev_konst[0][0], ps.tev_konst[0][1]);
            for (uint32_t st = 0; st < ns; st++)
                fprintf(stderr, "      st%u order=%03X cenv=%06X aenv=%06X ksel=%06X\n", st, (ps.bp[0x28 + st / 2] >> ((st & 1) * 12)) & 0xFFF,
                        ps.bp[0xC0 + 2 * st], ps.bp[0xC1 + 2 * st], ps.bp[0xF6 + st / 2]);
            for (int m = 0; m < 8; m++)
                if (ps.tex_id[m]) fprintf(stderr, "      map%d id=%u img0=%06X img3=%06X\n", m, ps.tex_id[m], ps.bp[(m < 4 ? 0x88 + m : 0xA8 + m - 4)], ps.bp[(m < 4 ? 0x94 + m : 0xB4 + m - 4)]);
            for (int m = 0; m < 3; m++) {
                uint32_t a = (ps.bp[0x94 + m] & 0x1FFFFF) << 5;
                const uint8_t* q = phys_ptr(a);
                uint64_t sum = 0; uint32_t mn = 255, mx = 0;
                for (int i = 0; i < 64000; i++) { sum += q[i]; mn = std::min<uint32_t>(mn, q[i]); mx = std::max<uint32_t>(mx, q[i]); }
                fprintf(stderr, "      plane%d @%08X avg=%llu min=%u max=%u\n", m, a, (unsigned long long)(sum / 64000), mn, mx);
            }
            fprintf(stderr, "      num_texgens=%u (bp genmode %u) xf texgen0=%08X texgen1=%08X\n", ps.num_texgens, ps.bp[0] & 15,
                    g_state.xf_regs[0x40], g_state.xf_regs[0x41]);
            for (uint32_t i = cmd.first; i < cmd.first + 2 && i < bb.indices.size(); i++) {
                const uint32_t v = bb.indices[i];
                fprintf(stderr, "      v%u pos=(%g,%g,%g) col0=%02X%02X%02X%02X col1=%02X%02X%02X%02X\n", v,
                        bb.verts[v].pos[0], bb.verts[v].pos[1], bb.verts[v].pos[2],
                        bb.verts[v].col[0][0], bb.verts[v].col[0][1], bb.verts[v].col[0][2], bb.verts[v].col[0][3],
                        bb.verts[v].col[1][0], bb.verts[v].col[1][1], bb.verts[v].col[1][2], bb.verts[v].col[1][3]);
#ifdef __vita__
                for (int tc = 0; tc < 4; tc++)
#else
                for (int tc = 0; tc < 8; tc++)
#endif
                    fprintf(stderr, "        tex%d=(%g,%g,%g)\n", tc, bb.verts[v].tex[tc][0],
                            bb.verts[v].tex[tc][1], bb.verts[v].tex[tc][2]);
            }
            for (int r = 0; r < 4; r++)
                fprintf(stderr, "      reg%d %06X %06X konst%d %06X %06X\n", r, ps.tev_reg[r][0], ps.tev_reg[r][1], r, ps.tev_konst[r][0], ps.tev_konst[r][1]);
        }
    }
    if (cc.to_xfb && getenv("GCN_GXSTATS")) {
        Batch& bb = batch();
        uint32_t draws = 0;
        for (auto& cmd : bb.cmds) draws += cmd.type == CmdType::Draw;
        fprintf(stderr, "[gx] frame %u: %u draws, %zu verts, %zu states, %zu new tex, copy %ux%u@%u,%u\n", g_frame_counter, draws,
                bb.verts.size(), bb.states.size(), bb.new_textures.size(), cc.src_w, cc.src_h, cc.src_x, cc.src_y);
        if (!bb.states.empty()) {
            const PixelState& ps = bb.states.back();
            fprintf(stderr, "     genmode %06X order %06X cenv %06X aenv %06X tex0 id %u img0 %06X img3 %06X mode0 %06X blend %06X z %06X\n",
                    ps.bp[0], ps.bp[0x28], ps.bp[0xC0], ps.bp[0xC1], ps.tex_id[0], ps.bp[0x88], ps.bp[0x94], ps.bp[0x80], ps.bp[0x41], ps.bp[0x40]);
            fprintf(stderr, "     proj %g %g %g %g %g %g type %g  vp %g %g %g %g %g %g\n", ps.proj[0], ps.proj[1], ps.proj[2], ps.proj[3],
                    ps.proj[4], ps.proj[5], ps.proj[6], ps.viewport[0], ps.viewport[1], ps.viewport[2], ps.viewport[3], ps.viewport[4], ps.viewport[5]);
        }
        for (size_t i = 0; i < bb.verts.size() && i < 3; i++) {
            const GpuVertex& gv = bb.verts[i];
            fprintf(stderr, "     v%zu pos %g %g %g col %02X%02X%02X%02X tex0 %g %g %g\n", i, gv.pos[0], gv.pos[1], gv.pos[2], gv.col[0][0], gv.col[0][1],
                    gv.col[0][2], gv.col[0][3], gv.tex[0][0], gv.tex[0][1], gv.tex[0][2]);
        }
    }
    if (cc.to_xfb) {
        if (frametime_on()) {
            const Batch& bb = batch();
            size_t decoded = 0;
            for (auto& t : bb.new_textures)
                for (auto& l : t->levels) decoded += l.size() * 4;
            const auto now = std::chrono::steady_clock::now();
            const double interval = g_last_present.time_since_epoch().count() ? ms_since(g_last_present) : 0.0;
            fprintf(stderr, "[ft] f%u guest %6.2fms  fe %6.2fms (tex %5.2f)  draws %4u/%4zu  verts %6zu  idx %6zu  states %4zu  newtex %3zu (%zuKB)  queue %zu\n",
                    g_frame_counter, interval, g_fe_ms, g_tex_ms, g_fe_draws, bb.cmds.size(), bb.verts.size(), bb.indices.size(),
                    bb.states.size(), bb.new_textures.size(), decoded / 1024, queue_depth());
            g_last_present = now;
            g_fe_ms = g_tex_ms = 0;
            g_fe_draws = 0;
        }
        g_frame_counter++;
#ifdef __vita__
        vita_p1_frame_log(batch());
        g_p1_dl_hit = g_p1_dl_miss = g_p1_dl_fallback = g_p1_dl_verts = g_p1_cpu_verts = 0;
        g_p1_lc_hit = g_p1_lc_miss = g_p1_tg_hit = g_p1_tg_miss = 0;
        g_p1_st_skip = g_p1_st_dedup = g_p1_st_emit = g_p1_fb_tg_sample = 0;
        memset(g_p1_fb_r, 0, sizeof(g_p1_fb_r));
        static_mesh_evict();
#endif
        texture_evict();
        // With the front end on its own thread these are the guest's business, and the
        // skim does them where the guest issued the copy: see SkimSync::Frame in fifo.cpp.
        if (!g_fe_threaded) {
            g_frames_submitted++;
            copy_writebacks_land(g_frames_submitted.load());
            debug_guest_check("frame");
            heap_trace_frame(g_frames_submitted.load());
        }
        if (display_copy_ends_frame(cc)) {
            g_have_last_state = false;
#ifdef __vita__
            g_state.tex_bp_dirty = 0xFFu;
#endif
            flush_batch();
        }
    }
}

}  // namespace gx

uint32_t gx_frames_submitted() { return gx::g_frames_submitted.load(); }
