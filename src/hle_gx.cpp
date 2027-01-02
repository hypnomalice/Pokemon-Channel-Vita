// Native C++ HLE implementations of top Dolphin GX, MTX, stdlib, libm, and HAL sysdolphin (HSD)
// functions for Pokemon Channel (GPAE01) on PS Vita.
// Eliminates tens of thousands of simulated 0xCC008000 write-gather stores and loop overhead
// on Core 0 while preserving 100% bit-exact guest GXData and FIFO state.
#include "runtime.h"
#include "gx/gx.h"
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef __vita__
#include <arm_neon.h>
#include <psp2/kernel/processmgr.h>
#endif

uint32_t gx_frames_submitted();
extern "C" {
extern uint8_t g_gp_buf[64];
extern uint32_t g_gp_len;
void gp_flush_line();
#ifdef __vita__
extern uint32_t g_vita_bp_shadow[256];
extern uint32_t g_vita_bp_valid[8];
extern uint32_t g_vita_xfr_shadow[0x60];
extern uint32_t g_vita_xfr_valid[3];
extern uint32_t g_vita_cp_shadow[256];
extern uint32_t g_vita_cp_valid[8];
extern uint32_t g_vita_cp_gen;
extern uint32_t g_vita_shadow_epoch;
extern uint8_t  g_vita_direct_ok;
extern uint32_t g_vita_dir_dedup;
extern uint8_t* g_vita_dir_ptr;
extern uint8_t* g_vita_dir_end;
extern uint32_t g_vita_vtx_rem;
bool gp_dir_reserve(uint32_t need);
bool gp_try_direct_cp(uint8_t reg, uint32_t val);
bool gp_try_direct_call_dl(uint32_t list_addr, uint32_t nbytes);
void gp_dir_invalidate_all_shadows();
bool gp_dir_record_begin(void* vec_ptr, void* ends_ptr);
uint32_t gp_dir_record_offset();
void gp_dir_record_abort();
bool gp_dir_record_end();
bool gp_dir_replay_bytes(const uint8_t* data, uint32_t len, const uint32_t* ends, uint32_t n_ends);
extern float g_vita_sa_ring[262144];
#endif
void call_indirect(CPU* c, uint32_t target);
void fn_800A7338(CPU* c); // TV object lookup
void orig_fn_800A95CC(CPU* c); // HVQM4 video clock step
void fn_800CBF34(CPU* c); // PSMTXInverse
void hle_PSMTXConcat(CPU* c);
void fn_800E6298(CPU* c); // HSD_DObjSetCurrent
void fn_800E9280(CPU* c); // HSD_TObjTexCoord2Bump
void fn_800EA504(CPU* c);
void fn_800EA520(CPU* c);
void fn_800EA540(CPU* c);
void fn_800EA598(CPU* c); // HSD_StateInvalidate
void fn_800EAF50(CPU* c);
void fn_800EAFA8(CPU* c);
void fn_800EEF6C(CPU* c); // HSD_LObjGetCurrentByType
void fn_800EEFB4(CPU* c); // HSD_LObjGetCurrentByIndex
void fn_800EF2E4(CPU* c); // HSD_LObjGetPosition
void fn_800EF408(CPU* c); // HSD_LObjSetupSpecularInit
void fn_800EF56C(CPU* c); // HSD_LObjSetup
void fn_800F0CC4(CPU* c); // HSD_LObjGetCurrentByType(1)
void fn_800F34BC(CPU* c); // HSD_CObjGetViewingMtxPtr
void fn_800F3BF0(CPU* c); // HSD_CObjGetCurrent
void fn_800F43A4(CPU* c); // HSD_FObjReqAnimAll
void fn_800F4448(CPU* c); // HSD_FObjStopAnimAll
void fn_800F75AC(CPU* c); // HSD_PObjDispShapeAnim
void fn_800F7CE8(CPU* c); // HSD_PObjClearMtxMark
void fn_800FC66C(CPU* c); // HSD_JObjSetCurrent
void fn_800FC804(CPU* c); // resolveIKJoint1
void fn_800FCFF4(CPU* c); // resolveIKJoint2
void fn_800FE2B0(CPU* c); // HSD_JObjMakeVBdMtx
void fn_800FE58C(CPU* c); // HSD_JObjMakeHBdMtx
void fn_800FE8D0(CPU* c); // HSD_JObjMakeBdMtx
void fn_800FEC68(CPU* c); // HSD_JObjMakeRBdMtx
void fn_80105128(CPU* c); // HSD_MtxSRTQuat
void fn_80105398(CPU* c); // HSD_VecAlloc
void fn_801053E4(CPU* c); // HSD_VecFree
void fn_80105418(CPU* c); // HSD_MtxAlloc
void fn_801054F8(CPU* c); // HSD_ColorMul
void fn_80105930(CPU* c); // HSD_ObjAlloc (disp list node)
void fn_80105C44(CPU* c); // HSD_RObjGetByType
void fn_80105CE0(CPU* c); // HSD_RObjAnimAll
void fn_8010695C(CPU* c); // HSD_RObjUpdateAll
void fn_801125DC(CPU* c); // HSD_Panic
void fn_80112638(CPU* c); // HSD_Panic (alt)

uint32_t g_vita_tev_calls = 0;
uint32_t g_vita_tev_stages = 0;
uint32_t g_vita_dl_calls = 0;
}

#ifdef __vita__
namespace {
static uint32_t g_mobj_epoch = 1;
static uint32_t g_tev_col_shadow[8] = {};
static uint32_t g_tev_kon_shadow[8] = {};
static uint8_t  g_tev_col_valid = 0;
static uint8_t  g_tev_kon_valid = 0;
static uint32_t g_tev_ck_epoch = 0;
static uint32_t g_tlut_epoch = 0;
static uint32_t g_tlut_w4[20] = {};
static uint32_t g_tlut_r0[20] = {};
static uint32_t g_tlut_stamp[20] = {};
static uint32_t g_tlut_stamp_frame[20] = {};
static uint32_t g_tlut_valid = 0;
static uint32_t g_tmtx_epoch = 0;
static uint32_t g_tmtx_words[8][12] = {};
static uint8_t  g_tmtx_cnt[8] = {};
static uint8_t  g_tmtx_valid = 0;

// Compiled per-HSD_MObj* BP/XF packet cache:
// 1024 sets x 4 ways (4096 entries) with L1-friendly 16 KB tag table + compact word pool.
// Splits regular BP words from 0xE0..0xE7 TEV color/konst words for branchless replay.
static constexpr uint32_t kMObjSets = 1024u;
static constexpr uint32_t kMObjWays = 4u;
static constexpr uint32_t kMObjPoolWords = 196608u;

struct MObjRecord {
    bool     overflow;
    uint8_t  n_tlut;
    uint8_t  n_bp;
    uint8_t  n_bp_ck;
    uint8_t  n_xf1;
    uint8_t  n_xfb;
    uint8_t  tlut_name[2];
    uint32_t tlut_w4[2], tlut_r0[2];
    uint32_t bp[96];
    uint32_t bp_ck[16];
    uint32_t xf1_addr[32];
    uint32_t xf1_val[32];
    uint32_t xfb_addr[6];
    uint8_t  xfb_cnt[6];
    uint32_t xfb_data[6][16];
};

struct MObjEntry {
    uint8_t  n_tlut;
    uint8_t  n_tobj;
    uint8_t  n_bp;
    uint8_t  n_bp_ck;
    uint8_t  n_xf1;
    uint8_t  n_xfb;
    uint8_t  tlut_name[2];
    uint16_t amb_fl_be;
    uint8_t  has_aobj;
    uint8_t  tevreg_dirty;
    uint8_t  coord_mask;
    uint8_t  _pad0;
    uint16_t pool_cap;
    uint32_t pool_off;
    uint32_t mcls_be, rmode_be, mat_be_ptr, tobj0_be, pe0_be, tev0_be;
    uint32_t lmask_be, amask_be, amblobj_be, amb_col_be;
    uint32_t val_frame;
    uint32_t val_seen_frame;
    uint32_t gx_genmode;
    uint32_t tlut_w4[2], tlut_r0[2];
    uint32_t gx_pe_be[4];
    uint64_t pkt_hash;
};

struct MObjVal {
    // Hot per-frame validation fields (packed into first ~1.5 cache lines)
    uint32_t mat, pe0, tev0, tev0_hash;
    uint32_t mat_be[4];
    uint32_t pe_be[3];
    uint32_t mat_be_4;
    uint32_t tobj_ptr[2];
    uint32_t im_ptr[2];
    uint32_t im_ptr_be[2];
    uint32_t img_ptr_be[2];
    uint32_t tlut_ptr[2];
    uint32_t tlut_data_be[2];
    uint8_t  img_idx[2];
    uint8_t  tlut_idx[2];
    // Cold deep-check / specular fields (only touched every 16 frames or on UI/animated/spec materials)
    uint32_t spec_lmask_be, nlights_be;
    uint32_t tobj_next_be[2];
    uint32_t tflags_be[2];
    uint32_t tobj_tev_be[2];
    uint32_t im_wh_be[2];
    uint32_t im_fmt_be[2];
    uint32_t tlut_obj_be[2];
    uint32_t tobj_id_be[2];
    uint32_t tobj_src_be[2];
    uint32_t tobj_lod_be[2];
    uint32_t tobj_imlist_be[2];
    uint32_t tobj_tllist_be[2];
    uint32_t twrap_s_be[2];
    uint32_t twrap_t_be[2];
    uint32_t tlut_meta_be[2];
    uint32_t tmtx_hash[2];
};

struct DispCtx {
    bool     valid;
    bool     is_ui_cam;
    uint32_t cur_frame;
    uint32_t gx;
    uint32_t lmask_be;
    uint32_t amask_be;
    uint32_t amblobj_be;
    uint32_t amblobj;
    uint32_t amb_col_be;
    uint16_t amb_fl_be;
    uint16_t _pad;
    uint32_t shadow_be;
    uint32_t toon_be;
    uint32_t spec_lmask_be;
    uint32_t nlights_be;
    uint32_t spec_lobj_hash;
    uint32_t spec_lobj_meta_hash;
    bool     has_spec_light;
};

static uint32_t    g_mobj_tags[kMObjSets][kMObjWays] = {};
static uint8_t     g_mobj_rr[kMObjSets] = {};
static MObjEntry*  g_mobj_entries = new MObjEntry[kMObjSets * kMObjWays]();
static MObjVal*    g_mobj_vals = new MObjVal[kMObjSets * kMObjWays]();
static uint32_t*   g_mobj_pool = new uint32_t[kMObjPoolWords]();
static uint32_t    g_mobj_pool_pos = 0u;
static MObjRecord* g_mobj_rec = nullptr;
static uint64_t    g_active_pkt_hash = 0u;
static uint32_t    g_active_pkt_epoch = 0u;
static uint32_t    g_active_tevreg_dirty = 0u;
static uint32_t    g_active_spec_epoch = 0u;
static uint32_t    g_spec_epoch = 1u;
static uint32_t    g_last_mobj_ptr = 0u;
static MObjEntry*  g_last_mobj_ent = nullptr;
static bool        g_hsd_state_dirty = false;
static bool        g_mobj_gx_stale = false;
static uint32_t    g_last_gx_ptr = 0u;
static bool        g_in_disp_all = false;
static uint32_t    g_disp_call_id = 1u;
static DispCtx     g_dctx = {};
static uint32_t    g_cur_tobj_cached_be = 0xFFFFFFFFu;
static uint8_t     g_cur_tobj_cmask = 0u;
static uint32_t    g_vmtx_addr = 0u;
static uint32_t    g_vmtx_s0 = 0u, g_vmtx_s5 = 0u, g_vmtx_s7 = 0u, g_vmtx_s11 = 0u;
static float32x4_t g_vmtx_r0, g_vmtx_r1, g_vmtx_r2;

// Rigid PObj matrix shadow cache (eliminates redundant loads across sibling PObjs on same JObj)
static uint32_t g_pmtx_epoch = 1u;
static uint32_t g_pmtx_shadow_ep = 0u;
static bool     g_pmtx_valid = false;
static bool     g_pmtx_nrm_ok = false;
static bool     g_pmtx_tex_ok = false;
static uint32_t g_pmtx_words[12] = {};
// Skinned envelope XF slot shadow & joint-matrix mutation generation
static bool     g_env_xf_valid = false;
static uint32_t g_jobj_mtx_build_gen = 1u;
static uint32_t g_skel_mtx_build_gen = 1u;
#ifdef __vita__
struct EnvBoneCache {
    uint32_t bj, ib, stamp, frame, mgen;
    float m[12];
};
static EnvBoneCache g_env_bone_cache[256] = {};
static inline void env_bone_cache_invalidate(uint32_t bj) {
    EnvBoneCache& e = g_env_bone_cache[((bj >> 5) * 2654435761u) >> 24];
    if (e.bj == bj) e.frame = 0xFFFFFFFFu;
}
#endif
static uint32_t g_pm_cache_addr = 0u;
static uint32_t g_pm_cache_s0 = 0u, g_pm_cache_s3 = 0u, g_pm_cache_s7 = 0u, g_pm_cache_s11 = 0u;
static float32x4_t g_pm_cache_r0, g_pm_cache_r1, g_pm_cache_r2;
static inline void pmtx_cache_invalidate() { g_pmtx_epoch++; g_pmtx_valid = false; g_env_xf_valid = false; }

// Inline pure-display-list cache for zero-call GXCallDisplayList fast path (keyed by VCD/VAT format!)
struct HleDlPure {
    uint32_t phys, size, s0, s1, s2, vfmt;
};
static HleDlPure* g_hle_dl_pure = new HleDlPure[2048]();

static inline uint32_t raw32(uint32_t a) {
    uint32_t v;
    memcpy(&v, g_mem + (a & 0x01FFFFFFu), 4);
    return v;
}
static inline uint16_t raw16(uint32_t a) {
    uint16_t v;
    memcpy(&v, g_mem + (a & 0x01FFFFFFu), 2);
    return v;
}
static inline void raw_w32(uint32_t a, uint32_t v) {
    memcpy(g_mem + (a & 0x01FFFFFFu), &v, 4);
}
static inline void sync_gx_shadows_from_vita(uint32_t gx) {
    if (__builtin_expect(!g_mobj_gx_stale || gx == 0u, 1)) return;
    g_mobj_gx_stale = false;
    const uint32_t* const bp = g_vita_bp_shadow;
    auto wb = [&](uint32_t addr, uint32_t reg) {
        const uint32_t v = bp[reg];
        if (v != 0xFFFFFFFFu) {
            const uint32_t w = __builtin_bswap32((reg << 24) | (v & 0xFFFFFFu));
            memcpy(g_mem + (addr & 0x01FFFFFFu), &w, 4);
        }
    };
    uint32_t tcs_en = 0u;
    bool have_tref = false;
    for (uint32_t k = 0; k < 8u; k++) {
        const uint32_t reg = 0x28u + k;
        const uint32_t v = bp[reg];
        if (v != 0xFFFFFFFFu) {
            have_tref = true;
            const uint32_t w = __builtin_bswap32((reg << 24) | (v & 0xFFFFFFu));
            memcpy(g_mem + ((gx + 256u + (k << 2)) & 0x01FFFFFFu), &w, 4);
            const uint32_t s0 = k << 1;
            const uint32_t ten0 = (v >> 6) & 1u;
            const uint32_t m0 = ten0 ? (v & 7u) : 0xFFu;
            const uint32_t m0_be = __builtin_bswap32(m0);
            memcpy(g_mem + ((gx + 1180u + (s0 << 2)) & 0x01FFFFFFu), &m0_be, 4);
            if (ten0) tcs_en |= (1u << s0);
            const uint32_t s1 = s0 + 1u;
            const uint32_t ten1 = (v >> 18) & 1u;
            const uint32_t m1 = ten1 ? ((v >> 12) & 7u) : 0xFFu;
            const uint32_t m1_be = __builtin_bswap32(m1);
            memcpy(g_mem + ((gx + 1180u + (s1 << 2)) & 0x01FFFFFFu), &m1_be, 4);
            if (ten1) tcs_en |= (1u << s1);
        }
    }
    if (have_tref) {
        const uint32_t te_be = __builtin_bswap32(tcs_en);
        memcpy(g_mem + ((gx + 1248u) & 0x01FFFFFFu), &te_be, 4);
    }
    for (uint32_t k = 0; k < 8u; k++) {
        wb(gx + 184u + (k << 2), 0x30u + (k << 1));
        wb(gx + 216u + (k << 2), 0x31u + (k << 1));
    }
    static const uint8_t kTM0[8] = {0x80, 0x81, 0x82, 0x83, 0xA0, 0xA1, 0xA2, 0xA3};
    static const uint8_t kTI0[8] = {0x88, 0x89, 0x8A, 0x8B, 0xA8, 0xA9, 0xAA, 0xAB};
    for (uint32_t k = 0; k < 8u; k++) {
        wb(gx + 1148u + (k << 2), kTM0[k]);
        wb(gx + 1116u + (k << 2), kTI0[k]);
    }
    for (uint32_t s = 0; s < 16u; s++) {
        wb(gx + 304u + (s << 2), 0xC0u + (s << 1));
        wb(gx + 368u + (s << 2), 0xC1u + (s << 1));
    }
    for (uint32_t k = 0; k < 8u; k++) {
        wb(gx + 432u + (k << 2), 0xF6u + k);
    }
    if (g_vita_xfr_valid[0] & (1u << 0x18u)) {
        const uint32_t w = __builtin_bswap32(g_vita_xfr_shadow[0x18u]);
        memcpy(g_mem + ((gx + 128u) & 0x01FFFFFFu), &w, 4);
    }
    if (g_vita_xfr_valid[0] & (1u << 0x19u)) {
        const uint32_t w = __builtin_bswap32(g_vita_xfr_shadow[0x19u]);
        memcpy(g_mem + ((gx + 132u) & 0x01FFFFFFu), &w, 4);
    }
}
static inline void mobj_cache_invalidate() {
    if (__builtin_expect(g_mobj_gx_stale, 0)) sync_gx_shadows_from_vita(g_last_gx_ptr);
    g_mobj_epoch++;
    g_last_mobj_ptr = 0u;
    g_last_mobj_ent = nullptr;
    g_dctx.valid = false;
    g_cur_tobj_cached_be = 0xFFFFFFFFu;
}
static inline uint32_t raw32_p(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static inline __attribute__((always_inline)) uint32_t quick_words_hash(const void* p, uint32_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
#ifdef __ARM_NEON
    if (n >= 4u) {
        uint32x4_t acc = vld1q_u32(reinterpret_cast<const uint32_t*>(b));
        uint32_t i = 4u;
        for (; i + 4u <= n; i += 4u) {
            uint32x4_t v = vld1q_u32(reinterpret_cast<const uint32_t*>(b + (i << 2)));
            acc = veorq_u32(vshlq_n_u32(acc, 1), vshrq_n_u32(acc, 31));
            acc = veorq_u32(acc, v);
        }
        uint32_t h = vgetq_lane_u32(acc, 0) ^ (vgetq_lane_u32(acc, 1) * 0x9E3779B1u) ^
                     (vgetq_lane_u32(acc, 2) * 0x85EBCA6Bu) ^ (vgetq_lane_u32(acc, 3) * 0xC2B2AE35u);
        for (; i < n; i++) {
            uint32_t a;
            memcpy(&a, b + (i << 2), 4);
            h = (h ^ a) * 16777619u;
        }
        return h;
    }
#endif
    uint32_t h0 = 0x811C9DC5u, h1 = 0x9E3779B1u, h2 = 0x85EBCA6Bu, h3 = 0xC2B2AE35u;
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        const uint32_t off = i << 2;
        uint32_t a, b0, c0, d;
        memcpy(&a,  b + off,       4);
        memcpy(&b0, b + off + 4u,  4);
        memcpy(&c0, b + off + 8u,  4);
        memcpy(&d,  b + off + 12u, 4);
        h0 = (h0 ^ a)  * 16777619u;
        h1 = (h1 ^ b0) * 16777619u;
        h2 = (h2 ^ c0) * 16777619u;
        h3 = (h3 ^ d)  * 16777619u;
    }
    uint32_t h = h0 ^ ((h1 << 7) | (h1 >> 25)) ^ ((h2 << 13) | (h2 >> 19)) ^ ((h3 << 19) | (h3 >> 13));
    for (; i < n; i++) {
        uint32_t a;
        memcpy(&a, b + (i << 2), 4);
        h = (h ^ a) * 16777619u;
    }
    return h;
}
static inline uint32_t hash_tev_chain(uint32_t tev0, bool& ok) {
    uint32_t h = 2166136261u;
    uint32_t td = tev0;
    uint32_t n = 0u;
    while (td != 0u && n < 4u) {
        h = (h ^ td) * 16777619u;
        h = (h ^ quick_words_hash(phys_ptr(td), 29u)) * 16777619u;
        uint32_t nxt_be;
        memcpy(&nxt_be, g_mem + (td & 0x01FFFFFFu), 4);
        td = __builtin_bswap32(nxt_be);
        n++;
    }
    ok = (td == 0u);
    return h;
}
static inline uint32_t tlut_stamp_hash(uint32_t lut_phys, uint32_t r0) {
    const uint8_t* p = phys_ptr(lut_phys);
    uint32_t bytes = ((r0 >> 10) & 0x3FFu) << 5;
    if (bytes < 32u) bytes = 32u;
    uint32_t a, b, c, d;
    memcpy(&a, p, 4);
    memcpy(&b, p + (bytes >> 2), 4);
    memcpy(&c, p + (bytes >> 1), 4);
    memcpy(&d, p + bytes - 4u, 4);
    uint32_t h = a ^ (b * 0x9E3779B1u) ^ (c * 0x85EBCA6Bu) ^ (d * 0xC2B2AE35u);
    return h ^ (h >> 16);
}
static struct {
    uint64_t t_total, t_setup, t_pmtx, t_mobj_hit, t_mobj_miss, t_pobj_mtx, t_pobj_vcd, t_pobj_dl, t_shape;
    uint64_t t_stree, t_dtree_hit, t_dtree_rec;
    uint32_t n_calls, n_nodes, n_mobj_hit, n_mobj_miss, n_mobj_replay, n_pobj, n_arr_miss, n_vcd_miss, n_pmtx_skip, n_dl_inline, n_shape;
    uint32_t n_stree_hit, n_stree_pobj, n_stree_bytes;
    uint32_t n_dtree_hit, n_dtree_pobj, n_dtree_bytes, n_dtree_rec, n_dtree_fb_nodes, n_dtree_fb_subs;
    uint32_t dt_inv_hdr, dt_inv_hdr_mask, dt_inv_node, dt_inv_dobj, dt_inv_mat, dt_inv_bone;
    uint32_t dt_rej_neg, dt_rej_walk, dt_rej_zero, dt_rej_rec, dt_fb_mask;
    uint32_t st_rej_flag, st_rej_anim, st_rej_sort, st_rej_mat, st_rej_pobj, st_rej_rec;
    uint32_t st_inv_hdr, st_inv_col, st_inv_par, st_inv_nf, st_inv_nm, st_inv_ds, st_inv_mat;
    uint32_t st_d_jf_or, st_d_jcls, st_d_dcls, st_d_spec, st_d_shad, st_d_2tex, st_d_tmtx, st_d_tev, st_d_small, st_d_lim;
    uint32_t m_uncache, m_evict, m_val, m_ovf;
    uint32_t slow_pobj[7]; // 0=oth, 1=ui, 2=st_ds, 3=dt_fb, 4=dt_neg_opa, 5=dt_neg_xlu, 6=prev_in_disp
    bool dumped;
} g_jp = {};
static uint8_t g_jp_slow_src = 0u;

struct DynSpecPatch {
    uint32_t jobj;
    uint32_t lo;
    uint32_t dir_off;
};

struct StaticMtxPatch {
    uint32_t jobj;
    uint32_t pos_off;
    uint32_t nrm_off;
    uint16_t bb_flags;
    uint16_t _pad;
    alignas(16) float jm_le[12];
};
struct StaticNodeCheck {
    uint32_t jobj;
    uint32_t cls_be, next_be, child_be, jf_clean_be, dobj_be;
    uint32_t srt_hash, m0_be, m3_be, m5_be, m7_be, m11_be;
};
struct StaticDynSubtree {
    uint32_t jobj;
    uint32_t cls_be;
    uint32_t next_be;
};
struct StaticMatCheck {
    uint32_t jobj, mobj, mat;
    uint32_t rmode_be, tobj0_be, pe_be, tev_be, tevreg_be, tevreg_hash, mat_be[4], mat_be_4;
    uint8_t  n_tobj;
    uint32_t tobj[2], im_ptr[2], tlut_ptr[2];
    uint32_t tflags_be[2], im_ptr_be[2], img_ptr_be[2], im_wh_be[2], im_fmt_be[2];
    uint32_t tlut_obj_be[2], tlut_data_be[2], tlut_fmt_be[2];
    uint8_t  img_idx[2], tlut_idx[2];
};
struct StaticTreeEntry {
    uint64_t full_key;
    uint32_t key_jobj, key_flags, key_rmode, root_parent;
    uint32_t par_m0_be, par_m3_be, par_m5_be, par_m7_be, par_m11_be;
    uint32_t lmask_be, amask_be, amblobj_be, amb_col_be;
    uint16_t amb_fl_be;
    uint8_t  state; // 0=empty, 1=ready
    uint8_t  sort_mode;
    uint32_t shadow_be, toon_be;
    uint32_t spec_lmask_be;
    uint32_t nlights_be;
    uint32_t spec_lobj_hash;
    uint32_t spec_lobj_meta_hash;
    uint8_t  has_spec_light;
    uint8_t  has_spec_mat;
    uint8_t  has_jobj_spec;
    uint32_t total_pobj;
    uint32_t last_use_fr;
    uint32_t vm_s0, vm_s5, vm_s7, vm_s11;
    std::vector<uint8_t>          gp_bytes;
    std::vector<uint32_t>         chunk_ends;
    std::vector<StaticMtxPatch>   patches;
    std::vector<DynSpecPatch>     spec_patches;
    std::vector<StaticNodeCheck>  nodes;
    std::vector<StaticMatCheck>   mats;
    std::vector<uint32_t>         static_draw_nodes;
    std::vector<uint32_t>         dyn_single_nodes;
    std::vector<StaticDynSubtree> dyn_subtrees;
};
struct StaticNegEntry {
    uint64_t key;
    uint32_t frame;
};
struct StaticMovEntry {
    uint32_t jobj;
    uint32_t frame;
};
static constexpr uint32_t kStaticTreeSets  = 128u;
static constexpr uint32_t kStaticTreeWays  = 4u;
static constexpr uint32_t kStaticTreeSlots = kStaticTreeSets * kStaticTreeWays;
static constexpr uint32_t kStaticNegSlots  = 1024u;
static constexpr uint32_t kStaticMovSets   = 256u;
static constexpr uint32_t kStaticMovWays   = 4u;
static constexpr uint32_t kStaticMovSlots  = kStaticMovSets * kStaticMovWays;
static StaticTreeEntry* g_stree        = new StaticTreeEntry[kStaticTreeSlots]();
static StaticNegEntry*  g_stree_neg    = new StaticNegEntry[kStaticNegSlots]();
static StaticMovEntry*  g_stree_mov    = new StaticMovEntry[kStaticMovSlots]();
static StaticMovEntry*  g_stree_dynmat = new StaticMovEntry[kStaticMovSlots]();
static StaticMovEntry*  g_dtree_dyndobj = new StaticMovEntry[kStaticMovSlots]();
static StaticTreeEntry* g_stree_rec = nullptr;
static uint32_t         g_stree_spec_jobj = 0u;
static uint32_t         g_stree_last_frame = 0u;
static bool             g_stree_has_inst = false;
alignas(16) static float g_stree_inst_world_le[12] = {};

// Dynamic/Skinned Tree Recorded GP Stream Cache:
// Caches animated/skinned character and moving prop subtrees (Pikachu, Smoochum, Psyduck, dancers,
// animated stage props) as self-contained recorded GP streams with flat per-character bone + envelope
// and rigid matrix patching (exploiting linearity vm * sum(w*B) == sum(w*(vm*B)) once per unique bone).
struct DynNodeCheck {
    uint32_t jobj;
    uint32_t cls_be, next_be, child_be, jf_clean_be, dobj_be;
};
struct DynDObjCheck {
    uint32_t dobj;
    uint32_t df_be, next_be, mobj_be, pobj_be;
};
struct DynMatCheck {
    uint32_t jobj, dobj, mobj, mat;
    uint32_t rmode_be, tobj0_be, pe_be, tev_be, tevreg_be, tevreg_hash, mat_be[4], mat_be_4;
    uint8_t  n_tobj;
    uint32_t tobj[2], im_ptr[2], tlut_ptr[2];
    uint32_t tflags_be[2], im_ptr_be[2], img_ptr_be[2], im_wh_be[2], im_fmt_be[2];
    uint32_t tlut_obj_be[2], tlut_data_be[2], tlut_fmt_be[2];
    uint32_t tx_be[2], ty_be[2];
    uint8_t  img_idx[2], tlut_idx[2];
};
struct DynBone {
    uint32_t bj;
    uint32_t ib_addr_be;
    uint8_t  need_ib;
    alignas(16) float ib_le[12];
};
struct DynEnvWeight {
    uint16_t bone_idx;
    float    w;
};
struct DynEnvPatch {
    uint32_t pos_off;
    uint32_t nrm_off;
    uint32_t tex_off;
    uint16_t w_start;
    uint16_t w_count;
    uint8_t  scale_idx; // 0xFF if !has_scale
};
struct DynRigidPatch {
    uint32_t jobj;
    uint32_t pos_off;
    uint32_t nrm_off;
    uint32_t tex_off;
    uint16_t bb_flags;
};
struct DynNodeMask {
    uint32_t jobj;
    uint64_t dobj_mask;
};
struct DynamicTreeEntry {
    uint64_t full_key;
    uint32_t root_parent;
    uint32_t lmask_be, amask_be, amblobj_be, amb_col_be;
    uint16_t amb_fl_be;
    uint8_t  state; // 0=empty, 1=ready
    uint8_t  sort_mode;
    uint32_t shadow_be, toon_be;
    uint32_t spec_lmask_be, nlights_be, spec_lobj_hash, spec_lobj_meta_hash;
    uint8_t  has_spec_light, has_spec_mat, has_jobj_spec;
    uint32_t total_pobj;
    uint32_t last_rec_fr;
    uint32_t last_use_fr;
    uint8_t  mat_inv_streak;
    std::vector<uint8_t>       gp_bytes;
    std::vector<uint32_t>      chunk_ends;
    std::vector<DynNodeCheck>  nodes;
    std::vector<DynDObjCheck>  dobjs;
    std::vector<DynMatCheck>   mats;
    std::vector<DynNodeMask>   draw_nodes;
    std::vector<DynNodeMask>   fallback_nodes;
    std::vector<uint32_t>      fallback_subtrees;
    std::vector<uint32_t>      scale_nodes;
    std::vector<DynBone>       bones;
    std::vector<DynEnvWeight>  env_weights;
    std::vector<DynEnvPatch>   env_patches;
    std::vector<DynRigidPatch> rigid_patches;
    std::vector<DynSpecPatch>  spec_patches;
};
static constexpr uint32_t kDynTreeSets  = 128u;
static constexpr uint32_t kDynTreeWays  = 4u;
static constexpr uint32_t kDynTreeSlots = kDynTreeSets * kDynTreeWays;
static constexpr uint32_t kDynNegSets   = 256u;
static constexpr uint32_t kDynNegWays   = 4u;
static constexpr uint32_t kDynNegSlots  = kDynNegSets * kDynNegWays;
static DynamicTreeEntry* g_dtree = new DynamicTreeEntry[kDynTreeSlots]();
static StaticNegEntry*   g_dtree_neg = new StaticNegEntry[kDynNegSlots]();
static DynamicTreeEntry* g_dtree_rec = nullptr;
static uint32_t          g_dtree_spec_jobj = 0u;
static uint64_t          g_dtree_dobj_mask = ~0ULL;
static uint32_t          g_dtree_last_frame = 0u;
static inline bool dtree_neg_has(uint32_t h32, uint64_t full_key, uint32_t cur_fr) {
    const StaticNegEntry* set = g_dtree_neg + (h32 & (kDynNegSets - 1u)) * kDynNegWays;
    for (uint32_t w = 0u; w < kDynNegWays; w++) {
        if (set[w].key == full_key && (cur_fr - set[w].frame) < 45u) return true;
    }
    return false;
}
static inline void dtree_neg_put(uint32_t h32, uint64_t full_key, uint32_t cur_fr) {
    StaticNegEntry* set = g_dtree_neg + (h32 & (kDynNegSets - 1u)) * kDynNegWays;
    uint32_t best = 0u;
    for (uint32_t w = 0u; w < kDynNegWays; w++) {
        if (set[w].key == full_key || set[w].key == 0u || (cur_fr - set[w].frame) >= 45u) {
            set[w].key = full_key; set[w].frame = cur_fr; return;
        }
        if ((cur_fr - set[w].frame) > (cur_fr - set[best].frame)) best = w;
    }
    set[best].key = full_key; set[best].frame = cur_fr;
}
static inline uint32_t stree_mov_set(uint32_t jobj) {
    uint32_t x = jobj >> 5;
    x = (x ^ (x >> 16)) * 0x45D9F3Bu;
    x ^= (x >> 16);
    return x & (kStaticMovSets - 1u);
}
static inline void stree_mark_table(StaticMovEntry* tbl, uint32_t jobj, uint32_t fr, uint32_t ttl = 1800u) {
    StaticMovEntry* set = tbl + stree_mov_set(jobj) * kStaticMovWays;
    uint32_t best = 0u;
    for (uint32_t w = 0u; w < kStaticMovWays; w++) {
        if (set[w].jobj == jobj) { set[w].frame = fr; return; }
        if (set[w].jobj == 0u || (fr - set[w].frame) >= ttl) { set[w].jobj = jobj; set[w].frame = fr; return; }
        if ((fr - set[w].frame) > (fr - set[best].frame)) best = w;
    }
    set[best].jobj = jobj; set[best].frame = fr;
}
static inline bool stree_in_table(const StaticMovEntry* tbl, uint32_t jobj, uint32_t fr, uint32_t ttl = 1800u) {
    const StaticMovEntry* set = tbl + stree_mov_set(jobj) * kStaticMovWays;
    for (uint32_t w = 0u; w < kStaticMovWays; w++) {
        if (set[w].jobj == jobj && (fr - set[w].frame) < ttl) return true;
    }
    return false;
}
static inline void stree_mark_moving(uint32_t jobj, uint32_t fr) { stree_mark_table(g_stree_mov, jobj, fr); }
static inline bool stree_is_moving(uint32_t jobj, uint32_t fr) { return stree_in_table(g_stree_mov, jobj, fr); }
static inline void stree_mark_dynmat(uint32_t jobj, uint32_t fr) { stree_mark_table(g_stree_dynmat, jobj, fr); }
static inline bool stree_is_dynmat(uint32_t jobj, uint32_t fr) { return stree_in_table(g_stree_dynmat, jobj, fr); }
static inline void dtree_mark_dyndobj(uint32_t dobj, uint32_t fr) { stree_mark_table(g_dtree_dyndobj, dobj, fr, 300u); }
static inline bool dtree_is_dyndobj(uint32_t dobj, uint32_t fr) { return stree_in_table(g_dtree_dyndobj, dobj, fr, 300u); }
static bool g_jp_active = false;
static std::atomic<uint32_t> g_jp_req_frames{0};
static uint32_t g_jp_start_frame = 0;
static uint32_t g_jp_end_frame = 0;
static inline bool jp_on() { return g_jp_active; }
}
extern "C" void vita_jobj_prof_trigger(uint32_t frames) {
    g_jp_req_frames.store(frames ? frames : 60u, std::memory_order_release);
}
#else
extern "C" void vita_jobj_prof_trigger(uint32_t) {}
#endif

namespace {

static inline uint32_t bswap32(uint32_t v) { return __builtin_bswap32(v); }
static inline uint16_t bswap16(uint16_t v) { return __builtin_bswap16(v); }

// Fast main-RAM accessors: all GXData / HSD / MTX / stack structs live in 24MB main RAM (0x80xxxxxx).
// Avoids 15-instruction vita_host_ptr() VM+LC checks on every field read/write.
static inline uint32_t ram_r32(uint32_t a) {
    uint32_t v;
    memcpy(&v, g_mem + (a & 0x01FFFFFFu), 4);
    return bswap32(v);
}
static inline uint16_t ram_r16(uint32_t a) {
    uint16_t v;
    memcpy(&v, g_mem + (a & 0x01FFFFFFu), 2);
    return bswap16(v);
}
static inline uint8_t ram_r8(uint32_t a) {
    return g_mem[a & 0x01FFFFFFu];
}
static inline void ram_w32(uint32_t a, uint32_t v) {
    v = bswap32(v);
    memcpy(g_mem + (a & 0x01FFFFFFu), &v, 4);
}
static inline void ram_w16(uint32_t a, uint16_t v) {
    v = bswap16(v);
    memcpy(g_mem + (a & 0x01FFFFFFu), &v, 2);
}
static inline void ram_w8(uint32_t a, uint8_t v) {
    g_mem[a & 0x01FFFFFFu] = v;
}

static inline void gp_emit_bytes(const void* src, uint32_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    uint32_t gl = g_gp_len;
    if (__builtin_expect(gl < 32u && len < 32u - gl, 1)) {
        memcpy(g_gp_buf + gl, p, len);
        g_gp_len = gl + len;
        return;
    }
    while (len > 0) {
        uint32_t avail = 32u - g_gp_len;
        if (len < avail) {
            memcpy(g_gp_buf + g_gp_len, p, len);
            g_gp_len += len;
            return;
        }
        memcpy(g_gp_buf + g_gp_len, p, avail);
        g_gp_len = 32u;
        gp_flush_line();
        p += avail;
        len -= avail;
    }
}

static inline void gp_emit_zeros(uint32_t len) {
    while (len > 0) {
        uint32_t avail = 32u - g_gp_len;
        if (len < avail) {
            memset(g_gp_buf + g_gp_len, 0, len);
            g_gp_len += len;
            return;
        }
        memset(g_gp_buf + g_gp_len, 0, avail);
        g_gp_len = 32u;
        gp_flush_line();
        len -= avail;
    }
}

// Zero-call inline direct-emitters into g_vita_dir_ptr (backed by g_skim_out) on Vita!
static inline bool vita_bp_check_dedup(uint8_t reg, uint32_t word) {
    if (__builtin_expect(reg >= 0xE0u && reg <= 0xE7u, 0)) {
        if (g_tev_ck_epoch != g_vita_shadow_epoch) {
            g_tev_col_valid = 0;
            g_tev_kon_valid = 0;
            g_tev_ck_epoch = g_vita_shadow_epoch;
        }
        const uint32_t idx = (uint32_t)(reg - 0xE0u);
        const uint8_t bit = (uint8_t)(1u << idx);
        const uint32_t val = word & 0xFFFFFFu;
        if (val & 0x800000u) {
            if ((g_tev_kon_valid & bit) && g_tev_kon_shadow[idx] == val) {
                g_vita_dir_dedup++;
                return true;
            }
            g_tev_kon_valid |= bit;
            g_tev_kon_shadow[idx] = val;
        } else {
            if ((g_tev_col_valid & bit) && g_tev_col_shadow[idx] == val) {
                g_vita_dir_dedup++;
                return true;
            }
            g_tev_col_valid |= bit;
            g_tev_col_shadow[idx] = val;
        }
        return false;
    }
    if (__builtin_expect(reg >= 0x64u && reg <= 0x67u, 0)) return false;
    const uint32_t val = word & 0xFFFFFFu;
    if (g_vita_bp_shadow[reg] == val) {
        g_vita_dir_dedup++;
        return true;
    }
    g_vita_bp_shadow[reg] = val;
    return false;
}

static inline void gp_emit_bp(uint32_t word) {
#ifdef __vita__
    const uint8_t reg = (uint8_t)(word >> 24);
    if (__builtin_expect(g_mobj_rec != nullptr, 0)) {
        if (reg >= 0xE0u && reg <= 0xE7u) {
            const uint32_t key = word & 0xFF800000u;
            bool replaced = false;
            for (uint8_t i = 0; i < g_mobj_rec->n_bp_ck; i++) {
                if ((g_mobj_rec->bp_ck[i] & 0xFF800000u) == key) {
                    g_mobj_rec->bp_ck[i] = word;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) {
                if (g_mobj_rec->n_bp_ck < 16u) g_mobj_rec->bp_ck[g_mobj_rec->n_bp_ck++] = word;
                else g_mobj_rec->overflow = true;
            }
        } else if (reg != 0x00u && !(reg >= 0x64u && reg <= 0x67u)) {
            const uint32_t key = word & 0xFF000000u;
            bool replaced = false;
            for (uint8_t i = 0; i < g_mobj_rec->n_bp; i++) {
                if ((g_mobj_rec->bp[i] & 0xFF000000u) == key) {
                    g_mobj_rec->bp[i] = word;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) {
                if (g_mobj_rec->n_bp < 96u) g_mobj_rec->bp[g_mobj_rec->n_bp++] = word;
                else g_mobj_rec->overflow = true;
            }
        }
    }
    if (__builtin_expect(reg != 0x45u && reg != 0x47u && reg != 0x48u && reg != 0x52u && reg != 0xFEu, 1)) {
        uint8_t* p = g_vita_dir_ptr;
        if (__builtin_expect(p != nullptr && g_gp_len == 0u && g_vita_direct_ok != 0u && p + 5u <= g_vita_dir_end, 1)) {
            if (vita_bp_check_dedup(reg, word)) return;
            const uint32_t be = bswap32(word);
            p[0] = 0x61u;
            memcpy(p + 1, &be, 4);
            g_vita_dir_ptr = p + 5u;
            return;
        }
        if (gp_dir_reserve(5u) && g_vita_direct_ok != 0u) {
            if (vita_bp_check_dedup(reg, word)) return;
            uint8_t* dst = g_vita_dir_ptr;
            const uint32_t be = bswap32(word);
            dst[0] = 0x61u;
            memcpy(dst + 1, &be, 4);
            g_vita_dir_ptr = dst + 5u;
            return;
        }
    } else {
        g_vita_direct_ok = 0u;
    }
#endif
    const uint32_t gl = g_gp_len;
    const uint32_t be = bswap32(word);
    if (__builtin_expect(gl <= 26u, 1)) {
        g_gp_buf[gl] = 0x61;
        memcpy(g_gp_buf + gl + 1, &be, 4);
        g_gp_len = gl + 5u;
        return;
    }
    uint8_t cmd[5];
    cmd[0] = 0x61;
    memcpy(cmd + 1, &be, 4);
    gp_emit_bytes(cmd, 5);
}

static inline bool words_eq32(const void* a, const void* b, uint32_t nwords) {
    const uint32_t* pa = static_cast<const uint32_t*>(a);
    const uint32_t* pb = static_cast<const uint32_t*>(b);
    for (uint32_t i = 0; i < nwords; i++) {
        if (pa[i] != pb[i]) return false;
    }
    return true;
}

static inline void gp_emit_cp(uint8_t reg, uint32_t val) {
#ifdef __vita__
    uint8_t* p = g_vita_dir_ptr;
    if (__builtin_expect(p != nullptr && g_gp_len == 0u && p + 6u <= g_vita_dir_end, 1)) {
        const uint32_t w = reg >> 5;
        const uint32_t bit = 1u << (reg & 31u);
        if ((g_vita_cp_valid[w] & bit) && g_vita_cp_shadow[reg] == val) {
            g_vita_dir_dedup++;
            return;
        }
        g_vita_cp_valid[w] |= bit;
        if (g_vita_cp_shadow[reg] != val) {
            g_vita_cp_shadow[reg] = val;
            if (reg >= 0x50u && reg < 0xA0u) g_vita_cp_gen++;
        }
        const uint32_t be = bswap32(val);
        p[0] = 0x08u;
        p[1] = reg;
        memcpy(p + 2, &be, 4);
        g_vita_dir_ptr = p + 6u;
        return;
    }
    if (__builtin_expect(gp_try_direct_cp(reg, val), 1)) return;
#endif
    const uint32_t gl = g_gp_len;
    const uint32_t be = bswap32(val);
    if (__builtin_expect(gl <= 25u, 1)) {
        g_gp_buf[gl] = 0x08;
        g_gp_buf[gl + 1] = reg;
        memcpy(g_gp_buf + gl + 2, &be, 4);
        g_gp_len = gl + 6u;
        return;
    }
    uint8_t cmd[6];
    cmd[0] = 0x08;
    cmd[1] = reg;
    memcpy(cmd + 2, &be, 4);
    gp_emit_bytes(cmd, 6);
}

static inline void gp_emit_xf1(uint32_t addr, uint32_t val) {
#ifdef __vita__
    if (__builtin_expect(g_mobj_rec != nullptr, 0)) {
        bool replaced = false;
        for (uint8_t i = 0; i < g_mobj_rec->n_xf1; i++) {
            if (g_mobj_rec->xf1_addr[i] == addr) {
                g_mobj_rec->xf1_val[i] = val;
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            if (g_mobj_rec->n_xf1 < 32u) {
                const uint8_t i = g_mobj_rec->n_xf1++;
                g_mobj_rec->xf1_addr[i] = addr;
                g_mobj_rec->xf1_val[i]  = val;
            } else {
                g_mobj_rec->overflow = true;
            }
        }
    }
    uint8_t* p = g_vita_dir_ptr;
    if (__builtin_expect(p != nullptr && g_gp_len == 0u && p + 9u <= g_vita_dir_end, 1)) {
        if (addr >= 0x1000u && addr < 0x1060u) {
            const uint32_t r = addr - 0x1000u;
            const uint32_t w = r >> 5;
            const uint32_t bit = 1u << (r & 31u);
            if ((g_vita_xfr_valid[w] & bit) && g_vita_xfr_shadow[r] == val) {
                g_vita_dir_dedup++;
                return;
            }
            g_vita_xfr_valid[w] |= bit;
            g_vita_xfr_shadow[r] = val;
        }
        const uint32_t hdr = bswap32(addr & 0xFFFFu);
        const uint32_t be  = bswap32(val);
        p[0] = 0x10u;
        memcpy(p + 1, &hdr, 4);
        memcpy(p + 5, &be, 4);
        g_vita_dir_ptr = p + 9u;
        return;
    }
    if (gp_dir_reserve(9u)) {
        if (addr >= 0x1000u && addr < 0x1060u) {
            const uint32_t r = addr - 0x1000u;
            const uint32_t w = r >> 5;
            const uint32_t bit = 1u << (r & 31u);
            if ((g_vita_xfr_valid[w] & bit) && g_vita_xfr_shadow[r] == val) {
                g_vita_dir_dedup++;
                return;
            }
            g_vita_xfr_valid[w] |= bit;
            g_vita_xfr_shadow[r] = val;
        }
        uint8_t* dst = g_vita_dir_ptr;
        const uint32_t hdr = bswap32(addr & 0xFFFFu);
        const uint32_t be  = bswap32(val);
        dst[0] = 0x10u;
        memcpy(dst + 1, &hdr, 4);
        memcpy(dst + 5, &be, 4);
        g_vita_dir_ptr = dst + 9u;
        return;
    }
#endif
    const uint32_t gl = g_gp_len;
    const uint32_t hdr = bswap32(addr);
    const uint32_t be = bswap32(val);
    if (__builtin_expect(gl <= 22u, 1)) {
        g_gp_buf[gl] = 0x10;
        memcpy(g_gp_buf + gl + 1, &hdr, 4);
        memcpy(g_gp_buf + gl + 5, &be, 4);
        g_gp_len = gl + 9u;
        return;
    }
    uint8_t cmd[9];
    cmd[0] = 0x10;
    memcpy(cmd + 1, &hdr, 4);
    memcpy(cmd + 5, &be, 4);
    gp_emit_bytes(cmd, 9);
}

static inline void gp_emit_xf_hdr(uint32_t addr, uint32_t count_minus_1) {
    const uint32_t gl = g_gp_len;
    const uint32_t hdr = bswap32((count_minus_1 << 16) | (addr & 0xFFFFu));
    if (__builtin_expect(gl <= 26u, 1)) {
        g_gp_buf[gl] = 0x10;
        memcpy(g_gp_buf + gl + 1, &hdr, 4);
        g_gp_len = gl + 5u;
        return;
    }
    uint8_t cmd[5];
    cmd[0] = 0x10;
    memcpy(cmd + 1, &hdr, 4);
    gp_emit_bytes(cmd, 5);
}

static inline void gp_emit_xf_block(uint32_t addr, uint32_t count, const void* be_src) {
#ifdef __vita__
    if (__builtin_expect(g_mobj_rec != nullptr, 0)) {
        if (g_mobj_rec->n_xfb < 6u && count <= 16u) {
            const uint8_t i = g_mobj_rec->n_xfb++;
            g_mobj_rec->xfb_addr[i] = addr;
            g_mobj_rec->xfb_cnt[i]  = (uint8_t)count;
            memcpy(g_mobj_rec->xfb_data[i], be_src, count * 4u);
        } else {
            g_mobj_rec->overflow = true;
        }
    }
    const uint32_t nbytes = count * 4u;
    const uint32_t add = 5u + nbytes;
    uint8_t* p = g_vita_dir_ptr;
    if (__builtin_expect(p != nullptr && g_gp_len == 0u && p + add <= g_vita_dir_end, 1)) {
        if (__builtin_expect(addr >= 0x1000u && addr < 0x1060u, 0)) {
            memset(g_vita_xfr_valid, 0, sizeof(g_vita_xfr_valid));
        }
        if (__builtin_expect(addr >= 0x500u && addr < 0x560u, 0)) {
            g_tmtx_valid = 0u;
        }
        const uint32_t hdr = bswap32(((count - 1u) << 16) | (addr & 0xFFFFu));
        p[0] = 0x10u;
        memcpy(p + 1, &hdr, 4);
        memcpy(p + 5, be_src, nbytes);
        g_vita_dir_ptr = p + add;
        return;
    }
    if (gp_dir_reserve(add)) {
        if (__builtin_expect(addr >= 0x1000u && addr < 0x1060u, 0)) {
            memset(g_vita_xfr_valid, 0, sizeof(g_vita_xfr_valid));
        }
        if (__builtin_expect(addr >= 0x500u && addr < 0x560u, 0)) {
            g_tmtx_valid = 0u;
        }
        uint8_t* dst = g_vita_dir_ptr;
        const uint32_t hdr = bswap32(((count - 1u) << 16) | (addr & 0xFFFFu));
        dst[0] = 0x10u;
        memcpy(dst + 1, &hdr, 4);
        memcpy(dst + 5, be_src, nbytes);
        g_vita_dir_ptr = dst + add;
        return;
    }
#endif
    gp_emit_xf_hdr(addr, count - 1u);
    gp_emit_bytes(be_src, count * 4u);
}

static inline uint32_t gx_data_ptr(CPU* c) {
    const uint32_t gx = ram_r32(c->r[2] + (uint32_t)-29296);
#ifdef __vita__
    g_last_gx_ptr = gx;
#endif
    return gx;
}

static inline float rd_f32(uint32_t addr) {
    uint32_t u = ram_r32(addr);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline double rd_f64(uint32_t addr) {
    uint64_t u = ((uint64_t)ram_r32(addr) << 32) | (uint64_t)ram_r32(addr + 4);
    double d;
    memcpy(&d, &u, 8);
    return d;
}

static inline uint8_t clamp_u8(int32_t v) {
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return (uint8_t)v;
}

static inline void do_gx_set_matrix_index(CPU* c, int32_t id) {
    const uint32_t gx = gx_data_ptr(c);
    if (id < 5) {
        const uint32_t v = ram_r32(gx + 128);
        gp_emit_cp(0x30, v);
        gp_emit_xf1(0x1018u, v);
    } else {
        const uint32_t v = ram_r32(gx + 132);
        gp_emit_cp(0x40, v);
        gp_emit_xf1(0x1019u, v);
    }
    ram_w16(gx + 2, 1);
}

static inline void do_gx_pix_mode_sync(uint32_t gx) {
    gp_emit_bp(ram_r32(gx + 476));
    ram_w16(gx + 2, 0);
}

static inline void do_gx_set_tev_color(uint32_t gx, uint32_t id, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    const uint32_t reg_ra = ((0xE0u + id * 2u) << 24) | ((uint32_t)a << 12) | r;
    const uint32_t reg_bg = ((0xE1u + id * 2u) << 24) | ((uint32_t)g << 12) | b;
    gp_emit_bp(reg_ra);
    gp_emit_bp(reg_bg);
    ram_w16(gx + 2, 0);
}

static inline void do_gx_set_tev_kcolor(uint32_t gx, uint32_t id, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    const uint32_t reg_ra = ((0xE0u + id * 2u) << 24) | 0x800000u | ((uint32_t)a << 12) | r;
    const uint32_t reg_bg = ((0xE1u + id * 2u) << 24) | 0x800000u | ((uint32_t)g << 12) | b;
    gp_emit_bp(reg_ra);
    gp_emit_bp(reg_bg);
    ram_w16(gx + 2, 0);
}

static inline void do_gx_set_su_tex_size(uint32_t gx, uint32_t map, uint32_t coord) {
    const uint32_t tdim  = ram_r32(gx + 1116u + (map << 2));
    const uint32_t tmode = ram_r32(gx + 1148u + (map << 2));
    const uint32_t s_addr = gx + 184u + (coord << 2);
    const uint32_t t_addr = gx + 216u + (coord << 2);
    const uint32_t ss = (ram_r32(s_addr) & 0xFFFE0000u) | (tdim & 0x3FFu) | (((tmode & 3u) == 1u) ? 0x10000u : 0u);
    const uint32_t ts = (ram_r32(t_addr) & 0xFFFE0000u) | ((tdim >> 10) & 0x3FFu) | ((((tmode >> 2) & 3u) == 1u) ? 0x10000u : 0u);
    ram_w32(s_addr, ss);
    ram_w32(t_addr, ts);
    gp_emit_bp(ss);
    gp_emit_bp(ts);
    ram_w16(gx + 2, 0);
}

static inline void do_gx_set_su_tex_regs(uint32_t gx) {
    const uint32_t tcs_man = ram_r32(gx + 1244u);
    if (tcs_man == 0xFFu) return;
    const uint32_t genmode = ram_r32(gx + 516u);
    const uint32_t ntev = ((genmode >> 10) & 0xFu) + 1u;
    const uint32_t nind = (genmode >> 16) & 7u;
    if (nind > 0u) {
        const uint32_t iref = ram_r32(gx + 288u);
        for (uint32_t i = 0; i < nind; i++) {
            const uint32_t map = (iref >> (i * 6u)) & 7u;
            const uint32_t coord = (iref >> (i * 6u + 3u)) & 7u;
            if ((tcs_man & (1u << coord)) == 0u) {
                do_gx_set_su_tex_size(gx, map, coord);
            }
        }
    }
    const uint32_t tcs_en = ram_r32(gx + 1248u);
    for (uint32_t s = 0; s < ntev; s++) {
        const uint32_t map = ram_r32(gx + 1180u + (s << 2)) & 0xFFFFFEFFu;
        if (map == 0xFFu) continue;
        const uint32_t tref = ram_r32(gx + 256u + ((s >> 1) << 2));
        const uint32_t coord = (s & 1u) ? ((tref >> 15) & 7u) : ((tref >> 3) & 7u);
        if ((tcs_man & (1u << coord)) == 0u && (tcs_en & (1u << s)) != 0u) {
            do_gx_set_su_tex_size(gx, map, coord);
        }
    }
}

static inline void do_gx_update_bp_mask(uint32_t gx) {
    const uint32_t nind = (ram_r32(gx + 516u) >> 16) & 7u;
    uint32_t mask = 0u;
    if (nind > 0u) {
        const uint32_t iref = ram_r32(gx + 288u);
        for (uint32_t i = 0; i < nind && i < 4u; i++) {
            mask |= (1u << ((iref >> (i * 6u)) & 7u));
        }
    }
    const uint32_t reg = ram_r32(gx + 292u);
    if ((reg & 0xFFu) == mask) return;
    const uint32_t nreg = (reg & 0xFFFFFF00u) | mask;
    ram_w32(gx + 292u, nreg);
    gp_emit_bp(nreg);
    ram_w16(gx + 2u, 0);
}

static inline void do_gx_set_gen_mode(uint32_t gx) {
    gp_emit_bp(ram_r32(gx + 516u));
    ram_w16(gx + 2u, 0);
}

static inline void do_gx_set_vtx_attr_xf(uint32_t gx) {
    const uint32_t vcd_lo = ram_r32(gx + 20u);
    const uint32_t vcd_hi = ram_r32(gx + 24u);
    const uint32_t nclr = (((vcd_lo >> 13) & 3u) != 0u ? 1u : 0u) + (((vcd_lo >> 15) & 3u) != 0u ? 1u : 0u);
    const uint32_t nnrm = (ram_r8(gx + 1053u) != 0u) ? 2u : ((ram_r8(gx + 1052u) != 0u) ? 1u : 0u);
    uint32_t ntex = 0u;
    for (uint32_t i = 0; i < 8u; i++) {
        if (((vcd_hi >> (i * 2u)) & 3u) != 0u) ntex++;
    }
    gp_emit_xf1(0x1008u, nclr | (nnrm << 2) | (ntex << 4));
    ram_w16(gx + 2u, 1);
}

static inline void do_gx_set_vcd(uint32_t gx) {
    gp_emit_cp(0x50, ram_r32(gx + 20u));
    gp_emit_cp(0x60, ram_r32(gx + 24u));
    do_gx_set_vtx_attr_xf(gx);
}

static inline void do_gx_set_vat(uint32_t gx) {
    const uint8_t dirty = ram_r8(gx + 1267u);
    if (!dirty) return;
    for (uint32_t i = 0; i < 8u; i++) {
        if (dirty & (1u << i)) {
            gp_emit_cp((uint8_t)(0x70u | i), ram_r32(gx + 28u + (i << 2)));
            gp_emit_cp((uint8_t)(0x80u | i), ram_r32(gx + 60u + (i << 2)));
            gp_emit_cp((uint8_t)(0x90u | i), ram_r32(gx + 92u + (i << 2)));
        }
    }
    ram_w8(gx + 1267u, 0);
}

static inline void do_gx_calc_vlim(CPU* c, uint32_t gx) {
    if (ram_r16(gx + 4u) == 0u) return;
    const uint32_t vcd_lo = ram_r32(gx + 20u);
    const uint32_t vcd_hi = ram_r32(gx + 24u);
    const uint32_t vat0a  = ram_r32(gx + 28u);
    const uint32_t r13    = c->r[13];
    const uint32_t tbl_pn  = r13 + (uint32_t)-24904;
    const uint32_t tbl_clr = r13 + (uint32_t)-24912;
    const uint32_t tbl_tex = r13 + (uint32_t)-24908;
    const uint32_t nrm_mult = ((vat0a >> 9) & 1u) ? 3u : 1u;
    uint32_t sz = (uint32_t)__builtin_popcount(vcd_lo & 0x1FFu);
    sz += ram_r8(tbl_pn + ((vcd_lo >> 9) & 3u));
    sz += ram_r8(tbl_pn + ((vcd_lo >> 11) & 3u)) * nrm_mult;
    sz += ram_r8(tbl_clr + ((vcd_lo >> 13) & 3u));
    sz += ram_r8(tbl_clr + ((vcd_lo >> 15) & 3u));
    for (uint32_t i = 0; i < 8u; i++) {
        sz += ram_r8(tbl_tex + ((vcd_hi >> (i * 2u)) & 3u));
    }
    ram_w16(gx + 6u, (uint16_t)sz);
}

static inline void do_gx_set_tev_op(uint32_t gx, uint32_t stage, uint32_t mode) {
    const uint32_t base = 0x802A7FD8u + (mode << 2);
    const uint32_t c_val = ram_r32(stage == 0u ? base : (base + 20u));
    const uint32_t a_val = ram_r32(stage == 0u ? (base + 40u) : (base + 60u));
    const uint32_t c_addr = gx + 304u + (stage << 2);
    const uint32_t a_addr = gx + 368u + (stage << 2);
    const uint32_t c_reg = (ram_r32(c_addr) & 0xFF000000u) | (c_val & 0xFFFFFFu);
    const uint32_t a_reg = (ram_r32(a_addr) & 0xFF00000Fu) | (a_val & 0xFFFFF0u);
    gp_emit_bp(c_reg);
    ram_w32(c_addr, c_reg);
    gp_emit_bp(a_reg);
    ram_w32(a_addr, a_reg);
    ram_w16(gx + 2, 0);
}

static inline void do_gx_set_tev_color_in(uint32_t gx, uint32_t stage, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const uint32_t addr = gx + 304u + (stage << 2);
    const uint32_t reg = (ram_r32(addr) & 0xFFFF0000u) |
                         ((a & 0xFu) << 12) | ((b & 0xFu) << 8) | ((c & 0xFu) << 4) | (d & 0xFu);
    gp_emit_bp(reg);
    ram_w32(addr, reg);
    ram_w16(gx + 2, 0);
}

static inline void do_gx_set_tev_alpha_in(uint32_t gx, uint32_t stage, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const uint32_t addr = gx + 368u + (stage << 2);
    const uint32_t reg = (ram_r32(addr) & 0xFFFF000Fu) |
                         ((a & 7u) << 13) | ((b & 7u) << 10) | ((c & 7u) << 7) | ((d & 7u) << 4);
    gp_emit_bp(reg);
    ram_w32(addr, reg);
    ram_w16(gx + 2, 0);
}

static inline void do_gx_set_tev_color_op(uint32_t gx, uint32_t stage, uint32_t op, uint32_t bias,
                                          uint32_t scale, uint32_t clamp, uint32_t out_reg) {
    const uint32_t addr = gx + 304u + (stage << 2);
    uint32_t reg = ram_r32(addr);
    reg = (reg & 0xFF00FFFFu) | ((op & 1u) << 18) | ((clamp & 1u) << 19) | ((out_reg & 3u) << 22);
    if ((int32_t)op <= 1) {
        reg |= ((scale & 3u) << 20) | ((bias & 3u) << 16);
    } else {
        reg |= (((op >> 1) & 3u) << 20) | (3u << 16);
    }
    gp_emit_bp(reg);
    ram_w32(addr, reg);
    ram_w16(gx + 2, 0);
}

static inline void do_gx_set_tev_alpha_op(uint32_t gx, uint32_t stage, uint32_t op, uint32_t bias,
                                          uint32_t scale, uint32_t clamp, uint32_t out_reg) {
    const uint32_t addr = gx + 368u + (stage << 2);
    uint32_t reg = ram_r32(addr);
    reg = (reg & 0xFF00FFFFu) | ((op & 1u) << 18) | ((clamp & 1u) << 19) | ((out_reg & 3u) << 22);
    if ((int32_t)op <= 1) {
        reg |= ((scale & 3u) << 20) | ((bias & 3u) << 16);
    } else {
        reg |= (((op >> 1) & 3u) << 20) | (3u << 16);
    }
    gp_emit_bp(reg);
    ram_w32(addr, reg);
    ram_w16(gx + 2, 0);
}

static inline void do_gx_set_tev_swap_mode(uint32_t gx, uint32_t stage, uint32_t ras_sel, uint32_t tex_sel) {
    const uint32_t addr = gx + 368u + (stage << 2);
    const uint32_t reg = (ram_r32(addr) & 0xFFFFFFF0u) | (ras_sel & 3u) | ((tex_sel & 3u) << 2);
    ram_w32(addr, reg);
    gp_emit_bp(reg);
    ram_w16(gx + 2, 0);
}

static inline void do_gx_set_tev_order(uint32_t gx, uint32_t stage, uint32_t coord, uint32_t map, uint32_t color) {
    ram_w32(gx + 1180u + (stage << 2), map);
    uint32_t tmap = map & 0xFFFFFEFFu;
    if (tmap >= 8u) tmap = 0u;
    const uint32_t tcs_en_addr = gx + 1248u;
    if ((int32_t)coord >= 8) {
        ram_w32(tcs_en_addr, ram_r32(tcs_en_addr) & ~(1u << (stage & 31u)));
        coord = 0u;
    } else {
        ram_w32(tcs_en_addr, ram_r32(tcs_en_addr) | (1u << (stage & 31u)));
    }
    const uint32_t ch = ((int32_t)color == 255) ? 7u : ram_r32(0x802A8028u + (color << 2));
    const uint32_t ten = ((int32_t)map != 255 && (map & 0x100u) == 0u) ? 1u : 0u;
    const uint32_t tref_addr = gx + 256u + ((stage >> 1) << 2);
    uint32_t tref = ram_r32(tref_addr);
    if (stage & 1u) {
        tref = (tref & 0xFF000FFFu) | ((tmap & 7u) << 12) | ((coord & 7u) << 15) | (ten << 18) | ((ch & 7u) << 19);
    } else {
        tref = (tref & 0xFFFFF000u) | (tmap & 7u) | ((coord & 7u) << 3) | (ten << 6) | ((ch & 7u) << 7);
    }
    ram_w32(tref_addr, tref);
    gp_emit_bp(tref);
    ram_w16(gx + 2, 0);
    ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 1u);
}

// Coalesced HSD TEV stage setter: merges redundant writes to the same BP register
// (color_op+color_in -> 1 BP, alpha_op+alpha_in+swap -> 1 BP, kcolor_sel+kalpha_sel -> 1 BP).
// 100% bit-exact GXData and final BP register state with 2x fewer FIFO commands!
static inline void do_hsd_state_set_tev_stage(uint32_t gx, uint32_t desc) {
    const uint32_t stage = ram_r32(desc + 8u);
    do_gx_set_tev_order(gx, stage, ram_r32(desc + 12u), ram_r32(desc + 16u), ram_r32(desc + 20u));
    const uint32_t c_addr = gx + 304u + (stage << 2);
    const uint32_t a_addr = gx + 368u + (stage << 2);
    if (ram_r32(desc + 4u) == 0u) {
        const uint32_t mode = ram_r32(desc + 24u);
        const uint32_t base = 0x802A7FD8u + (mode << 2);
        const uint32_t c_val = ram_r32(stage == 0u ? base : (base + 20u));
        const uint32_t a_val = ram_r32(stage == 0u ? (base + 40u) : (base + 60u));
        const uint32_t c_reg = (ram_r32(c_addr) & 0xFF000000u) | (c_val & 0xFFFFFFu);
        // swap_mode(0, 0) clears bits 0..3 of a_reg
        const uint32_t a_reg = (ram_r32(a_addr) & 0xFF000000u) | (a_val & 0xFFFFF0u);
        ram_w32(c_addr, c_reg);
        ram_w32(a_addr, a_reg);
        gp_emit_bp(c_reg);
        gp_emit_bp(a_reg);
    } else {
        const uint32_t cop = ram_r32(desc + 24u);
        uint32_t c_reg = (ram_r32(c_addr) & 0xFF000000u) |
                         ((cop & 1u) << 18) | ((ram_r8(desc + 52u) & 1u) << 19) | ((ram_r32(desc + 56u) & 3u) << 22) |
                         ((ram_r32(desc + 28u) & 0xFu) << 12) | ((ram_r32(desc + 32u) & 0xFu) << 8) |
                         ((ram_r32(desc + 36u) & 0xFu) << 4) | (ram_r32(desc + 40u) & 0xFu);
        if ((int32_t)cop <= 1) {
            c_reg |= ((ram_r32(desc + 44u) & 3u) << 20) | ((ram_r32(desc + 48u) & 3u) << 16);
        } else {
            c_reg |= (((cop >> 1) & 3u) << 20) | (3u << 16);
        }
        ram_w32(c_addr, c_reg);
        gp_emit_bp(c_reg);

        const uint32_t aop = ram_r32(desc + 60u);
        uint32_t a_reg = (ram_r32(a_addr) & 0xFF000000u) |
                         ((aop & 1u) << 18) | ((ram_r8(desc + 88u) & 1u) << 19) | ((ram_r32(desc + 92u) & 3u) << 22) |
                         ((ram_r32(desc + 64u) & 7u) << 13) | ((ram_r32(desc + 68u) & 7u) << 10) |
                         ((ram_r32(desc + 72u) & 7u) << 7) | ((ram_r32(desc + 76u) & 7u) << 4) |
                         (ram_r32(desc + 100u) & 3u) | ((ram_r32(desc + 104u) & 3u) << 2);
        if ((int32_t)aop <= 1) {
            a_reg |= ((ram_r32(desc + 80u) & 3u) << 20) | ((ram_r32(desc + 84u) & 3u) << 16);
        } else {
            a_reg |= (((aop >> 1) & 3u) << 20) | (3u << 16);
        }
        ram_w32(a_addr, a_reg);
        gp_emit_bp(a_reg);

        const uint32_t ksel_addr = gx + 432u + ((stage >> 1) << 2);
        const uint32_t kcsel = ram_r32(desc + 108u) & 0x1Fu;
        const uint32_t kasel = ram_r32(desc + 112u) & 0x1Fu;
        uint32_t ksel = ram_r32(ksel_addr);
        if (stage & 1u) {
            ksel = (ksel & 0xFF003FFFu) | (kcsel << 14) | (kasel << 19);
        } else {
            ksel = (ksel & 0xFFFFC00Fu) | (kcsel << 4) | (kasel << 9);
        }
        ram_w32(ksel_addr, ksel);
        gp_emit_bp(ksel);
    }
    ram_w16(gx + 2, 0);
}

} // namespace

// ---------------------------------------------------------------------------
// Standard library memory ops
// ---------------------------------------------------------------------------

extern "C" void hle___fill_mem(CPU* c) {
    const uint32_t dst = c->r[3];
    const uint8_t val = (uint8_t)(c->r[4] & 0xFFu);
    const uint32_t len = c->r[5];
    if (len > 0) {
        if ((dst & 0xFE000000u) == 0x80000000u) {
            memset(g_mem + (dst & 0x01FFFFFFu), val, len);
        } else {
            for (uint32_t i = 0; i < len; i++) mem_w8(dst + i, val);
        }
    }
}

extern "C" void hle_memset(CPU* c) {
    const uint32_t dst = c->r[3];
    hle___fill_mem(c);
    c->r[3] = dst;
}

extern "C" void hle_memcpy(CPU* c) {
    const uint32_t dst = c->r[3];
    const uint32_t src = c->r[4];
    const uint32_t len = c->r[5];
    if (len > 0) {
        if ((dst & 0xFE000000u) == 0x80000000u && (src & 0xFE000000u) == 0x80000000u) {
            memmove(g_mem + (dst & 0x01FFFFFFu), g_mem + (src & 0x01FFFFFFu), len);
        } else if (src < dst) {
            for (uint32_t i = len; i > 0; i--) mem_w8(dst + i - 1, mem_r8(src + i - 1));
        } else {
            for (uint32_t i = 0; i < len; i++) mem_w8(dst + i, mem_r8(src + i));
        }
    }
    c->r[3] = dst;
}

// ---------------------------------------------------------------------------
// Dolphin MTX / VEC
// ---------------------------------------------------------------------------

extern "C" void hle_PSMTXCopy(CPU* c) {
    const uint32_t src = c->r[3];
    const uint32_t dst = c->r[4];
    if (src != dst) {
        memmove(phys_ptr(dst), phys_ptr(src), 48);
    }
}

extern "C" void hle_PSMTXConcat(CPU* c) {
    const uint32_t a_addr = c->r[3];
    const uint32_t b_addr = c->r[4];
    const uint32_t ab_addr = c->r[5];
#ifdef __vita__
    const uint8_t* ap = phys_ptr(a_addr);
    const uint8_t* bp = phys_ptr(b_addr);
    const float32x4_t b0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(bp + 0)));
    const float32x4_t b1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(bp + 16)));
    const float32x4_t b2 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(bp + 32)));
    static const float kMask0001[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    const float32x4_t m0001 = vld1q_f32(kMask0001);
    float32x4_t r0, r1, r2;
    {
        const float32x4_t a0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(ap + 0)));
        const float32x2_t a0_lo = vget_low_f32(a0), a0_hi = vget_high_f32(a0);
        r0 = vmulq_lane_f32(b0, a0_lo, 0);
        r0 = vmlaq_lane_f32(r0, b1, a0_lo, 1);
        r0 = vmlaq_lane_f32(r0, b2, a0_hi, 0);
        r0 = vmlaq_lane_f32(r0, m0001, a0_hi, 1);
    }
    {
        const float32x4_t a1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(ap + 16)));
        const float32x2_t a1_lo = vget_low_f32(a1), a1_hi = vget_high_f32(a1);
        r1 = vmulq_lane_f32(b0, a1_lo, 0);
        r1 = vmlaq_lane_f32(r1, b1, a1_lo, 1);
        r1 = vmlaq_lane_f32(r1, b2, a1_hi, 0);
        r1 = vmlaq_lane_f32(r1, m0001, a1_hi, 1);
    }
    {
        const float32x4_t a2 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(ap + 32)));
        const float32x2_t a2_lo = vget_low_f32(a2), a2_hi = vget_high_f32(a2);
        r2 = vmulq_lane_f32(b0, a2_lo, 0);
        r2 = vmlaq_lane_f32(r2, b1, a2_lo, 1);
        r2 = vmlaq_lane_f32(r2, b2, a2_hi, 0);
        r2 = vmlaq_lane_f32(r2, m0001, a2_hi, 1);
    }
    uint8_t* rp = phys_ptr(ab_addr);
    vst1q_u8(rp + 0,  vrev32q_u8(vreinterpretq_u8_f32(r0)));
    vst1q_u8(rp + 16, vrev32q_u8(vreinterpretq_u8_f32(r1)));
    vst1q_u8(rp + 32, vrev32q_u8(vreinterpretq_u8_f32(r2)));
#else
    float a[12], b[12], r[12];
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(phys_ptr(a_addr));
    const uint32_t* bp = reinterpret_cast<const uint32_t*>(phys_ptr(b_addr));
    for (int i = 0; i < 12; i++) {
        uint32_t ua = bswap32(ap[i]), ub = bswap32(bp[i]);
        memcpy(&a[i], &ua, 4);
        memcpy(&b[i], &ub, 4);
    }
    for (int row = 0; row < 3; row++) {
        const float a0 = a[row * 4 + 0], a1 = a[row * 4 + 1], a2 = a[row * 4 + 2], a3 = a[row * 4 + 3];
        r[row * 4 + 0] = a0 * b[0] + a1 * b[4] + a2 * b[8];
        r[row * 4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9];
        r[row * 4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10];
        r[row * 4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a3;
    }
    uint32_t* rp = reinterpret_cast<uint32_t*>(phys_ptr(ab_addr));
    for (int i = 0; i < 12; i++) {
        uint32_t u;
        memcpy(&u, &r[i], 4);
        rp[i] = bswap32(u);
    }
#endif
}

extern "C" void hle_PSMTXInvXpose(CPU* c) {
    const uint32_t src_addr = c->r[3];
    const uint32_t dst_addr = c->r[4];
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(phys_ptr(src_addr));
    float m[9];
    auto rd = [&](int idx) -> float {
        uint32_t u = bswap32(sp[idx]);
        float f;
        memcpy(&f, &u, 4);
        return f;
    };
    m[0] = rd(0); m[1] = rd(1); m[2] = rd(2);
    m[3] = rd(4); m[4] = rd(5); m[5] = rd(6);
    m[6] = rd(8); m[7] = rd(9); m[8] = rd(10);

    const float c00 = m[4] * m[8] - m[5] * m[7];
    const float c01 = m[5] * m[6] - m[3] * m[8];
    const float c02 = m[3] * m[7] - m[4] * m[6];
    const float det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (det == 0.0f) {
        c->r[3] = 0;
        return;
    }
    const float inv = 1.0f / det;
    const float out[12] = {
        c00 * inv,
        c01 * inv,
        c02 * inv,
        0.0f,
        (m[2] * m[7] - m[1] * m[8]) * inv,
        (m[0] * m[8] - m[2] * m[6]) * inv,
        (m[1] * m[6] - m[0] * m[7]) * inv,
        0.0f,
        (m[1] * m[5] - m[2] * m[4]) * inv,
        (m[2] * m[3] - m[0] * m[5]) * inv,
        (m[0] * m[4] - m[1] * m[3]) * inv,
        0.0f,
    };
    uint32_t* dp = reinterpret_cast<uint32_t*>(phys_ptr(dst_addr));
    for (int i = 0; i < 12; i++) {
        uint32_t u;
        memcpy(&u, &out[i], 4);
        dp[i] = bswap32(u);
    }
    c->r[3] = 1;
}

extern "C" void hle_PSMTXMultVec(CPU* c) {
    const uint32_t* mp = reinterpret_cast<const uint32_t*>(phys_ptr(c->r[3]));
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(phys_ptr(c->r[4]));
    auto rd = [](const uint32_t* p, int i) -> float {
        uint32_t u = bswap32(p[i]);
        float f;
        memcpy(&f, &u, 4);
        return f;
    };
    const float sx = rd(sp, 0), sy = rd(sp, 1), sz = rd(sp, 2);
    const float ox = rd(mp, 0) * sx + rd(mp, 1) * sy + rd(mp, 2) * sz + rd(mp, 3);
    const float oy = rd(mp, 4) * sx + rd(mp, 5) * sy + rd(mp, 6) * sz + rd(mp, 7);
    const float oz = rd(mp, 8) * sx + rd(mp, 9) * sy + rd(mp, 10) * sz + rd(mp, 11);
    uint32_t* dp = reinterpret_cast<uint32_t*>(phys_ptr(c->r[5]));
    uint32_t ux, uy, uz;
    memcpy(&ux, &ox, 4); memcpy(&uy, &oy, 4); memcpy(&uz, &oz, 4);
    dp[0] = bswap32(ux); dp[1] = bswap32(uy); dp[2] = bswap32(uz);
}


extern "C" void hle_PSMTXMultVecSR(CPU* c) {
    const uint32_t* mp = reinterpret_cast<const uint32_t*>(phys_ptr(c->r[3]));
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(phys_ptr(c->r[4]));
    auto rd = [](const uint32_t* p, int i) -> float {
        uint32_t u = bswap32(p[i]);
        float f;
        memcpy(&f, &u, 4);
        return f;
    };
    const float sx = rd(sp, 0), sy = rd(sp, 1), sz = rd(sp, 2);
    const float ox = rd(mp, 0) * sx + rd(mp, 1) * sy + rd(mp, 2) * sz;
    const float oy = rd(mp, 4) * sx + rd(mp, 5) * sy + rd(mp, 6) * sz;
    const float oz = rd(mp, 8) * sx + rd(mp, 9) * sy + rd(mp, 10) * sz;
    uint32_t* dp = reinterpret_cast<uint32_t*>(phys_ptr(c->r[5]));
    uint32_t ux, uy, uz;
    memcpy(&ux, &ox, 4); memcpy(&uy, &oy, 4); memcpy(&uz, &oz, 4);
    dp[0] = bswap32(ux); dp[1] = bswap32(uy); dp[2] = bswap32(uz);
}

extern "C" void hle_PSVECNormalize(CPU* c) {
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(phys_ptr(c->r[3]));
    uint32_t ux = bswap32(sp[0]), uy = bswap32(sp[1]), uz = bswap32(sp[2]);
    float x, y, z;
    memcpy(&x, &ux, 4); memcpy(&y, &uy, 4); memcpy(&z, &uz, 4);
    const float inv = 1.0f / std::sqrt(x * x + y * y + z * z);
    x *= inv; y *= inv; z *= inv;
    uint32_t* dp = reinterpret_cast<uint32_t*>(phys_ptr(c->r[4]));
    memcpy(&ux, &x, 4); memcpy(&uy, &y, 4); memcpy(&uz, &z, 4);
    dp[0] = bswap32(ux); dp[1] = bswap32(uy); dp[2] = bswap32(uz);
}

// ---------------------------------------------------------------------------
// Dolphin GX
// ---------------------------------------------------------------------------

extern "C" void hle_GXLoadPosMtxImm(CPU* c) {
#ifdef __vita__
    pmtx_cache_invalidate();
#endif
    const uint32_t mtx = c->r[3];
    const uint32_t id = c->r[4];
    gp_emit_xf_block((id << 2) & 0xFFFFu, 12u, phys_ptr(mtx));
}

extern "C" void hle_GXLoadNrmMtxImm(CPU* c) {
#ifdef __vita__
    pmtx_cache_invalidate();
#endif
    const uint32_t mtx = c->r[3];
    const uint32_t id = c->r[4];
    const uint32_t addr = 0x400u + (uint32_t)((int32_t)id * 3);
    const uint8_t* p = phys_ptr(mtx);
    uint8_t buf[36];
    memcpy(buf + 0,  p + 0,  12);
    memcpy(buf + 12, p + 16, 12);
    memcpy(buf + 24, p + 32, 12);
    gp_emit_xf_block(addr, 9u, buf);
}

extern "C" void hle_GXLoadTexMtxImm(CPU* c) {
    const uint32_t mtx = c->r[3];
    const uint32_t id = c->r[4];
    const int32_t type = (int32_t)c->r[5];
    const uint32_t addr = (id >= 64u) ? ((id - 64u) * 4u + 0x500u) : (id * 4u);
    const uint32_t count = (type == 1) ? 8u : 12u;
    gp_emit_xf_block(addr, count, phys_ptr(mtx));
}

extern "C" void hle___GXSetMatrixIndex(CPU* c) {
    do_gx_set_matrix_index(c, (int32_t)c->r[3]);
}

extern "C" void hle_GXSetCurrentMtx(CPU* c) {
#ifdef __vita__
    pmtx_cache_invalidate();
#endif
    const uint32_t gx = gx_data_ptr(c);
    uint32_t v = (ram_r32(gx + 128) & 0xFFFFFFC0u) | (c->r[3] & 0x3Fu);
    ram_w32(gx + 128, v);
    do_gx_set_matrix_index(c, 0);
}

static inline void do_gx_set_tex_coord_gen2(CPU* c, uint32_t gx, uint32_t dst, int32_t func,
                                            uint32_t src, uint32_t mtx, uint32_t norm, uint32_t postmtx) {
    uint32_t row = 5u;
    uint32_t form = 0u;
    switch (src) {
    case 0: row = 0u; form = 1u; break;
    case 1: row = 1u; form = 1u; break;
    case 2: row = 3u; form = 1u; break;
    case 3: row = 4u; form = 1u; break;
    case 4: case 5: case 6: case 7: case 8: case 9: case 10: case 11:
        row = src + 1u; break;
    case 19: case 20:
        row = 2u; break;
    default: break;
    }

    uint32_t reg = 0u;
    if (func == 1) {
        reg = ((form << 2) & 0xFFFFF00Fu) | (row << 7);
    } else if (func == 0) {
        reg = (((form << 2) | 2u) & 0xFFFFF00Fu) | (row << 7);
    } else if (func >= 2 && func <= 9) {
        reg = (((form << 2) | 0x10u) & 0xFFFFF07Fu) | (row << 7);
        reg = (reg & 0xFFFF8FFFu) | ((src - 12u) << 12);
        reg = (reg & 0xFFFC7FFFu) | ((uint32_t)(func - 2) << 15);
    } else if (func == 10) {
        reg = ((form << 2) & 0xFFFFFF8Fu) | ((src == 19u) ? 0x20u : 0x30u);
        reg = (reg & 0xFFFFF07Fu) | 0x100u;
    }

    const uint32_t dual = ((postmtx - 64u) & 0xFFFFFEFFu) | ((norm & 0xFFu) << 8);
    gp_emit_xf1(0x1040u + dst, reg);
    gp_emit_xf1(0x1050u + dst, dual);

    if (dst < 4u) {
        const uint32_t sh = 6u * (dst + 1u);
        const uint32_t mask = 0x3Fu << sh;
        uint32_t v = (ram_r32(gx + 128) & ~mask) | ((mtx & 0x3Fu) << sh);
        ram_w32(gx + 128, v);
    } else if (dst < 8u) {
        const uint32_t sh = 6u * (dst - 4u);
        const uint32_t mask = 0x3Fu << sh;
        uint32_t v = (ram_r32(gx + 132) & ~mask) | ((mtx & 0x3Fu) << sh);
        ram_w32(gx + 132, v);
    }
    do_gx_set_matrix_index(c, (int32_t)(dst + 1u));
}

extern "C" void hle_GXSetTexCoordGen2(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_tex_coord_gen2(c, gx_data_ptr(c), c->r[3], (int32_t)c->r[4], c->r[5], c->r[6], c->r[7], c->r[8]);
}

extern "C" void hle_GXPixModeSync(CPU* c) {
    do_gx_pix_mode_sync(gx_data_ptr(c));
}

extern "C" void hle_GXSetTevColor(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t id = c->r[3];
    const uint32_t col = c->r[4];
    do_gx_set_tev_color(gx_data_ptr(c), id, ram_r8(col), ram_r8(col + 1), ram_r8(col + 2), ram_r8(col + 3));
}

extern "C" void hle_GXSetTevColorS10(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t id = c->r[3];
    const uint32_t col = c->r[4];
    const uint32_t r = (uint32_t)(int32_t)(int16_t)ram_r16(col) & 0x7FFu;
    const uint32_t g = (uint32_t)(int32_t)(int16_t)ram_r16(col + 2) & 0x7FFu;
    const uint32_t b = (uint32_t)(int32_t)(int16_t)ram_r16(col + 4) & 0x7FFu;
    const uint32_t a = (uint32_t)(int32_t)(int16_t)ram_r16(col + 6) & 0x7FFu;
    const uint32_t reg_ra = ((0xE0u + id * 2u) << 24) | (a << 12) | r;
    const uint32_t reg_bg = ((0xE1u + id * 2u) << 24) | (g << 12) | b;
    gp_emit_bp(reg_ra);
    gp_emit_bp(reg_bg);
    ram_w16(gx_data_ptr(c) + 2, 0);
}

extern "C" void hle_GXSetTevKColor(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t id = c->r[3];
    const uint32_t col = c->r[4];
    do_gx_set_tev_kcolor(gx_data_ptr(c), id, ram_r8(col), ram_r8(col + 1), ram_r8(col + 2), ram_r8(col + 3));
}

static inline uint32_t default_tex_region_cb(uint32_t gx, uint32_t obj) {
    const uint32_t fmt = ram_r32(obj + 20);
    if (fmt == 8u || fmt == 9u || fmt == 10u) {
        uint32_t n = ram_r32(gx + 716);
        ram_w32(gx + 716, n + 1u);
        return gx + 648u + ((n & 3u) << 4);
    } else {
        uint32_t n = ram_r32(gx + 712);
        ram_w32(gx + 712, n + 1u);
        return gx + 520u + ((n & 7u) << 4);
    }
}

static inline uint32_t default_tlut_region_cb(uint32_t gx, uint32_t tlut_name) {
    if (tlut_name >= 0x14u) return 0u;
    return gx + 720u + (tlut_name << 4);
}

static inline void do_gx_load_tex_obj_preloaded(CPU* c, uint32_t gx, uint32_t obj, uint32_t reg, uint32_t id) {
    static const uint8_t kTMode0[8]  = {0x80, 0x81, 0x82, 0x83, 0xA0, 0xA1, 0xA2, 0xA3};
    static const uint8_t kTMode1[8]  = {0x84, 0x85, 0x86, 0x87, 0xA4, 0xA5, 0xA6, 0xA7};
    static const uint8_t kTImage0[8] = {0x88, 0x89, 0x8A, 0x8B, 0xA8, 0xA9, 0xAA, 0xAB};
    static const uint8_t kTImage1[8] = {0x8C, 0x8D, 0x8E, 0x8F, 0xAC, 0xAD, 0xAE, 0xAF};
    static const uint8_t kTImage2[8] = {0x90, 0x91, 0x92, 0x93, 0xB0, 0xB1, 0xB2, 0xB3};
    static const uint8_t kTImage3[8] = {0x94, 0x95, 0x96, 0x97, 0xB4, 0xB5, 0xB6, 0xB7};
    static const uint8_t kTTlut[8]   = {0x98, 0x99, 0x9A, 0x9B, 0xB8, 0xB9, 0xBA, 0xBB};

    id &= 7u;
    const uint32_t m0 = (ram_r32(obj + 0)  & 0x00FFFFFFu) | ((uint32_t)kTMode0[id]  << 24);
    const uint32_t m1 = (ram_r32(obj + 4)  & 0x00FFFFFFu) | ((uint32_t)kTMode1[id]  << 24);
    const uint32_t i0 = (ram_r32(obj + 8)  & 0x00FFFFFFu) | ((uint32_t)kTImage0[id] << 24);
    const uint32_t i1 = (ram_r32(reg + 0)  & 0x00FFFFFFu) | ((uint32_t)kTImage1[id] << 24);
    const uint32_t i2 = (ram_r32(reg + 4)  & 0x00FFFFFFu) | ((uint32_t)kTImage2[id] << 24);
    const uint32_t i3 = (ram_r32(obj + 12) & 0x00FFFFFFu) | ((uint32_t)kTImage3[id] << 24);

    ram_w32(obj + 0,  m0);
    ram_w32(obj + 4,  m1);
    ram_w32(obj + 8,  i0);
    ram_w32(reg + 0,  i1);
    ram_w32(reg + 4,  i2);
    ram_w32(obj + 12, i3);

    gp_emit_bp(m0);
    gp_emit_bp(m1);
    gp_emit_bp(i0);
#ifdef __vita__
    if (__builtin_expect(!(g_vita_direct_ok != 0u && g_gp_len == 0u), 0)) {
        gp_emit_bp(i1);
        gp_emit_bp(i2);
    }
#else
    gp_emit_bp(i1);
    gp_emit_bp(i2);
#endif
    gp_emit_bp(i3);

    if ((ram_r8(obj + 31) & 2u) == 0) {
        const uint32_t cb = ram_r32(gx + 1044);
        const uint32_t tname = ram_r32(obj + 24);
        uint32_t tlut_reg;
        if (cb == 0x800DE8A8u) {
            tlut_reg = default_tlut_region_cb(gx, tname);
        } else {
            c->r[3] = tname;
            call_indirect(c, cb);
            tlut_reg = c->r[3];
        }
        const uint32_t tl = (ram_r32(tlut_reg + 4) & 0x00FFFFFFu) | ((uint32_t)kTTlut[id] << 24);
        ram_w32(tlut_reg + 4, tl);
        gp_emit_bp(tl);
    }

    ram_w32(gx + 1116 + id * 4u, i0);
    ram_w32(gx + 1148 + id * 4u, m0);
    ram_w32(gx + 1268, ram_r32(gx + 1268) | 1u);
    ram_w16(gx + 2, 0);
}

extern "C" void hle___GXDefaultTexRegionCallback(CPU* c) {
    c->r[3] = default_tex_region_cb(gx_data_ptr(c), c->r[3]);
}

extern "C" void hle___GXDefaultTlutRegionCallback(CPU* c) {
    c->r[3] = default_tlut_region_cb(gx_data_ptr(c), c->r[3]);
}

extern "C" void hle_GXLoadTexObjPreLoaded(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_load_tex_obj_preloaded(c, gx_data_ptr(c), c->r[3], c->r[4], c->r[5]);
}

extern "C" void hle_GXLoadTexObj(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t obj = c->r[3];
    const uint32_t id  = c->r[4];
    const uint32_t gx  = gx_data_ptr(c);
    const uint32_t cb  = ram_r32(gx + 1040);
    uint32_t reg;
    if (cb == 0x800DE82Cu) {
        reg = default_tex_region_cb(gx, obj);
    } else {
        c->r[3] = obj;
        c->r[4] = id;
        call_indirect(c, cb);
        reg = c->r[3];
    }
    do_gx_load_tex_obj_preloaded(c, gx, obj, reg, id);
}

extern "C" void hle___GXSetVtxAttrXF(CPU* c) {
    do_gx_set_vtx_attr_xf(gx_data_ptr(c));
}

static inline void do_gx_set_vtx_desc(uint32_t gx, uint32_t attr, uint32_t type) {
    if (attr <= 8u) {
        const uint32_t m = 1u << attr;
        ram_w32(gx + 20u, (ram_r32(gx + 20u) & ~m) | ((type & 1u) << attr));
    } else if (attr == 9u) {
        ram_w32(gx + 20u, (ram_r32(gx + 20u) & 0xFFFFF9FFu) | ((type & 3u) << 9));
    } else if (attr == 10u) {
        if (type != 0u) {
            ram_w8(gx + 1052u, 1);
            ram_w8(gx + 1053u, 0);
            ram_w32(gx + 1048u, type);
        } else {
            ram_w8(gx + 1052u, 0);
        }
    } else if (attr == 25u) {
        if (type != 0u) {
            ram_w8(gx + 1053u, 1);
            ram_w8(gx + 1052u, 0);
            ram_w32(gx + 1048u, type);
        } else {
            ram_w8(gx + 1053u, 0);
        }
    } else if (attr == 11u) {
        ram_w32(gx + 20u, (ram_r32(gx + 20u) & 0xFFFF9FFFu) | ((type & 3u) << 13));
    } else if (attr == 12u) {
        ram_w32(gx + 20u, (ram_r32(gx + 20u) & 0xFFFE7FFFu) | ((type & 3u) << 15));
    } else if (attr >= 13u && attr <= 20u) {
        const uint32_t sh = (attr - 13u) * 2u;
        ram_w32(gx + 24u, (ram_r32(gx + 24u) & ~(3u << sh)) | ((type & 3u) << sh));
    }
    if (ram_r8(gx + 1052u) != 0u || ram_r8(gx + 1053u) != 0u) {
        const uint32_t nt = ram_r32(gx + 1048u);
        ram_w32(gx + 20u, (ram_r32(gx + 20u) & 0xFFFFE7FFu) | ((nt & 3u) << 11));
    } else {
        ram_w32(gx + 20u, ram_r32(gx + 20u) & 0xFFFFE7FFu);
    }
    ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 8u);
}

extern "C" void hle_GXSetVtxDesc(CPU* c) {
    do_gx_set_vtx_desc(gx_data_ptr(c), c->r[3], c->r[4]);
}

extern "C" void hle___GXSetVCD(CPU* c) {
    do_gx_set_vcd(gx_data_ptr(c));
}

extern "C" void hle___GXCalculateVLim(CPU* c) {
    do_gx_calc_vlim(c, gx_data_ptr(c));
}

static inline void do_gx_clear_vtx_desc(uint32_t gx) {
    ram_w32(gx + 20, 0x200u);
    ram_w32(gx + 24, 0u);
    ram_w8(gx + 1052, 0);
    ram_w8(gx + 1053, 0);
    ram_w32(gx + 1268, ram_r32(gx + 1268) | 8u);
}

extern "C" void hle_GXClearVtxDesc(CPU* c) {
    do_gx_clear_vtx_desc(gx_data_ptr(c));
}

static inline void do_gx_set_vtx_attr_fmt(uint32_t gx, uint32_t vfmt, uint32_t attr,
                                          uint32_t cnt, uint32_t type, uint32_t frac) {
    const uint32_t va = gx + 28u + (vfmt << 2);
    const uint32_t vb = gx + 60u + (vfmt << 2);
    const uint32_t vc = gx + 92u + (vfmt << 2);
    switch (attr) {
    case 9u: { // POS
        uint32_t v = ram_r32(va);
        v = (v & 0xFFFFFE00u) | (cnt & 1u) | ((type & 7u) << 1) | ((frac & 0x1Fu) << 4);
        ram_w32(va, v);
        break;
    }
    case 10u:
    case 25u: { // NRM / NBT
        uint32_t v = ram_r32(va);
        v = (v & 0x7FFFE1FFu) | ((type & 7u) << 10);
        if (cnt == 2u) v |= 0x80000200u;
        else           v |= ((cnt & 1u) << 9);
        ram_w32(va, v);
        break;
    }
    case 11u: { // CLR0
        uint32_t v = ram_r32(va);
        v = (v & 0xFFFE1FFFu) | ((cnt & 1u) << 13) | ((type & 7u) << 14);
        ram_w32(va, v);
        break;
    }
    case 12u: { // CLR1
        uint32_t v = ram_r32(va);
        v = (v & 0xFFE1FFFFu) | ((cnt & 1u) << 17) | ((type & 7u) << 18);
        ram_w32(va, v);
        break;
    }
    case 13u: { // TEX0
        uint32_t v = ram_r32(va);
        v = (v & 0xC01FFFFFu) | ((cnt & 1u) << 21) | ((type & 7u) << 22) | ((frac & 0x1Fu) << 25);
        ram_w32(va, v);
        break;
    }
    case 14u: { // TEX1
        uint32_t v = ram_r32(vb);
        v = (v & 0xFFFFFE00u) | (cnt & 1u) | ((type & 7u) << 1) | ((frac & 0x1Fu) << 4);
        ram_w32(vb, v);
        break;
    }
    case 15u: { // TEX2
        uint32_t v = ram_r32(vb);
        v = (v & 0xFFFC01FFu) | ((cnt & 1u) << 9) | ((type & 7u) << 10) | ((frac & 0x1Fu) << 13);
        ram_w32(vb, v);
        break;
    }
    case 16u: { // TEX3
        uint32_t v = ram_r32(vb);
        v = (v & 0xF803FFFFu) | ((cnt & 1u) << 18) | ((type & 7u) << 19) | ((frac & 0x1Fu) << 22);
        ram_w32(vb, v);
        break;
    }
    case 17u: { // TEX4
        uint32_t v = ram_r32(vb);
        v = (v & 0x87FFFFFFu) | ((cnt & 1u) << 27) | ((type & 7u) << 28);
        ram_w32(vb, v);
        ram_w32(vc, (ram_r32(vc) & 0xFFFFFFE0u) | (frac & 0x1Fu));
        break;
    }
    case 18u: { // TEX5
        uint32_t v = ram_r32(vc);
        v = (v & 0xFFFFC01Fu) | ((cnt & 1u) << 5) | ((type & 7u) << 6) | ((frac & 0x1Fu) << 9);
        ram_w32(vc, v);
        break;
    }
    case 19u: { // TEX6
        uint32_t v = ram_r32(vc);
        v = (v & 0xFF803FFFu) | ((cnt & 1u) << 14) | ((type & 7u) << 15) | ((frac & 0x1Fu) << 18);
        ram_w32(vc, v);
        break;
    }
    case 20u: { // TEX7
        uint32_t v = ram_r32(vc);
        v = (v & 0x007FFFFFu) | ((cnt & 1u) << 23) | ((type & 7u) << 24) | ((frac & 0x1Fu) << 27);
        ram_w32(vc, v);
        break;
    }
    default: break;
    }
    ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 0x10u);
    ram_w8(gx + 1267u, (uint8_t)(ram_r8(gx + 1267u) | (1u << (vfmt & 7u))));
}

extern "C" void hle_GXSetVtxAttrFmt(CPU* c) {
    do_gx_set_vtx_attr_fmt(gx_data_ptr(c), c->r[3], c->r[4], c->r[5], c->r[6], c->r[7]);
}

extern "C" void hle___GXSetVAT(CPU* c) {
    do_gx_set_vat(gx_data_ptr(c));
}

static inline void do_gx_set_array(uint32_t gx, uint32_t attr, uint32_t base_addr, uint32_t stride_val) {
    if (attr == 25u) attr = 10u;
    const uint32_t idx = attr - 9u;
    const uint32_t base = base_addr & 0x3FFFFFFFu;
    const uint32_t stride = stride_val & 0xFFu;
    gp_emit_cp((uint8_t)(0xA0u | idx), base);
    const int32_t sub = (int32_t)(idx - 12u);
    if (sub >= 0 && sub < 4) {
        ram_w32(gx + 136u + (uint32_t)sub * 4u, base);
    }
    gp_emit_cp((uint8_t)(0xB0u | idx), stride);
    if (sub >= 0 && sub < 4) {
        ram_w32(gx + 152u + (uint32_t)sub * 4u, stride);
    }
}

extern "C" void hle_GXSetArray(CPU* c) {
    do_gx_set_array(gx_data_ptr(c), c->r[3], c->r[4], c->r[5]);
}

extern "C" void hle_GXInvalidateVtxCache(CPU* c) {
    (void)c;
#ifdef __vita__
    // 0x48 is a 1-byte no-op in gx::process(); skipping it when direct-emit is active
    // prevents polluting g_gp_buf with 1 byte and breaking direct-emit alignment.
    if (__builtin_expect(g_vita_direct_ok != 0u && g_gp_len == 0u, 1)) return;
#endif
    const uint32_t gl = g_gp_len;
    if (__builtin_expect(gl < 31u, 1)) {
        g_gp_buf[gl] = 0x48;
        g_gp_len = gl + 1u;
        return;
    }
    const uint8_t b = 0x48;
    gp_emit_bytes(&b, 1u);
}

extern "C" void hle_GXSetNumTexGens(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t gx = gx_data_ptr(c);
    const uint32_t n = c->r[3] & 0xFFu;
    ram_w32(gx + 516, (ram_r32(gx + 516) & 0xFFFFFFF0u) | n);
    gp_emit_xf1(0x103Fu, n);
    ram_w32(gx + 1268, ram_r32(gx + 1268) | 4u);
}

extern "C" void hle_GXSetTevKColorSel(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t stage = c->r[3];
    const uint32_t sel = c->r[4];
    const uint32_t gx = gx_data_ptr(c);
    const uint32_t addr = gx + 432u + ((uint32_t)((int32_t)stage >> 1) << 2);
    uint32_t v = ram_r32(addr);
    if (stage & 1u) v = (v & 0xFFF83FFFu) | ((sel & 0x1Fu) << 14);
    else            v = (v & 0xFFFFFE0Fu) | ((sel & 0x1Fu) << 4);
    ram_w32(addr, v);
    gp_emit_bp(v);
    ram_w16(gx + 2, 0);
}

extern "C" void hle_GXSetTevKAlphaSel(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t stage = c->r[3];
    const uint32_t sel = c->r[4];
    const uint32_t gx = gx_data_ptr(c);
    const uint32_t addr = gx + 432u + ((uint32_t)((int32_t)stage >> 1) << 2);
    uint32_t v = ram_r32(addr);
    if (stage & 1u) v = (v & 0xFF07FFFFu) | ((sel & 0x1Fu) << 19);
    else            v = (v & 0xFFFFC1FFu) | ((sel & 0x1Fu) << 9);
    ram_w32(addr, v);
    gp_emit_bp(v);
    ram_w16(gx + 2, 0);
}

extern "C" void hle_GXSetNumTevStages(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t gx = gx_data_ptr(c);
    const uint32_t n = (c->r[3] & 0xFFu) - 1u;
    ram_w32(gx + 516, (ram_r32(gx + 516) & 0xFFFFC3FFu) | ((n & 0xFu) << 10));
    ram_w32(gx + 1268, ram_r32(gx + 1268) | 4u);
}

static inline void do_gx_set_dirty_state(CPU* c, uint32_t gx) {
    const uint32_t ds = ram_r32(gx + 1268);
    if (!ds) return;
    if (ds & 0x01u) do_gx_set_su_tex_regs(gx);
    if (ds & 0x02u) do_gx_update_bp_mask(gx);
    if (ds & 0x04u) do_gx_set_gen_mode(gx);
    if (ds & 0x08u) do_gx_set_vcd(gx);
    if (ds & 0x10u) do_gx_set_vat(gx);
    if (ds & 0x18u) do_gx_calc_vlim(c, gx);
    ram_w32(gx + 1268, 0u);
}

extern "C" void hle___GXSetDirtyState(CPU* c) {
    do_gx_set_dirty_state(c, gx_data_ptr(c));
}

extern "C" void hle___GXSetGenMode(CPU* c) {
    do_gx_set_gen_mode(gx_data_ptr(c));
}

extern "C" void hle___GXUpdateBPMask(CPU* c) {
    do_gx_update_bp_mask(gx_data_ptr(c));
}

static inline void do_hsd_state_invalidate_color_channel(uint32_t r13) {
    memcpy(g_mem + 0x002A88E0u, g_mem + 0x002A89E0u, 0xC0u);
    ram_w32(r13 + (uint32_t)-21864, 1u);
    ram_w32(r13 + (uint32_t)-21860, 1u);
    ram_w32(r13 + (uint32_t)-21872, 1u);
    ram_w32(r13 + (uint32_t)-21868, 1u);
    ram_w32(r13 + (uint32_t)-21876, 0xFFFFFFFFu);
}

extern "C" void hle_HSD_StateInvalidate(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
    g_hsd_state_dirty = false;
#endif
    const uint32_t r13 = c->r[13];
    const uint32_t mask = c->r[3];
    if (mask & 0x01u) fn_800EA504(c);
    if (mask & 0x02u) fn_800EA520(c);
    if (mask & 0x04u) do_hsd_state_invalidate_color_channel(r13);
    if (mask & 0x08u) ram_w32(r13 + (uint32_t)-21856, 0u);
    if (mask & 0x10u) {
        const uint32_t base = 0x802A88B0u;
        ram_w32(base + 8,  0u);
        ram_w32(base + 20, 0u);
        ram_w32(base + 32, 0u);
        ram_w32(base + 44, 0u);
    }
    if (mask & 0x20u) {
        ram_w32(r13 + (uint32_t)-21880, 0u);
    }
    if (mask & 0x40u) fn_800EA540(c);
}

extern "C" void hle___GXSendFlushPrim(CPU* c) {
    const uint32_t gx = gx_data_ptr(c);
    const uint16_t vcnt = ram_r16(gx + 4);
    const uint16_t vsz  = ram_r16(gx + 6);
    uint8_t hdr[3] = {0x98, (uint8_t)(vcnt >> 8), (uint8_t)vcnt};
    gp_emit_bytes(hdr, 3u);
    const uint32_t nbytes = (uint32_t)vcnt * (uint32_t)vsz;
    if (nbytes > 0) {
        const uint32_t nwords = (nbytes + 3u) >> 2;
        gp_emit_zeros(nwords * 4u);
    }
    ram_w16(gx + 2, 1);
}

extern "C" void hle_GXBegin(CPU* c) {
    const uint32_t type   = c->r[3] & 0xFFu;
    const uint32_t vtxfmt = c->r[4] & 7u;
    const uint32_t nverts = c->r[5] & 0xFFFFu;
    const uint32_t gx     = gx_data_ptr(c);
    if (__builtin_expect(ram_r32(gx + 1268u) != 0u, 0)) {
        do_gx_set_dirty_state(c, gx);
    }
    if (__builtin_expect(ram_r32(gx) == 0u, 0)) {
#ifdef __vita__
        ram_w16(gx + 2u, 1u);
#else
        hle___GXSendFlushPrim(c);
#endif
    }
#ifdef __vita__
    if (__builtin_expect(nverts > 0u, 1)) {
        bool ok = (g_vita_dir_ptr != nullptr && g_gp_len == 0u);
        if (__builtin_expect(!ok, 0)) ok = gp_dir_reserve(3u);
        if (__builtin_expect(ok, 1)) {
            const uint32_t vsz = gx::skim_vertex_size_for_vat((int)vtxfmt);
            const uint32_t vbytes = nverts * vsz;
            const uint32_t total = 3u + vbytes;
            if (__builtin_expect(vsz > 0u && total <= 65536u, 1)) {
                if (__builtin_expect(g_vita_dir_ptr + total > g_vita_dir_end, 0)) {
                    ok = gp_dir_reserve(total);
                }
                if (__builtin_expect(ok && g_vita_dir_ptr != nullptr && g_gp_len == 0u &&
                                     g_vita_dir_ptr + total <= g_vita_dir_end, 1)) {
                    uint8_t* p = g_vita_dir_ptr;
                    p[0] = (uint8_t)(type | vtxfmt);
                    p[1] = (uint8_t)(nverts >> 8);
                    p[2] = (uint8_t)nverts;
                    g_vita_dir_ptr = p + 3u;
                    g_vita_vtx_rem = vbytes;
                    return;
                }
            }
        }
    }
#endif
    uint8_t hdr[3] = {(uint8_t)(type | vtxfmt), (uint8_t)(nverts >> 8), (uint8_t)nverts};
    gp_emit_bytes(hdr, 3u);
}

static inline void do_gx_call_display_list(CPU* c, uint32_t gx, uint32_t list, uint32_t nbytes) {
    g_vita_dl_calls++;
    if (ram_r32(gx + 1268) != 0) {
        do_gx_set_dirty_state(c, gx);
    }
    if (ram_r32(gx) == 0) {
#ifdef __vita__
        // __GXSendFlushPrim only emits a dummy zero-vertex/all-zero tristrip for a real
        // Flipper hardware erratum; skipping it avoids 835 gp_flush32/cp_feed stalls per frame.
        ram_w16(gx + 2, 1);
#else
        hle___GXSendFlushPrim(c);
#endif
    }
#ifdef __vita__
    if (__builtin_expect(g_vita_dir_ptr != nullptr && g_gp_len == 0u && g_vita_direct_ok != 0u &&
                         g_vita_dir_ptr + 9u <= g_vita_dir_end && nbytes >= 16u && nbytes <= 0x200000u, 1)) {
        const uint32_t phys = list & 0x03FFFFFFu;
        const uint32_t vfmt = raw32(gx + 20u) ^ (raw32(gx + 24u) * 0x9E3779B1u) ^
                              raw32(gx + 28u) ^ (raw32(gx + 60u) * 0x85EBCA6Bu) ^ raw32(gx + 92u);
        const uint32_t slot = (((phys >> 5) ^ (nbytes >> 2)) * 2654435761u) >> 21;
        HleDlPure& he = g_hle_dl_pure[slot];
        if (__builtin_expect(he.phys == phys && he.size == nbytes && he.vfmt == vfmt, 1)) {
            const uint32_t cur_fr = g_dctx.valid ? g_dctx.cur_frame : gx_frames_submitted();
            bool stamp_ok = true;
            if (__builtin_expect((((phys >> 5) + cur_fr) & 15u) == 0u, 0)) {
                const uint8_t* dp = phys_ptr(phys);
                uint32_t s0, s1, s2;
                memcpy(&s0, dp, 4);
                memcpy(&s1, dp + (nbytes >> 1), 4);
                memcpy(&s2, dp + nbytes - 4u, 4);
                stamp_ok = (he.s0 == s0 && he.s1 == s1 && he.s2 == s2);
            }
            if (__builtin_expect(stamp_ok, 1)) {
                uint8_t* dst = g_vita_dir_ptr;
                const uint32_t be_list = bswap32(list);
                const uint32_t be_size = bswap32(nbytes);
                dst[0] = 0x40u;
                memcpy(dst + 1, &be_list, 4);
                memcpy(dst + 5, &be_size, 4);
                g_vita_dir_ptr = dst + 9u;
                if (__builtin_expect(jp_on(), 0)) g_jp.n_dl_inline++;
                return;
            }
        }
        const uint8_t* dp = phys_ptr(phys);
        uint32_t s0, s1, s2;
        memcpy(&s0, dp, 4);
        memcpy(&s1, dp + (nbytes >> 1), 4);
        memcpy(&s2, dp + nbytes - 4u, 4);
        if (__builtin_expect(gp_try_direct_call_dl(list, nbytes), 1)) {
            if (g_vita_direct_ok != 0u && g_vita_dir_ptr != nullptr) {
                he.phys = phys; he.size = nbytes; he.vfmt = vfmt;
                he.s0 = s0; he.s1 = s1; he.s2 = s2;
            }
            return;
        }
    } else if (__builtin_expect(gp_try_direct_call_dl(list, nbytes), 1)) {
        return;
    }
#endif
    const uint32_t be_list = bswap32(list);
    const uint32_t be_size = bswap32(nbytes);
    const uint32_t gl = g_gp_len;
    if (__builtin_expect(gl <= 22u, 1)) {
        g_gp_buf[gl] = 0x40;
        memcpy(g_gp_buf + gl + 1, &be_list, 4);
        memcpy(g_gp_buf + gl + 5, &be_size, 4);
        g_gp_len = gl + 9u;
        return;
    }
    uint8_t cmd[9];
    cmd[0] = 0x40;
    memcpy(cmd + 1, &be_list, 4);
    memcpy(cmd + 5, &be_size, 4);
    gp_emit_bytes(cmd, 9u);
}

extern "C" void hle_GXCallDisplayList(CPU* c) {
    do_gx_call_display_list(c, gx_data_ptr(c), c->r[3], c->r[4]);
}

// ---------------------------------------------------------------------------
// HAL sysdolphin (HSD) TEV
// ---------------------------------------------------------------------------

static inline uint8_t tevreg_dirty_mask(uint32_t node) {
    uint8_t d = 0u;
    uint32_t guard = 0u;
    while (node != 0u && guard++ < 16u) {
        const uint8_t reg_idx = ram_r8(node + 14u);
        if (reg_idx < 8u) d |= (uint8_t)(1u << reg_idx);
        node = ram_r32(node + 4u);
    }
    return d;
}

static inline uint32_t do_hsd_state_set_tev_reg(CPU* c, uint32_t node) {
    if (node == 0u) return 0u;
    uint8_t colors[8][4] = {};
    uint32_t dirty = 0;

    while (node != 0u) {
        if (__builtin_expect(ram_r32(node) != 4u, 0)) {
            c->r[3] = c->r[13] + (uint32_t)-24160;
            c->r[4] = 0x586u;
            c->r[5] = 0x802AAA2Cu;
            fn_801125DC(c);
        }
        const uint8_t reg_idx = ram_r8(node + 14);
        if (reg_idx < 8u) {
            dirty |= (1u << reg_idx);
            const uint8_t is_rgb = ram_r8(node + 12);
            const uint8_t dtype  = ram_r8(node + 13);
            const uint32_t data  = ram_r32(node + 8);
            if (is_rgb == 1u) {
                if (dtype == 0u) {
                    colors[reg_idx][0] = ram_r8(data + 0);
                    colors[reg_idx][1] = ram_r8(data + 1);
                    colors[reg_idx][2] = ram_r8(data + 2);
                } else if (dtype == 2u) {
                    uint32_t v0 = ram_r32(data + 0);
                    uint32_t v1 = ram_r32(data + 4);
                    uint32_t v2 = ram_r32(data + 8);
                    colors[reg_idx][0] = (v0 < 256u) ? (uint8_t)v0 : 255u;
                    colors[reg_idx][1] = (v1 < 256u) ? (uint8_t)v1 : 255u;
                    colors[reg_idx][2] = (v2 < 256u) ? (uint8_t)v2 : 255u;
                } else if (dtype == 1u) {
                    colors[reg_idx][0] = clamp_u8((int32_t)ram_r16(data + 0));
                    colors[reg_idx][1] = clamp_u8((int32_t)ram_r16(data + 2));
                    colors[reg_idx][2] = clamp_u8((int32_t)ram_r16(data + 4));
                } else if (dtype == 3u) {
                    colors[reg_idx][0] = clamp_u8((int32_t)(rd_f32(data + 0) * 255.0f));
                    colors[reg_idx][1] = clamp_u8((int32_t)(rd_f32(data + 4) * 255.0f));
                    colors[reg_idx][2] = clamp_u8((int32_t)(rd_f32(data + 8) * 255.0f));
                } else {
                    colors[reg_idx][0] = clamp_u8((int32_t)(rd_f64(data + 0)  * 255.0));
                    colors[reg_idx][1] = clamp_u8((int32_t)(rd_f64(data + 8)  * 255.0));
                    colors[reg_idx][2] = clamp_u8((int32_t)(rd_f64(data + 16) * 255.0));
                }
            } else {
                uint8_t val = 0;
                if (dtype == 0u)      val = ram_r8(data);
                else if (dtype == 1u) val = clamp_u8((int32_t)ram_r16(data));
                else if (dtype == 2u) val = clamp_u8((int32_t)ram_r32(data));
                else if (dtype == 3u) val = clamp_u8((int32_t)(rd_f32(data) * 255.0f));
                else                  val = clamp_u8((int32_t)(rd_f64(data) * 255.0));

                const uint8_t comp = ram_r8(node + 15);
                if (reg_idx < 4u) {
                    colors[reg_idx][comp < 3u ? comp : 3u] = val;
                } else if (comp == 3u) {
                    colors[reg_idx][3] = val;
                } else {
                    colors[reg_idx][0] = val;
                    colors[reg_idx][1] = val;
                    colors[reg_idx][2] = val;
                }
            }
        }
        node = ram_r32(node + 4);
    }

    if (dirty != 0) {
        const uint32_t gx = gx_data_ptr(c);
#ifdef __vita__
        const bool fast_dir = (g_vita_direct_ok != 0u && g_gp_len == 0u);
        if (fast_dir) {
            // Emit directly through gp_emit_bp -> vita_bp_check_dedup (unified g_tev_kon_shadow /
            // g_tev_col_shadow). Never keep a separate s_tr_col shadow here: g_mobj_cache Case B
            // replays and s10 writes update the unified BP shadow, so a separate shadow goes stale
            // and drops dynamic TEV KColor updates (e.g. Professor Oak's tobj->blending fade-in!).
            for (uint32_t i = 0; i < 4u; i++) {
                if (dirty & (1u << i)) {
                    do_gx_set_tev_kcolor(gx, i, colors[i][0], colors[i][1], colors[i][2], colors[i][3]);
                }
            }
            for (uint32_t i = 4u; i < 7u; i++) {
                if (dirty & (1u << i)) {
                    do_gx_set_tev_color(gx, i - 3u, colors[i][0], colors[i][1], colors[i][2], colors[i][3]);
                }
            }
            const uint32_t base = 0x802A88B0u;
            if (ram_r32(base + 8)  != 0u) ram_w32(base + 8,  0u);
            if (ram_r32(base + 20) != 0u) ram_w32(base + 20, 0u);
            if (ram_r32(base + 32) != 0u) ram_w32(base + 32, 0u);
            if (ram_r32(base + 44) != 0u) ram_w32(base + 44, 0u);
            return dirty;
        }
#endif
        do_gx_pix_mode_sync(gx);
        for (uint32_t i = 0; i < 4u; i++) {
            if (dirty & (1u << i)) {
                do_gx_set_tev_kcolor(gx, i, colors[i][0], colors[i][1], colors[i][2], colors[i][3]);
            }
        }
        for (uint32_t i = 4u; i < 7u; i++) {
            if (dirty & (1u << i)) {
                do_gx_set_tev_color(gx, i - 3u, colors[i][0], colors[i][1], colors[i][2], colors[i][3]);
            }
        }
        // Inline HSD_StateInvalidate(0x10)
        const uint32_t base = 0x802A88B0u;
        ram_w32(base + 8,  0u);
        ram_w32(base + 20, 0u);
        ram_w32(base + 32, 0u);
        ram_w32(base + 44, 0u);
        do_gx_pix_mode_sync(gx);
    }
    return dirty;
}

extern "C" void hle_HSD_StateSetTevReg(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_tev_reg(c, c->r[3]);
}

extern "C" void hle___GXSetSUTexSize(CPU* c) {
    do_gx_set_su_tex_size(gx_data_ptr(c), c->r[3], c->r[4]);
}

extern "C" void hle___GXSetSUTexRegs(CPU* c) {
    do_gx_set_su_tex_regs(gx_data_ptr(c));
}

extern "C" void hle_GXSetTevOp(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_tev_op(gx_data_ptr(c), c->r[3], c->r[4]);
}

extern "C" void hle_GXSetTevColorIn(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_tev_color_in(gx_data_ptr(c), c->r[3], c->r[4], c->r[5], c->r[6], c->r[7]);
}

extern "C" void hle_GXSetTevAlphaIn(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_tev_alpha_in(gx_data_ptr(c), c->r[3], c->r[4], c->r[5], c->r[6], c->r[7]);
}

extern "C" void hle_GXSetTevColorOp(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_tev_color_op(gx_data_ptr(c), c->r[3], c->r[4], c->r[5], c->r[6], c->r[7], c->r[8]);
}

extern "C" void hle_GXSetTevAlphaOp(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_tev_alpha_op(gx_data_ptr(c), c->r[3], c->r[4], c->r[5], c->r[6], c->r[7], c->r[8]);
}

extern "C" void hle_GXSetTevSwapMode(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_tev_swap_mode(gx_data_ptr(c), c->r[3], c->r[4], c->r[5]);
}

extern "C" void hle_GXSetTevSwapModeTable(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t gx = gx_data_ptr(c);
    const uint32_t a0 = gx + 432u + (c->r[3] << 3);
    const uint32_t a1 = a0 + 4u;
    const uint32_t w0 = (ram_r32(a0) & 0xFFFFFFF0u) | (c->r[4] & 3u) | ((c->r[5] & 3u) << 2);
    ram_w32(a0, w0);
    gp_emit_bp(w0);
    const uint32_t w1 = (ram_r32(a1) & 0xFFFFFFF0u) | (c->r[6] & 3u) | ((c->r[7] & 3u) << 2);
    ram_w32(a1, w1);
    gp_emit_bp(w1);
    ram_w16(gx + 2, 0);
}

extern "C" void hle_GXSetTevOrder(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_tev_order(gx_data_ptr(c), c->r[3], c->r[4], c->r[5], c->r[6]);
}

extern "C" void hle_HSD_StateSetTevStage(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_tev_stage(gx_data_ptr(c), c->r[3]);
}

static inline void do_hsd_state_set_tev(CPU* c, uint32_t tev, uint32_t reg_list) {
    g_vita_tev_calls++;
    if (reg_list != 0u) {
#ifdef __vita__
        // Never bake dynamic tevreg values (e.g. animated tobj->blending pointers) into MObj cache
        // bp_ck streams: both Case A and Case B replay invoke do_hsd_state_set_tev_reg live.
        MObjRecord* const saved_rec = g_mobj_rec;
        g_mobj_rec = nullptr;
        do_hsd_state_set_tev_reg(c, reg_list);
        g_mobj_rec = saved_rec;
#else
        do_hsd_state_set_tev_reg(c, reg_list);
#endif
    }
    const uint32_t gx = gx_data_ptr(c);
    const uint32_t stage_cnt_addr = c->r[13] + (uint32_t)-21856;
    while (tev != 0u) {
        g_vita_tev_stages++;
        const uint32_t tobj = ram_r32(tev + 116u);
        if (tobj != 0u) {
            ram_w32(tev + 16u, ram_r32(tobj + 12u));
            ram_w32(tev + 12u, ram_r32(tobj + 164u));
        }
        uint32_t idx = ram_r32(stage_cnt_addr);
        ram_w32(stage_cnt_addr, idx + 1u);
        if (__builtin_expect(idx > 15u, 0)) {
            c->r[3] = c->r[13] + (uint32_t)-24752;
            c->r[4] = 0x307u;
            c->r[5] = c->r[13] + (uint32_t)-24744;
            fn_801125DC(c);
        }
        do_hsd_state_set_tev_stage(gx, tev);
        tev = ram_r32(tev);
    }
}

extern "C" void hle_HSD_StateSetTev(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_tev(c, c->r[3], c->r[4]);
}

extern "C" void hle_libm_cos(CPU* c) {
    c->f[1].d = std::cos(c->f[1].d);
}

extern "C" void hle_libm_sin(CPU* c) {
    c->f[1].d = std::sin(c->f[1].d);
}

extern "C" void hle_libm_tan(CPU* c) {
    c->f[1].d = std::tan(c->f[1].d);
}

// ---------------------------------------------------------------------------
// Phase 2 Batch 5 & Batch 6 HLE: Dolphin GX + HAL sysdolphin (HSD) pipeline
// ---------------------------------------------------------------------------

static inline void do_gx_set_cull_mode(uint32_t gx, uint32_t mode) {
    uint32_t hw = mode;
    if (mode == 1u) hw = 2u;
    else if (mode == 2u) hw = 1u;
    ram_w32(gx + 516u, (ram_r32(gx + 516u) & 0xFFFF3FFFu) | ((hw & 3u) << 14));
    ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 4u);
}

extern "C" void hle_GXSetCullMode(CPU* c) {
    do_gx_set_cull_mode(gx_data_ptr(c), c->r[3]);
}

static inline void do_hsd_state_set_cull_mode(CPU* c, uint32_t mode) {
    const uint32_t cache_addr = c->r[13] + (uint32_t)-21900;
    if (ram_r32(cache_addr) != mode) {
        do_gx_set_cull_mode(gx_data_ptr(c), mode);
        ram_w32(cache_addr, mode);
    }
}

extern "C" void hle_HSD_StateSetCullMode(CPU* c) {
    do_hsd_state_set_cull_mode(c, c->r[3]);
}

static inline void do_gx_set_chan_amb_color(uint32_t gx, int32_t chan, uint32_t rgba) {
    uint32_t idx, val;
    switch (chan) {
    case 0: idx = 0; val = (rgba & 0xFFFFFF00u) | (ram_r32(gx + 168u) & 0xFFu); break;
    case 1: idx = 1; val = (rgba & 0xFFFFFF00u) | (ram_r32(gx + 172u) & 0xFFu); break;
    case 2: idx = 0; val = (ram_r32(gx + 168u) & 0xFFFFFF00u) | (rgba & 0xFFu); break;
    case 3: idx = 1; val = (ram_r32(gx + 172u) & 0xFFFFFF00u) | (rgba & 0xFFu); break;
    case 4: idx = 0; val = rgba; break;
    case 5: idx = 1; val = rgba; break;
    default: return;
    }
    gp_emit_xf1(0x100Au + idx, val);
    ram_w16(gx + 2u, 1u);
    ram_w32(gx + 168u + (idx << 2), val);
}

extern "C" void hle_GXSetChanAmbColor(CPU* c) {
    do_gx_set_chan_amb_color(gx_data_ptr(c), (int32_t)c->r[3], ram_r32(c->r[4]));
}

static inline void do_gx_set_chan_mat_color(uint32_t gx, int32_t chan, uint32_t rgba) {
    uint32_t idx, val;
    switch (chan) {
    case 0: idx = 0; val = (rgba & 0xFFFFFF00u) | (ram_r32(gx + 176u) & 0xFFu); break;
    case 1: idx = 1; val = (rgba & 0xFFFFFF00u) | (ram_r32(gx + 180u) & 0xFFu); break;
    case 2: idx = 0; val = (ram_r32(gx + 176u) & 0xFFFFFF00u) | (rgba & 0xFFu); break;
    case 3: idx = 1; val = (ram_r32(gx + 180u) & 0xFFFFFF00u) | (rgba & 0xFFu); break;
    case 4: idx = 0; val = rgba; break;
    case 5: idx = 1; val = rgba; break;
    default: return;
    }
    gp_emit_xf1(0x100Cu + idx, val);
    ram_w16(gx + 2u, 1u);
    ram_w32(gx + 176u + (idx << 2), val);
}

extern "C" void hle_GXSetChanMatColor(CPU* c) {
    do_gx_set_chan_mat_color(gx_data_ptr(c), (int32_t)c->r[3], ram_r32(c->r[4]));
}

static inline void do_gx_set_num_chans(uint32_t gx, uint32_t n) {
    n &= 0xFFu;
    ram_w32(gx + 516u, (ram_r32(gx + 516u) & 0xFFFFFF8Fu) | ((n << 4) & 0x70u));
    gp_emit_xf1(0x1009u, n);
    ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 4u);
}

extern "C" void hle_GXSetNumChans(CPU* c) {
    do_gx_set_num_chans(gx_data_ptr(c), c->r[3]);
}

static inline void do_gx_set_chan_ctrl(uint32_t gx, int32_t chan, uint32_t enable,
                                       uint32_t amb_src, uint32_t mat_src, uint32_t light_mask,
                                       uint32_t diff_fn, uint32_t attn_fn) {
    if (attn_fn == 0u) diff_fn = 0u;
    uint32_t reg = (mat_src & 1u) |
                   ((enable & 0xFFu) << 1) |
                   ((light_mask & 0xFu) << 2) |
                   ((amb_src & 1u) << 6) |
                   ((diff_fn & 3u) << 7) |
                   ((attn_fn != 2u ? 1u : 0u) << 9) |
                   ((attn_fn != 0u ? 1u : 0u) << 10) |
                   (((light_mask >> 4) & 0xFu) << 11);
    gp_emit_xf1(0x100Eu + ((uint32_t)chan & 3u), reg);
    if (chan == 4) gp_emit_xf1(0x1010u, reg);
    else if (chan == 5) gp_emit_xf1(0x1011u, reg);
    ram_w16(gx + 2u, 1u);
}

extern "C" void hle_GXSetChanCtrl(CPU* c) {
    do_gx_set_chan_ctrl(gx_data_ptr(c), (int32_t)c->r[3], c->r[4], c->r[5], c->r[6], c->r[7], c->r[8], c->r[9]);
}

static inline void do_gx_flush_texture_state(uint32_t gx) {
#ifdef __vita__
    if (__builtin_expect(g_vita_direct_ok != 0u && g_gp_len == 0u, 1)) {
        ram_w16(gx + 2u, 0u);
        return;
    }
#endif
    gp_emit_bp(ram_r32(gx + 292u));
    ram_w16(gx + 2u, 0u);
}

extern "C" void hle___GXFlushTextureState(CPU* c) {
    do_gx_flush_texture_state(gx_data_ptr(c));
}

static inline void do_gx_init_tex_obj(uint32_t obj, uint32_t data, uint16_t width, uint16_t height,
                                      uint32_t fmt, uint32_t wrap_s, uint32_t wrap_t, uint8_t mipmap) {
    memset(phys_ptr(obj), 0, 32);
    uint32_t w0 = (wrap_s & 3u) | ((wrap_t & 3u) << 2) | 0x10u;
    uint32_t w1 = 0u;
    uint8_t flags = 0u;
    if (mipmap) {
        flags |= 1u;
        w0 |= ((fmt - 8u) <= 2u) ? 0xA0u : 0xC0u;
        const uint32_t max_d = (width > height) ? width : height;
        const int32_t lg = 31 - (max_d ? __builtin_clz(max_d) : 32);
        w1 = ((uint32_t)(int32_t)(16.0f * (float)lg) & 0xFFu) << 8;
    } else {
        w0 |= 0x80u;
    }
    ram_w32(obj + 0u, w0);
    ram_w32(obj + 4u, w1);
    ram_w32(obj + 20u, fmt);
    const uint32_t w2 = ((uint32_t)(width - 1u) & 0x3FFu) |
                        (((uint32_t)(height - 1u) & 0x3FFu) << 10) |
                        ((fmt & 0xFu) << 20);
    ram_w32(obj + 8u, w2);
    ram_w32(obj + 12u, (data >> 5) & 0x01FFFFFFu);

    uint8_t fmt_flag = 2u;
    uint32_t rowT = 2u, colT = 2u;
    switch (fmt & 0xFu) {
    case 0: case 8:          fmt_flag = 1u; rowT = 3u; colT = 3u; break;
    case 1: case 2: case 9:  fmt_flag = 2u; rowT = 3u; colT = 2u; break;
    case 3: case 4: case 5:
    case 10:                 fmt_flag = 2u; rowT = 2u; colT = 2u; break;
    case 6:                  fmt_flag = 3u; rowT = 2u; colT = 2u; break;
    case 14:                 fmt_flag = 0u; rowT = 3u; colT = 3u; break;
    default:                 fmt_flag = 2u; rowT = 2u; colT = 2u; break;
    }
    ram_w8(obj + 30u, fmt_flag);
    const uint32_t tiles = (((width + (1u << rowT) - 1u) >> rowT) *
                            ((height + (1u << colT) - 1u) >> colT)) & 0x7FFFu;
    ram_w16(obj + 28u, (uint16_t)tiles);
    ram_w8(obj + 31u, (uint8_t)(flags | 2u));
}

extern "C" void hle_GXInitTexObj(CPU* c) {
    do_gx_init_tex_obj(c->r[3], c->r[4], (uint16_t)c->r[5], (uint16_t)c->r[6],
                       c->r[7], c->r[8], c->r[9], (uint8_t)c->r[10]);
}

static inline void do_gx_init_tex_obj_ci(uint32_t obj, uint32_t data, uint16_t width, uint16_t height,
                                         uint32_t fmt, uint32_t wrap_s, uint32_t wrap_t,
                                         uint8_t mipmap, uint32_t tlut_name) {
    do_gx_init_tex_obj(obj, data, width, height, fmt, wrap_s, wrap_t, mipmap);
    ram_w8(obj + 31u, (uint8_t)(ram_r8(obj + 31u) & ~2u));
    ram_w32(obj + 24u, tlut_name);
}

extern "C" void hle_GXInitTexObjCI(CPU* c) {
    const uint32_t tlut_name = ram_r32(c->r[1] + 8u);
    do_gx_init_tex_obj_ci(c->r[3], c->r[4], (uint16_t)c->r[5], (uint16_t)c->r[6],
                          c->r[7], c->r[8], c->r[9], (uint8_t)c->r[10], tlut_name);
}

static inline void do_gx_init_tex_obj_lod(uint32_t obj, uint32_t min_filt, uint32_t mag_filt,
                                          float min_lod, float max_lod, float lod_bias,
                                          uint8_t bias_clamp, uint8_t do_edge_lod, uint32_t max_aniso) {
    static const uint8_t kMinFilt[6] = {0, 4, 1, 5, 2, 6};
    if (lod_bias < -4.0f) lod_bias = -4.0f;
    else if (lod_bias >= 4.0f) lod_bias = 3.99f;
    const uint32_t lb = (uint32_t)(int32_t)(32.0f * lod_bias);
    uint32_t w0 = ram_r32(obj + 0u);
    w0 = (w0 & 0xFFC0000Fu) |
         ((mag_filt == 1u) ? 0x10u : 0u) |
         ((uint32_t)kMinFilt[min_filt < 6u ? min_filt : 0u] << 5) |
         ((do_edge_lod == 0u) ? 0x100u : 0u) |
         ((lb << 9) & 0x1FE00u) |
         ((max_aniso & 3u) << 19) |
         ((uint32_t)(bias_clamp & 1u) << 21);
    ram_w32(obj + 0u, w0);

    if (min_lod < 0.0f) min_lod = 0.0f;
    else if (min_lod > 10.0f) min_lod = 10.0f;
    if (max_lod < 0.0f) max_lod = 0.0f;
    else if (max_lod > 10.0f) max_lod = 10.0f;
    uint32_t w1 = (ram_r32(obj + 4u) & 0xFFFF0000u) |
                  ((uint32_t)(int32_t)(16.0f * min_lod) & 0xFFu) |
                  (((uint32_t)(int32_t)(16.0f * max_lod) & 0xFFu) << 8);
    ram_w32(obj + 4u, w1);
}

extern "C" void hle_GXInitTexObjLOD(CPU* c) {
    do_gx_init_tex_obj_lod(c->r[3], c->r[4], c->r[5],
                           (float)c->f[1].d, (float)c->f[2].d, (float)c->f[3].d,
                           (uint8_t)c->r[6], (uint8_t)c->r[7], c->r[8]);
}

static inline void do_gx_init_tlut_obj(uint32_t obj, uint32_t lut, uint32_t fmt, uint16_t n_entries) {
    ram_w32(obj + 0u, (fmt & 3u) << 10);
    ram_w32(obj + 4u, 0x64000000u | ((lut >> 5) & 0x00FFFFFFu));
    ram_w16(obj + 8u, n_entries);
}

extern "C" void hle_GXInitTlutObj(CPU* c) {
    do_gx_init_tlut_obj(c->r[3], c->r[4], c->r[5], (uint16_t)c->r[6]);
}

static inline void do_gx_load_tlut(CPU* c, uint32_t gx, uint32_t obj, uint32_t tlut_name) {
    const uint32_t cb = ram_r32(gx + 1044u);
    uint32_t reg;
    if (cb == 0x800DE8A8u) {
        reg = default_tlut_region_cb(gx, tlut_name);
    } else {
        c->r[3] = tlut_name;
        call_indirect(c, cb);
        reg = c->r[3];
    }
    do_gx_flush_texture_state(gx);
    const uint32_t w4 = ram_r32(obj + 4u);
    const uint32_t r0 = ram_r32(reg + 0u);
#ifdef __vita__
    bool skip_tlut = false;
    if (__builtin_expect(g_vita_direct_ok != 0u && g_gp_len == 0u && tlut_name < 20u, 1)) {
        if (g_tlut_epoch != g_vita_shadow_epoch) {
            g_tlut_valid = 0u;
            g_tlut_epoch = g_vita_shadow_epoch;
        }
        const uint32_t lut_phys = (w4 & 0x1FFFFFu) << 5;
        const uint32_t stamp = tlut_stamp_hash(lut_phys, r0);
        const uint32_t bit = 1u << tlut_name;
        if ((g_tlut_valid & bit) && g_tlut_w4[tlut_name] == w4 && g_tlut_r0[tlut_name] == r0 && g_tlut_stamp[tlut_name] == stamp) {
            g_vita_dir_dedup += 2u;
            skip_tlut = true;
        } else {
            g_tlut_valid |= bit;
            g_tlut_w4[tlut_name] = w4;
            g_tlut_r0[tlut_name] = r0;
            g_tlut_stamp[tlut_name] = stamp;
        }
    }
    if (!skip_tlut) {
        gp_emit_bp(w4);
        gp_emit_bp(r0);
    }
#else
    gp_emit_bp(w4);
    gp_emit_bp(r0);
#endif
    do_gx_flush_texture_state(gx);
    const uint32_t t0 = (ram_r32(obj + 0u) & 0xFFFFFC00u) | (r0 & 0x3FFu);
    ram_w32(obj + 0u, t0);
    ram_w32(reg + 4u, t0);
    ram_w32(reg + 8u, w4);
    ram_w32(reg + 12u, ram_r32(obj + 8u));
}

extern "C" void hle_GXLoadTlut(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_load_tlut(c, gx_data_ptr(c), c->r[3], c->r[4]);
}

static inline void do_gx_load_tex_obj_direct(CPU* c, uint32_t gx, uint32_t obj, uint32_t id) {
    const uint32_t cb = ram_r32(gx + 1040u);
    uint32_t reg;
    if (cb == 0x800DE82Cu) {
        reg = default_tex_region_cb(gx, obj);
    } else {
        c->r[3] = obj;
        c->r[4] = id;
        call_indirect(c, cb);
        reg = c->r[3];
    }
    do_gx_load_tex_obj_preloaded(c, gx, obj, reg, id);
}

// Fast native matrix helpers for HSD_PObjLoad* / HSD_TObjLoadMtx
static inline void mtx_load_be(const uint32_t addr, float out[12]) {
#ifdef __vita__
    const uint8_t* p = g_mem + (addr & 0x01FFFFFFu);
    vst1q_f32(out + 0, vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(p + 0))));
    vst1q_f32(out + 4, vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(p + 16))));
    vst1q_f32(out + 8, vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(p + 32))));
#else
    const uint32_t* p = reinterpret_cast<const uint32_t*>(phys_ptr(addr));
    for (int i = 0; i < 12; i++) {
        uint32_t u = bswap32(p[i]);
        memcpy(&out[i], &u, 4);
    }
#endif
}

static inline void mtx_concat_f(const float a[12], const float b[12], float r[12]) {
#ifdef __vita__
    const float32x4_t b0 = vld1q_f32(b + 0);
    const float32x4_t b1 = vld1q_f32(b + 4);
    const float32x4_t b2 = vld1q_f32(b + 8);
    static const float kMask0001[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    const float32x4_t m0001 = vld1q_f32(kMask0001);
    for (int row = 0; row < 3; row++) {
        const float32x4_t ar = vld1q_f32(a + row * 4);
        const float32x2_t lo = vget_low_f32(ar), hi = vget_high_f32(ar);
        float32x4_t acc = vmulq_lane_f32(b0, lo, 0);
        acc = vmlaq_lane_f32(acc, b1, lo, 1);
        acc = vmlaq_lane_f32(acc, b2, hi, 0);
        acc = vmlaq_lane_f32(acc, m0001, hi, 1);
        vst1q_f32(r + row * 4, acc);
    }
#else
    for (int row = 0; row < 3; row++) {
        const float a0 = a[row * 4 + 0], a1 = a[row * 4 + 1], a2 = a[row * 4 + 2], a3 = a[row * 4 + 3];
        r[row * 4 + 0] = a0 * b[0] + a1 * b[4] + a2 * b[8];
        r[row * 4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9];
        r[row * 4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10];
        r[row * 4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a3;
    }
#endif
}

static inline bool mtx_inv_xpose_cofactor_f(const float src[12], float out[12]) {
    const float m0 = src[0], m1 = src[1], m2 = src[2];
    const float m3 = src[4], m4 = src[5], m5 = src[6];
    const float m6 = src[8], m7 = src[9], m8 = src[10];
    const float c00 = m4 * m8 - m5 * m7;
    const float c01 = m5 * m6 - m3 * m8;
    const float c02 = m3 * m7 - m4 * m6;
    const float det = m0 * c00 + m1 * c01 + m2 * c02;
    if (det == 0.0f) return false;
    const float inv = 1.0f / det;
    out[0] = c00 * inv;                  out[1] = c01 * inv;                  out[2] = c02 * inv;                  out[3] = 0.0f;
    out[4] = (m2 * m7 - m1 * m8) * inv;  out[5] = (m0 * m8 - m2 * m6) * inv;  out[6] = (m1 * m6 - m0 * m7) * inv;  out[7] = 0.0f;
    out[8] = (m1 * m5 - m2 * m4) * inv;  out[9] = (m2 * m3 - m0 * m5) * inv;  out[10] = (m0 * m4 - m1 * m3) * inv; out[11] = 0.0f;
    return true;
}

static inline bool mtx_inv_xpose_f(const float src[12], float out[12]) {
    const float m0 = src[0], m1 = src[1], m2 = src[2];
    const float m3 = src[4], m4 = src[5], m5 = src[6];
    const float m6 = src[8], m7 = src[9], m8 = src[10];
    // Fast exact path for rigid / uniform-scale orthogonal 3x3 (most bones & models):
    // if M = s*R with R orthogonal, then M^-T = (1/s^2)*M (unit-scale avoids division altogether).
    const float d00 = m0 * m0 + m1 * m1 + m2 * m2;
    const float d11 = m3 * m3 + m4 * m4 + m5 * m5;
    const float d22 = m6 * m6 + m7 * m7 + m8 * m8;
    const float d01 = m0 * m3 + m1 * m4 + m2 * m5;
    const float d02 = m0 * m6 + m1 * m7 + m2 * m8;
    const float d12 = m3 * m6 + m4 * m7 + m5 * m8;
    const float tol = 1e-4f * d00;
    if (__builtin_expect(d00 > 1e-6f && fabsf(d11 - d00) < tol && fabsf(d22 - d00) < tol &&
                         fabsf(d01) < tol && fabsf(d02) < tol && fabsf(d12) < tol, 1)) {
        if (fabsf(d00 - 1.0f) < 1e-4f) {
            out[0] = m0; out[1] = m1; out[2] = m2; out[3] = 0.0f;
            out[4] = m3; out[5] = m4; out[6] = m5; out[7] = 0.0f;
            out[8] = m6; out[9] = m7; out[10] = m8; out[11] = 0.0f;
        } else {
            const float inv = 1.0f / d00;
            out[0] = m0 * inv; out[1] = m1 * inv; out[2] = m2 * inv; out[3] = 0.0f;
            out[4] = m3 * inv; out[5] = m4 * inv; out[6] = m5 * inv; out[7] = 0.0f;
            out[8] = m6 * inv; out[9] = m7 * inv; out[10] = m8 * inv; out[11] = 0.0f;
        }
        return true;
    }
    return mtx_inv_xpose_cofactor_f(src, out);
}

static inline bool mtx_inverse_f(const float s[12], float out[12]) {
    const float a00 = s[0], a01 = s[1], a02 = s[2], a03 = s[3];
    const float a10 = s[4], a11 = s[5], a12 = s[6], a13 = s[7];
    const float a20 = s[8], a21 = s[9], a22 = s[10], a23 = s[11];
    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = a12 * a20 - a10 * a22;
    const float c02 = a10 * a21 - a11 * a20;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (det == 0.0f) return false;
    const float inv = 1.0f / det;
    const float r00 = c00 * inv;
    const float r01 = (a02 * a21 - a01 * a22) * inv;
    const float r02 = (a01 * a12 - a02 * a11) * inv;
    const float r10 = c01 * inv;
    const float r11 = (a00 * a22 - a02 * a20) * inv;
    const float r12 = (a02 * a10 - a00 * a12) * inv;
    const float r20 = c02 * inv;
    const float r21 = (a01 * a20 - a00 * a21) * inv;
    const float r22 = (a00 * a11 - a01 * a10) * inv;
    out[0] = r00; out[1] = r01; out[2] = r02; out[3] = -(r00 * a03 + r01 * a13 + r02 * a23);
    out[4] = r10; out[5] = r11; out[6] = r12; out[7] = -(r10 * a03 + r11 * a13 + r12 * a23);
    out[8] = r20; out[9] = r21; out[10] = r22; out[11] = -(r20 * a03 + r21 * a13 + r22 * a23);
    return true;
}

static inline bool mtx_inv_concat_f(const float a[12], const float b[12], float out[12]) {
    float inv_a[12];
    if (!mtx_inverse_f(a, inv_a)) return false;
    mtx_concat_f(inv_a, b, out);
    return true;
}

static inline void gp_emit_pos_mtx_f(const float m[12], uint32_t id) {
#ifdef __vita__
    alignas(16) uint8_t be[48];
    vst1q_u8(be + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 0))));
    vst1q_u8(be + 16, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 4))));
    vst1q_u8(be + 32, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 8))));
    gp_emit_xf_block((id << 2) & 0xFFFFu, 12u, be);
#else
    uint32_t be[12];
    for (int i = 0; i < 12; i++) {
        uint32_t u;
        memcpy(&u, &m[i], 4);
        be[i] = bswap32(u);
    }
    gp_emit_xf_block((id << 2) & 0xFFFFu, 12u, be);
#endif
}

static inline void gp_emit_nrm_mtx_f(const float m[12], uint32_t id) {
#ifdef __vita__
    alignas(16) uint8_t be[40];
    vst1q_u8(be + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 0))));
    vst1q_u8(be + 12, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 4))));
    vst1q_u8(be + 24, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 8))));
    gp_emit_xf_block(0x400u + (uint32_t)((int32_t)id * 3), 9u, be);
#else
    uint32_t be[9];
    static const int kIdx[9] = {0, 1, 2, 4, 5, 6, 8, 9, 10};
    for (int i = 0; i < 9; i++) {
        uint32_t u;
        memcpy(&u, &m[kIdx[i]], 4);
        be[i] = bswap32(u);
    }
    gp_emit_xf_block(0x400u + (uint32_t)((int32_t)id * 3), 9u, be);
#endif
}

static inline void gp_emit_tex_mtx_f(const float m[12], uint32_t id, int32_t type) {
    const uint32_t addr = (id >= 64u) ? ((id - 64u) * 4u + 0x500u) : (id * 4u);
    const uint32_t count = (type == 1) ? 8u : 12u;
#ifdef __vita__
    alignas(16) uint8_t be[48];
    vst1q_u8(be + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 0))));
    vst1q_u8(be + 16, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 4))));
    if (count == 12u) {
        vst1q_u8(be + 32, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 8))));
    }
    gp_emit_xf_block(addr, count, be);
#else
    uint32_t be[12];
    for (uint32_t i = 0; i < count; i++) {
        uint32_t u;
        memcpy(&u, &m[i], 4);
        be[i] = bswap32(u);
    }
    gp_emit_xf_block(addr, count, be);
#endif
}

static inline void emit_nrm_and_tex_fast(const float m[12], uint32_t pnmtx_id, uint32_t tex_mtx_id,
                                         bool do_nrm, bool do_tex, uint32_t stat_addr) {
    const float d00 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    const float d11 = m[4] * m[4] + m[5] * m[5] + m[6] * m[6];
    const float d22 = m[8] * m[8] + m[9] * m[9] + m[10] * m[10];
    const float d01 = m[0] * m[4] + m[1] * m[5] + m[2] * m[6];
    const float d02 = m[0] * m[8] + m[1] * m[9] + m[2] * m[10];
    const float d12 = m[4] * m[8] + m[5] * m[9] + m[6] * m[10];
    const float tol = 1e-4f * d00;
    const bool is_unif_ortho = (d00 > 1e-6f && fabsf(d11 - d00) < tol && fabsf(d22 - d00) < tol &&
                                fabsf(d01) < tol && fabsf(d02) < tol && fabsf(d12) < tol);
    if (is_unif_ortho) {
        if (fabsf(d00 - 1.0f) < 1e-4f) {
            if (do_nrm) { gp_emit_nrm_mtx_f(m, pnmtx_id); ram_w32(stat_addr, ram_r32(stat_addr) + 1u); }
            if (do_tex) { gp_emit_tex_mtx_f(m, tex_mtx_id, 0); ram_w32(stat_addr, ram_r32(stat_addr) + 1u); }
            return;
        }
        const float inv = 1.0f / d00;
        const float nrm[12] = {
            m[0] * inv, m[1] * inv, m[2] * inv, 0.0f,
            m[4] * inv, m[5] * inv, m[6] * inv, 0.0f,
            m[8] * inv, m[9] * inv, m[10] * inv, 0.0f,
        };
        if (do_nrm) { gp_emit_nrm_mtx_f(nrm, pnmtx_id); ram_w32(stat_addr, ram_r32(stat_addr) + 1u); }
        if (do_tex) { gp_emit_tex_mtx_f(nrm, tex_mtx_id, 0); ram_w32(stat_addr, ram_r32(stat_addr) + 1u); }
        return;
    }
    float nrm[12];
    if (!mtx_inv_xpose_f(m, nrm)) memcpy(nrm, m, sizeof(nrm));
    if (do_nrm) { gp_emit_nrm_mtx_f(nrm, pnmtx_id); ram_w32(stat_addr, ram_r32(stat_addr) + 1u); }
    if (do_tex) { gp_emit_tex_mtx_f(nrm, tex_mtx_id, 0); ram_w32(stat_addr, ram_r32(stat_addr) + 1u); }
}

static inline void do_gx_load_tex_mtx_imm(uint32_t mtx, uint32_t id, int32_t type) {
    const uint32_t addr = (id >= 64u) ? ((id - 64u) * 4u + 0x500u) : (id * 4u);
    const uint32_t count = (type == 1) ? 8u : 12u;
    const void* src = phys_ptr(mtx);
#ifdef __vita__
    if (id == 0x1Eu) pmtx_cache_invalidate();
    if (__builtin_expect(g_vita_direct_ok != 0u && g_gp_len == 0u && id >= 64u && id <= 85u && ((id - 64u) % 3u) == 0u, 1)) {
        const uint32_t slot = (id - 64u) / 3u;
        if (slot < 8u) {
            if (g_tmtx_epoch != g_vita_shadow_epoch) {
                g_tmtx_valid = 0u;
                g_tmtx_epoch = g_vita_shadow_epoch;
            }
            const uint8_t bit = (uint8_t)(1u << slot);
            if (g_mobj_rec == nullptr && (g_tmtx_valid & bit) && g_tmtx_cnt[slot] == (uint8_t)count &&
                memcmp(g_tmtx_words[slot], src, count * 4u) == 0) {
                g_vita_dir_dedup++;
                return;
            }
            gp_emit_xf_block(addr, count, src);
            memcpy(g_tmtx_words[slot], src, count * 4u);
            g_tmtx_cnt[slot] = (uint8_t)count;
            g_tmtx_valid |= bit;
            return;
        }
    }
#endif
    gp_emit_xf_block(addr, count, src);
}

static inline void do_gx_set_current_mtx(CPU* c, uint32_t gx, uint32_t id) {
#ifdef __vita__
    if (__builtin_expect(g_mobj_gx_stale, 0)) sync_gx_shadows_from_vita(gx);
#endif
    uint32_t v = (ram_r32(gx + 128u) & 0xFFFFFFC0u) | (id & 0x3Fu);
    ram_w32(gx + 128u, v);
    do_gx_set_matrix_index(c, 0);
}

static void do_hsd_jobj_setup_matrix_fast(CPU* c, uint32_t jobj);
#ifdef __vita__
static inline void sync_dirty_hsd_state(CPU* c) {
    if (__builtin_expect(g_mobj_gx_stale, 0)) {
        sync_gx_shadows_from_vita(gx_data_ptr(c));
    }
    if (__builtin_expect(g_hsd_state_dirty, 0)) {
        g_hsd_state_dirty = false;
        fn_800EA540(c);
        do_hsd_state_invalidate_color_channel(c->r[13]);
        ram_w32(c->r[13] + (uint32_t)-21880, 0u);
    }
}
#endif

static inline uint32_t current_tobj_coord_mask(uint32_t r13) {
#ifdef __vita__
    const uint32_t t_be = raw32(r13 + (uint32_t)-21956);
    if (__builtin_expect(t_be == g_cur_tobj_cached_be, 1)) {
        return g_cur_tobj_cmask;
    }
    uint32_t nf = 0u;
    for (uint32_t t = bswap32(t_be); t != 0u; t = ram_r32(t + 8u)) {
        const uint32_t c = ram_r32(t + 76u) & 0xFu;
        if (c == 1u) nf |= 3u;
        else if (c == 2u) nf |= 5u;
    }
    return nf;
#else
    uint32_t nf = 0u;
    for (uint32_t t = ram_r32(r13 + (uint32_t)-21956); t != 0u; t = ram_r32(t + 8u)) {
        const uint32_t c = ram_r32(t + 76u) & 0xFu;
        if (c == 1u) nf |= 3u;
        else if (c == 2u) nf |= 5u;
    }
    return nf;
#endif
}

static inline bool has_current_tobj_coord(uint32_t r13, uint32_t coord) {
    for (uint32_t t = ram_r32(r13 + (uint32_t)-21956); t != 0u; t = ram_r32(t + 8u)) {
        if ((ram_r32(t + 76u) & 0xFu) == coord) return true;
    }
    return false;
}

static inline void do_hsd_jobj_ensure_mtx(CPU* c, uint32_t jobj) {
    if (jobj == 0u) return;
    const uint32_t f = ram_r32(jobj + 20u);
    if ((f & 0x800000u) == 0u && (f & 0x40u) != 0u) {
        do_hsd_jobj_setup_matrix_fast(c, jobj);
    }
}

static inline uint32_t do_hsd_state_assign_tev(CPU* c) {
    const uint32_t addr = c->r[13] + (uint32_t)-21856;
    const uint32_t idx = ram_r32(addr);
    ram_w32(addr, idx + 1u);
    if (__builtin_expect(idx > 15u, 0)) {
        c->r[3] = c->r[13] + (uint32_t)-24752;
        c->r[4] = 0x307u;
        c->r[5] = c->r[13] + (uint32_t)-24744;
        fn_801125DC(c);
        return 15u;
    }
    return idx;
}

static inline void do_hsd_tobj_setup_tex_coord_gen(CPU* c, uint32_t tobj) {
    const uint32_t gx = gx_data_ptr(c);
    const uint32_t r13 = c->r[13];
    while (tobj != 0u) {
        if ((int32_t)ram_r32(tobj + 12u) != 255) {
            const uint32_t flags = ram_r32(tobj + 76u);
            const uint32_t is_bump = flags & 0x1000000u;
            const uint32_t coord = flags & 0xFu;
            const uint32_t dst = ram_r32(tobj + 164u);
            const uint32_t mtx = ram_r32(tobj + 20u);
            if (is_bump) {
                if (coord == 3u) {
                    do_gx_set_tex_coord_gen2(c, gx, dst, 0, 0u, 0u, 0u, mtx);
                } else if (coord >= 1u && coord < 3u) {
                    do_gx_set_tex_coord_gen2(c, gx, dst, 0, 1u, 0x1Eu, 1u, mtx);
                } else {
                    do_gx_set_tex_coord_gen2(c, gx, dst, 1, ram_r32(tobj + 16u), mtx, 0u, 0x7Du);
                }
                const uint32_t lmask = ram_r32(r13 + (uint32_t)-21804);
                uint32_t lidx = 8u;
                for (uint32_t i = 0; i < 8u; i++) {
                    if (lmask & (1u << i)) { lidx = i; break; }
                }
                if (lidx >= 8u) lidx = 0u;
                c->r[3] = dst;
                fn_800E9280(c);
                const uint32_t bump_src = c->r[3];
                const uint32_t bump_func = ram_r32(0x802A83CCu + (lidx << 2));
                do_gx_set_tex_coord_gen2(c, gx, dst + 1u, (int32_t)bump_func, bump_src, 0x3Cu, 0u, 0x7Du);
            } else {
                if (coord == 4u) {
                    do_gx_set_tex_coord_gen2(c, gx, dst, 10, ram_r32(tobj + 16u), 0x3Cu, 0u, 0x7Du);
                } else if (coord == 3u) {
                    do_gx_set_tex_coord_gen2(c, gx, dst, 0, 0u, 0u, 0u, mtx);
                } else if (coord >= 1u && coord < 3u) {
                    do_gx_set_tex_coord_gen2(c, gx, dst, 0, 1u, 0x1Eu, 1u, mtx);
                } else {
                    do_gx_set_tex_coord_gen2(c, gx, dst, 1, ram_r32(tobj + 16u), 0x3Cu, 0u, mtx);
                }
            }
        }
        tobj = ram_r32(tobj + 8u);
    }
}

extern "C" void hle_HSD_TObjSetupTextureCoordGen(CPU* c) {
    do_hsd_tobj_setup_tex_coord_gen(c, c->r[3]);
}

static inline void do_hsd_tobj_setup_tev(CPU* c, uint32_t tobj) {
    const uint32_t gx = gx_data_ptr(c);
    while (tobj != 0u) {
        if ((int32_t)ram_r32(tobj + 12u) != 255) {
            const uint32_t flags = ram_r32(tobj + 76u);
            if (flags & 0x1000000u) {
                const uint32_t tev = 0x802A8460u;
                ram_w32(tev + 8u, do_hsd_state_assign_tev(c));
                ram_w32(tev + 12u, ram_r32(tobj + 164u));
                ram_w32(tev + 16u, ram_r32(tobj + 12u));
                ram_w32(tev + 24u, 0u);
                ram_w32(tev + 60u, 0u);
                ram_w8(tev + 52u, 0u);
                do_hsd_state_set_tev_stage(gx, tev);

                ram_w32(tev + 8u, do_hsd_state_assign_tev(c));
                ram_w32(tev + 12u, ram_r32(tobj + 164u) + 1u);
                ram_w32(tev + 24u, 1u);
                ram_w32(tev + 60u, 1u);
                ram_w8(tev + 52u, 1u);
                do_hsd_state_set_tev_stage(gx, tev);
            }
            if (flags & 0x100u) {
                const uint32_t tev2 = 0x802A83ECu;
                for (uint32_t t = tobj; t != 0u && (ram_r32(t + 76u) & 0xFu) == 3u; t = ram_r32(t + 8u)) {
                    ram_w32(tev2 + 8u, do_hsd_state_assign_tev(c));
                    ram_w32(tev2 + 12u, ram_r32(t + 164u));
                    ram_w32(tev2 + 16u, ram_r32(t + 12u));
                    do_hsd_state_set_tev_stage(gx, tev2);
                }
                return;
            }
        }
        tobj = ram_r32(tobj + 8u);
    }
}

extern "C" void hle_HSD_TObjSetupTev(CPU* c) {
    do_hsd_tobj_setup_tev(c, c->r[3]);
}

static inline void do_hsd_tobj_load_mtx(CPU* c, uint32_t tobj) {
    uint32_t flags = ram_r32(tobj + 76u);
    uint32_t coord = flags & 0xFu;
    if (coord == 4u) return;
    if (flags & 0x80000000u) {
        const uint32_t cls = ram_r32(tobj);
        const uint32_t make_mtx = ram_r32(cls + 60u);
        c->r[3] = tobj;
        call_indirect(c, make_mtx);
        flags = ram_r32(tobj + 76u) & 0x7FFFFFFFu;
        ram_w32(tobj + 76u, flags);
        coord = flags & 0xFu;
    }
    const uint32_t mtx_id = ram_r32(tobj + 20u);
    if (coord == 1u) {
        float s[12], m[12];
        mtx_load_be(tobj + 116u, s);
        for (int r = 0; r < 3; r++) {
            const float a = s[r * 4 + 0], b = s[r * 4 + 1], cc = s[r * 4 + 2], d = s[r * 4 + 3];
            m[r * 4 + 0] = 0.5f * a;
            m[r * 4 + 1] = -0.5f * b;
            m[r * 4 + 2] = 0.0f;
            m[r * 4 + 3] = (0.5f * a + 0.5f * b) + cc + d;
        }
        gp_emit_tex_mtx_f(m, mtx_id, 0);
    } else if (coord == 2u) {
        c->r[3] = 1u;
        fn_800F0CC4(c);
        const uint32_t lobj = c->r[3];
        if (lobj == 0u) {
            do_gx_load_tex_mtx_imm(0x802A839Cu, mtx_id, 0);
            return;
        }
        fn_800F3BF0(c);
        const uint32_t cobj = c->r[3];
        c->r[1] -= 32u;
        const uint32_t vaddr = c->r[1] + 8u;
        c->r[3] = lobj;
        c->r[4] = vaddr;
        fn_800EF2E4(c);
        float vm[12], lp[3];
        mtx_load_be(cobj + 84u, vm);
        lp[0] = rd_f32(vaddr + 0u);
        lp[1] = rd_f32(vaddr + 4u);
        lp[2] = rd_f32(vaddr + 8u);
        c->r[1] += 32u;
        float lx = vm[0] * lp[0] + vm[1] * lp[1] + vm[2] * lp[2] + vm[3];
        float ly = vm[4] * lp[0] + vm[5] * lp[1] + vm[6] * lp[2] + vm[7];
        float lz = vm[8] * lp[0] + vm[9] * lp[1] + vm[10] * lp[2] + vm[11] - 1.0f;
        const float inv = 1.0f / std::sqrt(lx * lx + ly * ly + lz * lz);
        lx = (float)((double)(lx * inv) * -0.5);
        ly = (float)((double)(ly * inv) * -0.5);
        lz = (float)((double)(lz * inv) * -0.5);
        const float s0 = rd_f32(tobj + 116u);
        const float t0 = rd_f32(tobj + 128u);
        const float s1 = rd_f32(tobj + 132u);
        const float t1 = rd_f32(tobj + 144u);
        const float m[12] = {
            s0 * lx, s0 * ly, s0 * lz, 0.5f * s0 + t0,
            s1 * lx, s1 * ly, s1 * lz, 0.5f * s1 + t1,
            0.0f,    0.0f,    0.0f,    1.0f,
        };
        gp_emit_tex_mtx_f(m, mtx_id, 0);
    } else if (coord == 3u) {
        fn_800F3BF0(c);
        fn_800F34BC(c);
        const uint32_t vm_addr = c->r[3];
        float a[12], b[12], r[12];
        mtx_load_be(tobj + 116u, a);
        mtx_load_be(vm_addr, b);
        mtx_concat_f(a, b, r);
        gp_emit_tex_mtx_f(r, mtx_id, 0);
    } else {
        const int32_t type = (flags & 0x1000000u) ? 1 : 0;
        do_gx_load_tex_mtx_imm(tobj + 116u, mtx_id, type);
    }
}

extern "C" void hle_HSD_TObjLoadMtx(CPU* c) {
    do_hsd_tobj_load_mtx(c, c->r[3]);
}

static inline uint32_t do_hsd_tobj_assign_resources(uint32_t tobj) {
    if (tobj == 0u) return 0u;
    uint32_t toon = 0u, bump = 0u;
    for (uint32_t t = tobj; t != 0u; t = ram_r32(t + 8u)) {
        const uint32_t f = ram_r32(t + 76u);
        if ((f & 0xFu) == 4u) toon = t;
        else if (f & 0x1000000u) bump = t;
    }
    uint32_t max_tex = 8u;
    if (toon) max_tex = 7u;
    if (bump) max_tex -= 2u;

    uint32_t tex_idx = 0u, coord_idx = 0u;
    for (uint32_t t = tobj; t != 0u; t = ram_r32(t + 8u)) {
        const uint32_t f = ram_r32(t + 76u);
        if ((f & 0xFu) == 4u) {
            if (t != toon) ram_w32(t + 12u, 0xFFu);
        } else if (f & 0x1000000u) {
            if (t != bump) ram_w32(t + 12u, 0xFFu);
        } else if (tex_idx < max_tex) {
            const uint32_t id = tex_idx++;
            ram_w32(t + 12u, id);
            ram_w32(t + 20u, (id <= 7u) ? (0x40u + id * 3u) : 0u);
            const uint32_t coord = f & 0xFu;
            if (coord >= 1u && coord < 4u) {
                ram_w32(t + 164u, coord_idx++);
            }
        } else {
            ram_w32(t + 12u, 0xFFu);
        }
    }
    for (uint32_t t = tobj; t != 0u; t = ram_r32(t + 8u)) {
        if ((int32_t)ram_r32(t + 12u) != 255) {
            const uint32_t f = ram_r32(t + 76u);
            if (!(f & 0x1000000u) && (f & 0xFu) == 0u) {
                ram_w32(t + 164u, coord_idx++);
            }
        }
    }
    if (bump) {
        ram_w32(bump + 12u, tex_idx++);
        ram_w32(bump + 20u, 0x39u);
        ram_w32(bump + 164u, coord_idx);
        coord_idx += 2u;
    }
    if (toon) {
        ram_w32(toon + 12u, tex_idx);
        ram_w32(toon + 164u, coord_idx++);
    }
    return coord_idx;
}

extern "C" void hle_HSD_TObjAssignResources(CPU* c) {
    c->r[3] = do_hsd_tobj_assign_resources(c->r[3]);
}

static inline void do_hsd_state_set_num_tex_gens(CPU* c, int32_t coord) {
    int32_t n = (coord == 255) ? 0 : (coord >= 0 && coord <= 7 ? coord + 1 : 0);
    const uint32_t addr = c->r[13] + (uint32_t)-21880;
    if (n > (int32_t)ram_r32(addr)) ram_w32(addr, (uint32_t)n);
}

extern "C" void hle_HSD_StateSetNumTexGens(CPU* c) {
    do_hsd_state_set_num_tex_gens(c, (int32_t)c->r[3]);
}

static inline void do_hsd_tobj_load_all(CPU* c, uint32_t tobj) {
    const uint32_t r13 = c->r[13];
    const uint32_t gx = gx_data_ptr(c);
    ram_w32(r13 + (uint32_t)-21956, tobj);
    if (tobj == 0u) return;

    const int32_t ncoords = (int32_t)do_hsd_tobj_assign_resources(tobj);
    if (ncoords > 0) {
        do_hsd_state_set_num_tex_gens(c, ncoords - 1);
    }

    uint32_t tlut_cache[8];
    int32_t tlut_cnt = 0;
    uint32_t tlut_small = 0u;
    uint32_t tlut_big = 16u;

#ifdef __vita__
    if (__builtin_expect(g_vita_direct_ok != 0u && g_gp_len == 0u &&
                         ram_r32(gx + 1040u) == 0x800DE82Cu &&
                         ram_r32(gx + 1044u) == 0x800DE8A8u, 1)) {
        static const uint8_t kTMode0[8]  = {0x80, 0x81, 0x82, 0x83, 0xA0, 0xA1, 0xA2, 0xA3};
        static const uint8_t kTMode1[8]  = {0x84, 0x85, 0x86, 0x87, 0xA4, 0xA5, 0xA6, 0xA7};
        static const uint8_t kTImage0[8] = {0x88, 0x89, 0x8A, 0x8B, 0xA8, 0xA9, 0xAA, 0xAB};
        static const uint8_t kTImage3[8] = {0x94, 0x95, 0x96, 0x97, 0xB4, 0xB5, 0xB6, 0xB7};
        static const uint8_t kTTlut[8]   = {0x98, 0x99, 0x9A, 0x9B, 0xB8, 0xB9, 0xBA, 0xBB};
        static const uint8_t kMinFilt[6] = {0, 4, 1, 5, 2, 6};

        for (uint32_t t = tobj; t != 0u; t = ram_r32(t + 8u)) {
            const uint32_t map_id = ram_r32(t + 12u);
            if ((int32_t)map_id == 255) continue;

            do_hsd_tobj_load_mtx(c, t);
            const uint32_t img = ram_r32(t + 88u);
            uint32_t lod = ram_r32(t + 96u);
            if (lod == 0u) lod = 0x802A8518u;
            uint32_t min_filt = ram_r32(lod + 0u);
            const int32_t fmt = (int32_t)ram_r32(img + 8u);
            const uint32_t img_ptr = ram_r32(img + 0u);
            const uint16_t w = ram_r16(img + 4u);
            const uint16_t h = ram_r16(img + 6u);
            const uint8_t mipmap = (ram_r32(img + 12u) != 0u) ? 1u : 0u;
            const uint32_t wrap_s = ram_r32(t + 64u);
            const uint32_t wrap_t = ram_r32(t + 68u);

            bool is_ci = false;
            uint32_t tlut_name = 0u;
            if (fmt >= 8 && fmt <= 10) {
                is_ci = true;
                const uint8_t tidx = ram_r8(t + 112u);
                const uint32_t tlut = (tidx != 0xFFu)
                    ? ram_r32(ram_r32(t + 108u) + ((uint32_t)tidx << 2))
                    : ram_r32(t + 92u);
                const uint16_t nent = ram_r16(tlut + 12u);
                int32_t k = 0;
                for (; k < tlut_cnt; k++) {
                    if (ram_r16(tlut_cache[k] + 12u) == nent) break;
                }
                if (k < tlut_cnt) {
                    tlut_name = ram_r32(tlut_cache[k] + 8u);
                    ram_w32(tlut + 8u, tlut_name);
                } else if (tlut_cnt < 8) {
                    tlut_name = (nent > 256u) ? (tlut_big++) : (tlut_small++);
                    ram_w32(tlut + 8u, tlut_name);
                    const uint32_t reg = default_tlut_region_cb(gx, tlut_name);
                    const uint32_t w4 = 0x64000000u | ((ram_r32(tlut + 0u) >> 5) & 0x00FFFFFFu);
                    const uint32_t r0 = ram_r32(reg + 0u);
                    if (__builtin_expect(g_mobj_rec != nullptr, 0)) {
                        if (g_mobj_rec->n_tlut < 2u) {
                            const uint8_t ti = g_mobj_rec->n_tlut++;
                            g_mobj_rec->tlut_name[ti] = (uint8_t)tlut_name;
                            g_mobj_rec->tlut_w4[ti] = w4;
                            g_mobj_rec->tlut_r0[ti] = r0;
                        } else {
                            g_mobj_rec->overflow = true;
                        }
                    }
                    bool skip_tlut = false;
                    if (tlut_name < 20u) {
                        if (g_tlut_epoch != g_vita_shadow_epoch) {
                            g_tlut_valid = 0u;
                            g_tlut_epoch = g_vita_shadow_epoch;
                        }
                        const uint32_t lut_phys = (w4 & 0x1FFFFFu) << 5;
                        const uint32_t stamp = tlut_stamp_hash(lut_phys, r0);
                        const uint32_t bit = 1u << tlut_name;
                        if ((g_tlut_valid & bit) && g_tlut_w4[tlut_name] == w4 &&
                            g_tlut_r0[tlut_name] == r0 && g_tlut_stamp[tlut_name] == stamp) {
                            g_vita_dir_dedup += 2u;
                            skip_tlut = true;
                        } else {
                            g_tlut_valid |= bit;
                            g_tlut_w4[tlut_name] = w4;
                            g_tlut_r0[tlut_name] = r0;
                            g_tlut_stamp[tlut_name] = stamp;
                        }
                    }
                    if (!skip_tlut) {
                        gp_emit_bp(w4);
                        gp_emit_bp(r0);
                    }
                    const uint32_t t0 = ((ram_r32(tlut + 4u) & 3u) << 10) | (r0 & 0x3FFu);
                    ram_w32(reg + 4u, t0);
                    ram_w32(reg + 8u, w4);
                    ram_w32(reg + 12u, (uint32_t)nent << 16);
                    tlut_cache[tlut_cnt++] = tlut;
                } else {
                    tlut_name = 0u;
                    ram_w32(tlut + 8u, 0u);
                }
                if (min_filt == 5u) min_filt = 3u;
            }
            if (mipmap == 0u) min_filt &= 1u;

            float lod_bias = rd_f32(lod + 4u);
            if (lod_bias < -4.0f) lod_bias = -4.0f;
            else if (lod_bias >= 4.0f) lod_bias = 3.99f;
            const uint32_t lb = (uint32_t)(int32_t)(32.0f * lod_bias);
            float min_lod = rd_f32(img + 16u);
            float max_lod = rd_f32(img + 20u);
            if (min_lod < 0.0f) min_lod = 0.0f;
            else if (min_lod > 10.0f) min_lod = 10.0f;
            if (max_lod < 0.0f) max_lod = 0.0f;
            else if (max_lod > 10.0f) max_lod = 10.0f;

            const uint32_t id = map_id & 7u;
            const uint32_t m0 = ((uint32_t)kTMode0[id] << 24) |
                                (wrap_s & 3u) | ((wrap_t & 3u) << 2) |
                                ((ram_r32(t + 84u) == 1u) ? 0x10u : 0u) |
                                ((uint32_t)kMinFilt[min_filt < 6u ? min_filt : 0u] << 5) |
                                ((ram_r8(lod + 9u) == 0u) ? 0x100u : 0u) |
                                ((lb << 9) & 0x1FE00u) |
                                ((ram_r32(lod + 12u) & 3u) << 19) |
                                ((uint32_t)(ram_r8(lod + 8u) & 1u) << 21);
            const uint32_t m1 = ((uint32_t)kTMode1[id] << 24) |
                                ((uint32_t)(int32_t)(16.0f * min_lod) & 0xFFu) |
                                (((uint32_t)(int32_t)(16.0f * max_lod) & 0xFFu) << 8);
            const uint32_t i0 = ((uint32_t)kTImage0[id] << 24) |
                                ((uint32_t)(w - 1u) & 0x3FFu) |
                                (((uint32_t)(h - 1u) & 0x3FFu) << 10) |
                                (((uint32_t)fmt & 0xFu) << 20);
            const uint32_t i3 = ((uint32_t)kTImage3[id] << 24) | ((img_ptr >> 5) & 0x00FFFFFFu);

            gp_emit_bp(m0);
            gp_emit_bp(m1);
            gp_emit_bp(i0);
            gp_emit_bp(i3);
            if (is_ci) {
                const uint32_t tlut_reg = default_tlut_region_cb(gx, tlut_name);
                const uint32_t tl = (ram_r32(tlut_reg + 4u) & 0x00FFFFFFu) | ((uint32_t)kTTlut[id] << 24);
                ram_w32(tlut_reg + 4u, tl);
                gp_emit_bp(tl);
            }
            ram_w32(gx + 1116u + id * 4u, i0);
            ram_w32(gx + 1148u + id * 4u, m0);
            ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 1u);
            ram_w16(gx + 2u, 0u);
        }
        return;
    }
#endif

    // Reserve 64 bytes on guest stack for temporary GXTexObj (32B) and GXTlutObj (12B)
    c->r[1] -= 64u;
    const uint32_t tmp_tlut = c->r[1] + 8u;
    const uint32_t tmp_tex  = c->r[1] + 24u;

    for (uint32_t t = tobj; t != 0u; t = ram_r32(t + 8u)) {
        const uint32_t map_id = ram_r32(t + 12u);
        if ((int32_t)map_id == 255) continue;

        do_hsd_tobj_load_mtx(c, t);
        const uint32_t img = ram_r32(t + 88u);
        uint32_t lod = ram_r32(t + 96u);
        if (lod == 0u) lod = 0x802A8518u;
        uint32_t min_filt = ram_r32(lod + 0u);
        const int32_t fmt = (int32_t)ram_r32(img + 8u);
        const uint32_t img_ptr = ram_r32(img + 0u);
        const uint16_t w = ram_r16(img + 4u);
        const uint16_t h = ram_r16(img + 6u);
        const uint8_t mipmap = (ram_r32(img + 12u) != 0u) ? 1u : 0u;
        const uint32_t wrap_s = ram_r32(t + 64u);
        const uint32_t wrap_t = ram_r32(t + 68u);

        if (fmt >= 8 && fmt <= 10) {
            const uint8_t tidx = ram_r8(t + 112u);
            const uint32_t tlut = (tidx != 0xFFu)
                ? ram_r32(ram_r32(t + 108u) + ((uint32_t)tidx << 2))
                : ram_r32(t + 92u);
            const uint16_t nent = ram_r16(tlut + 12u);
            int32_t k = 0;
            for (; k < tlut_cnt; k++) {
                if (ram_r16(tlut_cache[k] + 12u) == nent) break;
            }
            if (k < tlut_cnt) {
                ram_w32(tlut + 8u, ram_r32(tlut_cache[k] + 8u));
            } else if (tlut_cnt < 8) {
                const uint32_t tname = (nent > 256u) ? (tlut_big++) : (tlut_small++);
                ram_w32(tlut + 8u, tname);
                do_gx_init_tlut_obj(tmp_tlut, ram_r32(tlut + 0u), ram_r32(tlut + 4u), nent);
                do_gx_load_tlut(c, gx, tmp_tlut, tname);
                tlut_cache[tlut_cnt++] = tlut;
            } else {
                ram_w32(tlut + 8u, 0u);
            }
            do_gx_init_tex_obj_ci(tmp_tex, img_ptr, w, h, (uint32_t)fmt, wrap_s, wrap_t, mipmap, ram_r32(tlut + 8u));
            if (min_filt == 5u) min_filt = 3u;
        } else if ((fmt >= 0 && fmt < 7) || fmt == 14) {
            do_gx_init_tex_obj(tmp_tex, img_ptr, w, h, (uint32_t)fmt, wrap_s, wrap_t, mipmap);
        }
        if (mipmap == 0u) min_filt &= 1u;
        do_gx_init_tex_obj_lod(tmp_tex, min_filt, ram_r32(t + 84u),
                               rd_f32(img + 16u), rd_f32(img + 20u), rd_f32(lod + 4u),
                               ram_r8(lod + 8u), ram_r8(lod + 9u), ram_r32(lod + 12u));
        do_gx_load_tex_obj_direct(c, gx, tmp_tex, map_id);
    }

    c->r[1] += 64u;
}

extern "C" void hle_HSD_TObjLoadAll(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_hsd_tobj_load_all(c, c->r[3]);
}

static inline void do_hsd_state_set_color(uint32_t amb, uint32_t dif, uint32_t spc, float alpha) {
    const uint32_t base = 0x8031D198u;
    ram_w32(base + 0u, amb);
    ram_w32(base + 4u, dif);
    ram_w32(base + 8u, spc);
    if (alpha <= 0.0f) alpha = 0.0f;
    else if (alpha >= 1.0f) alpha = 1.0f;
    ram_w8(base + 12u, (uint8_t)(int32_t)(255.0f * alpha));
}

extern "C" void hle_HSD_StateSetColor(CPU* c) {
    do_hsd_state_set_color(ram_r32(c->r[3]), ram_r32(c->r[4]), ram_r32(c->r[5]), (float)c->f[1].d);
}

extern "C" void hle_HSD_StateSetShininess(CPU* c) {
    uint32_t u;
    float f = (float)c->f[1].d;
    memcpy(&u, &f, 4);
    ram_w32(0x8031D198u + 16u, u);
}

extern "C" void hle_GXLoadLightObjImm(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t lobj = c->r[3];
    const uint32_t id = c->r[4];
    const uint32_t idx = (id ? (31u - (uint32_t)__builtin_clz(id)) : 0u) & 7u;
    const uint32_t addr = 0x600u + (idx << 4);
    uint8_t buf[64];
    memset(buf, 0, 12);
    memcpy(buf + 12, phys_ptr(lobj + 12u), 52u);
#ifdef __vita__
    if (__builtin_expect(g_dtree_rec != nullptr || g_stree_rec != nullptr, 0)) {
        const int32_t nl = (int32_t)ram_r32(c->r[13] + (uint32_t)-21808);
        for (int32_t li = 0; li < nl && li < 8; li++) {
            const uint32_t lo = ram_r32(0x8031D268u + (uint32_t)li * 4u);
            if (lo != 0u && lobj == lo + 148u && ram_r32(lo + 144u) != 0u) {
                const uint32_t off = gp_dir_record_offset();
                if (off == 0xFFFFFFFFu) {
                    gp_dir_record_abort();
                } else if (g_dtree_rec != nullptr) {
                    g_dtree_rec->spec_patches.push_back({ g_dtree_spec_jobj, lo, off + 57u });
                } else if (g_stree_rec != nullptr) {
                    g_stree_rec->spec_patches.push_back({ g_stree_spec_jobj, lo, off + 57u });
                }
                break;
            }
        }
    }
#endif
    gp_emit_xf_block(addr, 16u, buf);
}

static inline void do_gx_set_alpha_compare(uint32_t gx, uint32_t comp0, uint8_t ref0, uint32_t op, uint32_t comp1, uint8_t ref1) {
    const uint32_t reg = 0xF3000000u | (uint32_t)ref0 | ((uint32_t)ref1 << 8) |
                         ((comp0 & 7u) << 16) | ((comp1 & 7u) << 19) | ((op & 3u) << 22);
    gp_emit_bp(reg);
    ram_w16(gx + 2u, 0);
}
extern "C" void hle_GXSetAlphaCompare(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_alpha_compare(gx_data_ptr(c), c->r[3], (uint8_t)c->r[4], c->r[5], c->r[6], (uint8_t)c->r[7]);
}

static inline void do_gx_set_blend_mode(uint32_t gx, uint32_t type, uint32_t src, uint32_t dst, uint32_t op) {
    uint32_t reg = ram_r32(gx + 464u);
    reg = (reg & 0xFFFF001Cu) |
          (type & 1u) |
          ((type == 2u) ? 2u : 0u) |
          ((type == 3u) ? 0x800u : 0u) |
          ((dst & 7u) << 5) |
          ((src & 7u) << 8) |
          ((op & 0xFu) << 12);
    gp_emit_bp(reg);
    ram_w32(gx + 464u, reg);
    ram_w16(gx + 2u, 0);
}
extern "C" void hle_GXSetBlendMode(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_blend_mode(gx_data_ptr(c), c->r[3], c->r[4], c->r[5], c->r[6]);
}

static inline void do_gx_set_color_update(uint32_t gx, uint32_t en) {
    const uint32_t reg = (ram_r32(gx + 464u) & 0xFFFFFFF7u) | ((en & 1u) << 3);
    gp_emit_bp(reg);
    ram_w32(gx + 464u, reg);
    ram_w16(gx + 2u, 0);
}
extern "C" void hle_GXSetColorUpdate(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_color_update(gx_data_ptr(c), c->r[3]);
}

static inline void do_gx_set_alpha_update(uint32_t gx, uint32_t en) {
    const uint32_t reg = (ram_r32(gx + 464u) & 0xFFFFFFEFu) | ((en & 1u) << 4);
    gp_emit_bp(reg);
    ram_w32(gx + 464u, reg);
    ram_w16(gx + 2u, 0);
}
extern "C" void hle_GXSetAlphaUpdate(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_alpha_update(gx_data_ptr(c), c->r[3]);
}

static inline void do_gx_set_zmode(uint32_t gx, uint32_t cmp_en, uint32_t func, uint32_t upd_en) {
    const uint32_t reg = (ram_r32(gx + 472u) & 0xFFFFFFE0u) | (cmp_en & 1u) | ((func & 7u) << 1) | ((upd_en & 1u) << 4);
    gp_emit_bp(reg);
    ram_w32(gx + 472u, reg);
    ram_w16(gx + 2u, 0);
}
extern "C" void hle_GXSetZMode(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_zmode(gx_data_ptr(c), c->r[3], c->r[4], c->r[5]);
}

static inline void do_gx_set_zcomp_loc(uint32_t gx, uint32_t before) {
    const uint32_t reg = (ram_r32(gx + 476u) & 0xFFFFFFBFu) | ((before & 1u) << 6);
    ram_w32(gx + 476u, reg);
    gp_emit_bp(reg);
    ram_w16(gx + 2u, 0);
}
extern "C" void hle_GXSetZCompLoc(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_zcomp_loc(gx_data_ptr(c), c->r[3]);
}

static inline void do_gx_set_dither(uint32_t gx, uint32_t en) {
    const uint32_t reg = (ram_r32(gx + 464u) & 0xFFFFFFFBu) | ((en & 1u) << 2);
    gp_emit_bp(reg);
    ram_w32(gx + 464u, reg);
    ram_w16(gx + 2u, 0);
}
extern "C" void hle_GXSetDither(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_dither(gx_data_ptr(c), c->r[3]);
}

static inline void do_gx_set_dst_alpha(uint32_t gx, uint32_t en, uint8_t alpha) {
    const uint32_t reg = (ram_r32(gx + 468u) & 0xFFFFFE00u) | ((en & 1u) << 8) | (uint32_t)alpha;
    gp_emit_bp(reg);
    ram_w32(gx + 468u, reg);
    ram_w16(gx + 2u, 0);
}
extern "C" void hle_GXSetDstAlpha(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_gx_set_dst_alpha(gx_data_ptr(c), c->r[3], (uint8_t)c->r[4]);
}

static inline void do_hsd_state_set_blend_mode(CPU* c, uint32_t type, uint32_t src, uint32_t dst, uint32_t op) {
    const uint32_t r13 = c->r[13];
    if (ram_r32(r13 + (uint32_t)-21904) == type &&
        ram_r32(r13 + (uint32_t)-21908) == src &&
        ram_r32(r13 + (uint32_t)-21912) == dst &&
        ram_r32(r13 + (uint32_t)-21916) == op) return;
    do_gx_set_blend_mode(gx_data_ptr(c), type, src, dst, op);
    ram_w32(r13 + (uint32_t)-21904, type);
    ram_w32(r13 + (uint32_t)-21908, src);
    ram_w32(r13 + (uint32_t)-21912, dst);
    ram_w32(r13 + (uint32_t)-21916, op);
}

extern "C" void hle_HSD_StateSetBlendMode(CPU* c) {
#ifdef __vita__
    sync_dirty_hsd_state(c);
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_blend_mode(c, c->r[3], c->r[4], c->r[5], c->r[6]);
}

static inline void do_hsd_state_set_zmode(CPU* c, uint32_t cmp_en, uint32_t func, uint32_t upd_en) {
    const uint32_t r13 = c->r[13];
    const uint8_t ce = cmp_en ? 1u : 0u;
    const uint8_t ue = upd_en ? 1u : 0u;
    if (ram_r8(r13 + (uint32_t)-21920) == ce &&
        ram_r32(r13 + (uint32_t)-21924) == func &&
        ram_r8(r13 + (uint32_t)-21928) == ue) return;
    do_gx_set_zmode(gx_data_ptr(c), ce, func, ue);
    ram_w8(r13 + (uint32_t)-21920, ce);
    ram_w32(r13 + (uint32_t)-21924, func);
    ram_w8(r13 + (uint32_t)-21928, ue);
}

extern "C" void hle_HSD_StateSetZMode(CPU* c) {
#ifdef __vita__
    sync_dirty_hsd_state(c);
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_zmode(c, c->r[3], c->r[4], c->r[5]);
}

static inline void do_hsd_state_set_alpha_compare(CPU* c, uint32_t c0, uint8_t r0, uint32_t op, uint32_t c1, uint8_t r1) {
    const uint32_t r13 = c->r[13];
    if (ram_r32(r13 + (uint32_t)-21932) == c0 &&
        ram_r8(r13 + (uint32_t)-21936) == r0 &&
        ram_r32(r13 + (uint32_t)-21940) == op &&
        ram_r32(r13 + (uint32_t)-21944) == c1 &&
        ram_r8(r13 + (uint32_t)-21946) == r1) return;
    do_gx_set_alpha_compare(gx_data_ptr(c), c0, r0, op, c1, r1);
    ram_w32(r13 + (uint32_t)-21932, c0);
    ram_w8(r13 + (uint32_t)-21936, r0);
    ram_w32(r13 + (uint32_t)-21940, op);
    ram_w32(r13 + (uint32_t)-21944, c1);
    ram_w8(r13 + (uint32_t)-21946, r1);
}

extern "C" void hle_HSD_StateSetAlphaCompare(CPU* c) {
#ifdef __vita__
    sync_dirty_hsd_state(c);
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_alpha_compare(c, c->r[3], (uint8_t)c->r[4], c->r[5], c->r[6], (uint8_t)c->r[7]);
}

static inline void do_hsd_state_set_color_update(CPU* c, uint32_t en) {
    const uint32_t addr = c->r[13] + (uint32_t)-21947;
    const uint8_t v = en ? 1u : 0u;
    if (ram_r8(addr) == v) return;
    do_gx_set_color_update(gx_data_ptr(c), v);
    ram_w8(addr, v);
}

extern "C" void hle_HSD_StateSetColorUpdate(CPU* c) {
#ifdef __vita__
    sync_dirty_hsd_state(c);
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_color_update(c, c->r[3]);
}

static inline void do_hsd_state_set_alpha_update(CPU* c, uint32_t en) {
    const uint32_t addr = c->r[13] + (uint32_t)-21948;
    const uint8_t v = en ? 1u : 0u;
    if (ram_r8(addr) == v) return;
    do_gx_set_alpha_update(gx_data_ptr(c), v);
    ram_w8(addr, v);
}

extern "C" void hle_HSD_StateSetAlphaUpdate(CPU* c) {
#ifdef __vita__
    sync_dirty_hsd_state(c);
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_alpha_update(c, c->r[3]);
}

static inline void do_hsd_state_set_dst_alpha(CPU* c, uint32_t en, uint8_t alpha) {
    const uint32_t r13 = c->r[13];
    const uint8_t v = en ? 1u : 0u;
    if (ram_r8(r13 + (uint32_t)-21949) == v && ram_r8(r13 + (uint32_t)-21950) == alpha) return;
    do_gx_set_dst_alpha(gx_data_ptr(c), v, alpha);
    ram_w8(r13 + (uint32_t)-21949, v);
    ram_w8(r13 + (uint32_t)-21950, alpha);
}

extern "C" void hle_HSD_StateSetDstAlpha(CPU* c) {
#ifdef __vita__
    sync_dirty_hsd_state(c);
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_dst_alpha(c, c->r[3], (uint8_t)c->r[4]);
}

static inline void do_hsd_state_set_zcomp_loc(CPU* c, uint32_t before) {
    const uint32_t addr = c->r[13] + (uint32_t)-21951;
    const uint8_t v = before ? 1u : 0u;
    if (ram_r8(addr) == v) return;
    do_gx_set_zcomp_loc(gx_data_ptr(c), v);
    ram_w8(addr, v);
}

extern "C" void hle_HSD_StateSetZCompLoc(CPU* c) {
#ifdef __vita__
    sync_dirty_hsd_state(c);
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_zcomp_loc(c, c->r[3]);
}

static inline void do_hsd_state_set_dither(CPU* c, uint32_t en) {
    const uint32_t addr = c->r[13] + (uint32_t)-21952;
    const uint8_t v = en ? 1u : 0u;
    if (ram_r8(addr) == v) return;
    do_gx_set_dither(gx_data_ptr(c), v);
    ram_w8(addr, v);
}

extern "C" void hle_HSD_StateSetDither(CPU* c) {
#ifdef __vita__
    sync_dirty_hsd_state(c);
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_dither(c, c->r[3]);
}

static inline void do_hsd_state_set_chan(CPU* c, uint32_t gx, uint32_t ch_ptr) {
    if (ch_ptr == 0u) return;
    const int32_t chan = (int32_t)ram_r32(ch_ptr + 4u);
    if (chan == 255) return;
    const uint32_t r13 = c->r[13];
    const uint32_t c3 = (uint32_t)chan & 3u;
    const uint32_t c1 = (uint32_t)chan & 1u;
    const uint32_t cache_base = 0x802A88E0u;
    const uint32_t cache_c1 = cache_base + c1 * 48u;

    const uint8_t enable = ram_r8(ch_ptr + 20u);
    const uint32_t amb_src = ram_r32(ch_ptr + 24u);
    if (enable != 0u && amb_src == 0u) {
        const uint32_t inv_addr = r13 + (uint32_t)-21864 + (c1 << 2);
        const uint32_t amb_col = ram_r32(ch_ptr + 12u);
        if (ram_r32(inv_addr) != 0u) {
            ram_w32(inv_addr, 0u);
            do_gx_set_chan_amb_color(gx, (int32_t)(c1 + 4u), amb_col);
            ram_w32(cache_c1 + 12u, amb_col);
        } else if (chan == 4 || chan == 5) {
            if (ram_r32(cache_c1 + 12u) != amb_col) {
                ram_w32(cache_c1 + 12u, amb_col);
                do_gx_set_chan_amb_color(gx, chan, amb_col);
            }
        } else if (chan == 0 || chan == 1) {
            const uint32_t cur = ram_r32(cache_c1 + 12u);
            if ((cur ^ amb_col) & 0xFFFFFF00u) {
                ram_w32(cache_c1 + 12u, (amb_col & 0xFFFFFF00u) | (cur & 0xFFu));
                do_gx_set_chan_amb_color(gx, chan, amb_col);
            }
        } else {
            const uint8_t a = ram_r8(ch_ptr + 15u);
            if (ram_r8(cache_c1 + 15u) != a) {
                ram_w8(cache_c1 + 15u, a);
                do_gx_set_chan_amb_color(gx, chan, amb_col);
            }
        }
    }

    const uint32_t mat_src = ram_r32(ch_ptr + 28u);
    if (mat_src == 0u) {
        const uint32_t inv_addr = r13 + (uint32_t)-21872 + (c1 << 2);
        const uint32_t mat_col = ram_r32(ch_ptr + 16u);
        if (ram_r32(inv_addr) != 0u) {
            ram_w32(inv_addr, 0u);
            do_gx_set_chan_mat_color(gx, (int32_t)(c1 + 4u), mat_col);
            ram_w32(cache_c1 + 16u, mat_col);
        } else if (chan == 4 || chan == 5) {
            if (ram_r32(cache_c1 + 16u) != mat_col) {
                ram_w32(cache_c1 + 16u, mat_col);
                do_gx_set_chan_mat_color(gx, chan, mat_col);
            }
        } else if (chan == 0 || chan == 1) {
            const uint32_t cur = ram_r32(cache_c1 + 16u);
            if ((cur ^ mat_col) & 0xFFFFFF00u) {
                ram_w32(cache_c1 + 16u, (mat_col & 0xFFFFFF00u) | (cur & 0xFFu));
                do_gx_set_chan_mat_color(gx, chan, mat_col);
            }
        } else {
            const uint8_t a = ram_r8(ch_ptr + 19u);
            if (ram_r8(cache_c1 + 19u) != a) {
                ram_w8(cache_c1 + 19u, a);
                do_gx_set_chan_mat_color(gx, chan, mat_col);
            }
        }
    }

    const uint32_t cache_c3 = cache_base + c3 * 48u;
    const uint32_t lmask = ram_r32(ch_ptr + 32u);
    const uint32_t dfn   = ram_r32(ch_ptr + 36u);
    const uint32_t afn   = ram_r32(ch_ptr + 40u);
    if (ram_r8(cache_c3 + 20u) == enable &&
        ram_r32(cache_c3 + 24u) == amb_src &&
        ram_r32(cache_c3 + 28u) == mat_src &&
        ram_r32(cache_c3 + 32u) == lmask &&
        ram_r32(cache_c3 + 36u) == dfn &&
        ram_r32(cache_c3 + 40u) == afn) {
        return;
    }

    do_gx_set_chan_ctrl(gx, chan, enable, amb_src, mat_src, lmask, dfn, afn);
    ram_w8(cache_c3 + 20u, enable);
    ram_w32(cache_c3 + 24u, amb_src);
    ram_w32(cache_c3 + 28u, mat_src);
    ram_w32(cache_c3 + 32u, lmask);
    ram_w32(cache_c3 + 36u, dfn);
    ram_w32(cache_c3 + 40u, afn);
    if (chan == 4 || chan == 5) {
        ram_w8(cache_c3 + 116u, enable);
        ram_w32(cache_c3 + 120u, amb_src);
        ram_w32(cache_c3 + 124u, mat_src);
        ram_w32(cache_c3 + 128u, lmask);
        ram_w32(cache_c3 + 132u, dfn);
        ram_w32(cache_c3 + 136u, afn);
    }
}

extern "C" void hle_HSD_StateSetChan(CPU* c) {
    do_hsd_state_set_chan(c, gx_data_ptr(c), c->r[3]);
}

static inline void do_hsd_state_disable_chan(uint32_t gx, int32_t chan) {
    const uint32_t c3 = (uint32_t)chan & 3u;
    const uint32_t slot = 0x802A88E0u + c3 * 48u;
    if (chan == 4 || chan == 5) {
        if (ram_r8(slot + 20u) == 0u && ram_r8(slot + 116u) == 0u) return;
        ram_w8(slot + 116u, 0u);
        ram_w8(slot + 20u, 0u);
        ram_w32(slot + 128u, 0u);
        ram_w32(slot + 32u, 0u);
        const uint32_t amb_src = ram_r32(slot + 24u);
        const uint32_t mat_src = ram_r32(slot + 28u);
        const uint32_t dfn = ram_r32(slot + 36u);
        const uint32_t afn = ram_r32(slot + 40u);
        ram_w32(slot + 120u, amb_src);
        ram_w32(slot + 124u, mat_src);
        ram_w32(slot + 132u, dfn);
        ram_w32(slot + 136u, afn);
        do_gx_set_chan_ctrl(gx, chan, 0u, amb_src, mat_src, 0u, dfn, afn);
    } else {
        if (ram_r8(slot + 20u) == 0u) return;
        ram_w8(slot + 20u, 0u);
        ram_w32(slot + 32u, 0u);
        do_gx_set_chan_ctrl(gx, chan, 0u, ram_r32(slot + 24u), ram_r32(slot + 28u), 0u,
                            ram_r32(slot + 36u), ram_r32(slot + 40u));
    }
}

extern "C" void hle_HSD_StateDisableChan(CPU* c) {
    do_hsd_state_disable_chan(gx_data_ptr(c), (int32_t)c->r[3]);
}

static inline void do_hsd_state_set_num_chans(CPU* c, uint32_t gx, uint32_t n) {
    const uint32_t addr = c->r[13] + (uint32_t)-21876;
    if (ram_r32(addr) == n) return;
    do_gx_set_num_chans(gx, n);
    ram_w32(addr, n);
}

extern "C" void hle_HSD_StateSetNumChans(CPU* c) {
    do_hsd_state_set_num_chans(c, gx_data_ptr(c), c->r[3]);
}

static inline void do_hsd_state_set_num_tex_gens_gx(CPU* c, uint32_t gx) {
    const uint32_t addr = c->r[13] + (uint32_t)-21880;
    const uint32_t n = ram_r32(addr) & 0xFFu;
    ram_w32(gx + 516u, (ram_r32(gx + 516u) & 0xFFFFFFF0u) | n);
    gp_emit_xf1(0x103Fu, n);
    ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 4u);
    ram_w32(addr, 0u);
}

extern "C" void hle_HSD_StateSetNumTexGensGX(CPU* c) {
    do_hsd_state_set_num_tex_gens_gx(c, gx_data_ptr(c));
}

static inline void do_hsd_state_set_num_tev_stages_gx(CPU* c, uint32_t gx) {
    const uint32_t addr = c->r[13] + (uint32_t)-21856;
    const uint32_t n = (ram_r32(addr) & 0xFFu) - 1u;
    ram_w32(gx + 516u, (ram_r32(gx + 516u) & 0xFFFFC3FFu) | ((n & 0xFu) << 10));
    ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 4u);
    ram_w32(addr, 0u);
}

extern "C" void hle_HSD_StateSetNumTevStagesGX(CPU* c) {
    do_hsd_state_set_num_tev_stages_gx(c, gx_data_ptr(c));
}

static inline void do_hsd_state_set_tev_color_s10(uint32_t gx) {
    static const uint32_t kIds[4] = {1u, 2u, 3u, 0u};
    for (uint32_t i = 0; i < 4u; i++) {
        const uint32_t slot = 0x802A88B0u + i * 12u;
        if (ram_r32(slot + 8u) == 0u) continue;
        const uint32_t id = kIds[i];
        const uint32_t r = (uint32_t)(int32_t)(int16_t)ram_r16(slot + 0u) & 0x7FFu;
        const uint32_t g = (uint32_t)(int32_t)(int16_t)ram_r16(slot + 2u) & 0x7FFu;
        const uint32_t b = (uint32_t)(int32_t)(int16_t)ram_r16(slot + 4u) & 0x7FFu;
        const uint32_t a = (uint32_t)(int32_t)(int16_t)ram_r16(slot + 6u) & 0x7FFu;
        gp_emit_bp(((0xE0u + id * 2u) << 24) | (a << 12) | r);
        gp_emit_bp(((0xE1u + id * 2u) << 24) | (g << 12) | b);
        ram_w16(gx + 2u, 0u);
        ram_w32(slot + 8u, 0u);
    }
}

extern "C" void hle_HSD_StateSetTevColorS10(CPU* c) {
    do_hsd_state_set_tev_color_s10(gx_data_ptr(c));
}

static inline void do_hsd_state_set_chan_all(CPU* c, uint32_t gx, uint32_t rmode) {
    const uint32_t r13 = c->r[13];
    uint32_t diff_src = rmode & 3u;
    if (diff_src == 0u) diff_src = 1u;
    uint32_t alpha_src = rmode & 0x6000u;
    if (alpha_src == 0u) alpha_src = diff_src << 13;

    uint32_t has_spec = 0u, has_alpha = 0u;
    const uint32_t base = 0x802A8750u;

    if (rmode & 8u) {
        ram_w32(base + 32u, ram_r32(r13 + (uint32_t)-21800));
        do_hsd_state_set_chan(c, gx, base + 0u);
        has_spec = 1u;
        const int32_t nlights = (int32_t)ram_r32(r13 + (uint32_t)-21808);
        if (nlights > 0) {
            const float shin = rd_f32(0x8031D198u + 16u);
            c->r[1] -= 32u;
            const uint32_t col_tmp = c->r[1] + 8u;
            for (int32_t i = 0; i < nlights; i++) {
                const uint32_t lobj = ((uint32_t)i < 8u) ? ram_r32(0x8031D268u + (uint32_t)i * 4u) : 0u;
                if (lobj != 0u) {
                    ram_w32(col_tmp, ram_r32(lobj + 16u));
                    c->r[3] = lobj;
                    c->r[4] = col_tmp;
                    c->f[1].d = (double)shin;
                    fn_800EF408(c);
                }
            }
            c->r[1] += 32u;
        }
    }

    if (rmode & 4u) {
        // Inline HSD_LObjGetCurrentByType(0x100): 0x100 -> slot 8 at 0x8031D268 + 32
        const uint32_t lobj = ram_r32(0x8031D288u);
        if (lobj != 0u && (ram_r16(lobj + 8u) & 4u)) {
            // Inline HSD_ColorMul(0x8031D198, lobj+16, base+48+12)
            const uint32_t dst = base + 48u + 12u;
            for (uint32_t k = 0; k < 4u; k++) {
                const uint32_t a = ram_r8(0x8031D198u + k);
                const uint32_t b = ram_r8(lobj + 16u + k);
                ram_w8(dst + k, (uint8_t)((a * b) / 255u));
            }
        } else {
            ram_w32(base + 48u + 12u, ram_r32(r13 + (uint32_t)-24760));
        }
        ram_w32(base + 48u + 28u, (diff_src >> 1) & 1u);
        ram_w32(base + 48u + 32u, ram_r32(r13 + (uint32_t)-21804));
        do_hsd_state_set_chan(c, gx, base + 48u);

        if (alpha_src & 0x4000u) {
            ram_w32(base + 96u + 4u, 3u);
            has_alpha = 1u;
            do_hsd_state_set_chan(c, gx, base + 144u);
        } else {
            ram_w32(base + 96u + 4u, 2u);
        }
        const uint32_t amask = ram_r32(r13 + (uint32_t)-21792);
        ram_w32(base + 96u + 32u, amask);
        const uint8_t amb_a = (lobj != 0u && (ram_r16(lobj + 8u) & 0x10u)) ? ram_r8(lobj + 19u) : 0u;
        if (amask != 0u) {
            ram_w8(base + 96u + 20u, 1u);
            ram_w8(base + 96u + 19u, 0xFFu);
            ram_w8(base + 96u + 15u, amb_a);
        } else {
            ram_w8(base + 96u + 20u, 0u);
            ram_w8(base + 96u + 19u, amb_a);
        }
        do_hsd_state_set_chan(c, gx, base + 96u);
    } else {
        ram_w32(base + 192u + 28u, (diff_src >> 1) & 1u);
        do_hsd_state_set_chan(c, gx, base + 192u);
        ram_w32(base + 240u + 28u, (alpha_src >> 14) & 1u);
        do_hsd_state_set_chan(c, gx, base + 240u);
    }

    if (has_spec != 0u) {
        if (has_alpha == 0u) do_hsd_state_disable_chan(gx, 3);
        do_hsd_state_set_num_chans(c, gx, 2u);
    } else if (has_alpha != 0u) {
        do_hsd_state_disable_chan(gx, 1);
        do_hsd_state_set_num_chans(c, gx, 2u);
    } else {
        do_hsd_state_disable_chan(gx, 5);
        do_hsd_state_set_num_chans(c, gx, 1u);
    }
}

extern "C" void hle_HSD_StateSetChanAll(CPU* c) {
    do_hsd_state_set_chan_all(c, gx_data_ptr(c), c->r[3]);
}

static inline void do_hsd_state_set_render_mode(CPU* c, uint32_t rmode, uint32_t pe) {
    const uint32_t gx = gx_data_ptr(c);
    if (ram_r32(c->r[13] + (uint32_t)-21856) == 0u) {
        const uint32_t stage = do_hsd_state_assign_tev(c);
        do_gx_set_tev_order(gx, stage, 0xFFu, 0xFFu, 4u);
        const uint32_t c_addr = gx + 304u + (stage << 2);
        const uint32_t a_addr = gx + 368u + (stage << 2);
        const uint32_t base = 0x802A7FD8u + (4u << 2);
        const uint32_t c_val = ram_r32(stage == 0u ? base : (base + 20u));
        const uint32_t a_val = ram_r32(stage == 0u ? (base + 40u) : (base + 60u));
        const uint32_t c_reg = (ram_r32(c_addr) & 0xFF000000u) | (c_val & 0xFFFFFFu);
        const uint32_t a_reg = (ram_r32(a_addr) & 0xFF000000u) | (a_val & 0xFFFFF0u);
        ram_w32(c_addr, c_reg);
        ram_w32(a_addr, a_reg);
        gp_emit_bp(c_reg);
        gp_emit_bp(a_reg);
        ram_w16(gx + 2u, 0u);
    }

    if (pe != 0u) {
        const uint8_t pf = ram_r8(pe + 0u);
        do_hsd_state_set_color_update(c, pf & 1u);
        do_hsd_state_set_alpha_update(c, pf & 2u);
        do_hsd_state_set_dst_alpha(c, pf & 4u, ram_r8(pe + 3u));
        do_hsd_state_set_blend_mode(c, ram_r8(pe + 4u), ram_r8(pe + 5u), ram_r8(pe + 6u), ram_r8(pe + 7u));
        do_hsd_state_set_zmode(c, pf & 0x10u, ram_r8(pe + 8u), pf & 0x20u);
        do_hsd_state_set_zcomp_loc(c, pf & 8u);
        do_hsd_state_set_alpha_compare(c, ram_r8(pe + 9u), ram_r8(pe + 1u), ram_r8(pe + 10u), ram_r8(pe + 11u), ram_r8(pe + 2u));
        do_hsd_state_set_dither(c, pf & 0x40u);
    } else {
        do_hsd_state_set_color_update(c, 1u);
        do_hsd_state_set_alpha_update(c, 0u);
        do_hsd_state_set_dst_alpha(c, 0u, 0u);
        do_hsd_state_set_blend_mode(c, (rmode >> 30) & 1u, 4u, 5u, 15u);
        const uint32_t zfunc = (rmode & 0x08000000u) ? 7u : 3u;
        const uint32_t zupd  = ((rmode >> 29) & 1u) ^ 1u;
        do_hsd_state_set_zmode(c, 1u, zfunc, zupd);
        if (!(rmode & 0x20000000u) && (rmode & 0x40000000u)) {
            do_hsd_state_set_zcomp_loc(c, 0u);
            do_hsd_state_set_alpha_compare(c, 4u, 0u, 0u, 4u, 0u);
        } else {
            do_hsd_state_set_zcomp_loc(c, 1u);
            do_hsd_state_set_alpha_compare(c, 7u, 0u, 0u, 7u, 0u);
        }
        do_hsd_state_set_dither(c, 0u);
    }

    do_hsd_state_set_tev_color_s10(gx);
    do_hsd_state_set_num_tev_stages_gx(c, gx);
    do_hsd_state_set_num_tex_gens_gx(c, gx);
    do_hsd_state_set_chan_all(c, gx, rmode);
}

extern "C" void hle_HSD_StateSetRenderMode(CPU* c) {
#ifdef __vita__
    sync_dirty_hsd_state(c);
    mobj_cache_invalidate();
#endif
    do_hsd_state_set_render_mode(c, c->r[3], c->r[4]);
}

static inline void do_hsd_mobj_setup_tev(CPU* c, uint32_t mobj, uint32_t tobj, uint32_t rendermode) {
    (void)rendermode;
    const uint32_t tev = ram_r32(mobj + 24u);
    if (__builtin_expect(tev == 0u, 0)) {
        c->r[3] = c->r[13] + (uint32_t)-24736;
        c->r[4] = 0x31Eu;
        c->r[5] = 0x802A8B50u;
        fn_801125DC(c);
    }
    do_hsd_state_set_tev(c, ram_r32(mobj + 24u), ram_r32(mobj + 28u));
    do_hsd_tobj_setup_tev(c, tobj);
}

extern "C" void hle_HSD_MObjSetupTev(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    do_hsd_mobj_setup_tev(c, c->r[3], c->r[4], c->r[5]);
}

static inline void do_hsd_mobj_disp(CPU* c, uint32_t mobj) {
#ifdef __vita__
    const bool prof = g_jp_active;
    const uint64_t t_m0 = prof ? sceKernelGetProcessTimeWide() : 0u;
    const uint32_t r13 = c->r[13];
    if (__builtin_expect(!g_dctx.valid, 0)) {
        g_dctx.cur_frame  = gx_frames_submitted();
        g_dctx.gx         = gx_data_ptr(c);
        g_dctx.lmask_be   = raw32(r13 + (uint32_t)-21804);
        g_dctx.amask_be   = raw32(r13 + (uint32_t)-21792);
        g_dctx.amblobj_be = raw32(0x8031D288u);
        g_dctx.amblobj    = bswap32(g_dctx.amblobj_be);
        g_dctx.amb_col_be = (g_dctx.amblobj != 0u) ? raw32(g_dctx.amblobj + 16u) : 0u;
        g_dctx.amb_fl_be  = (g_dctx.amblobj != 0u) ? raw16(g_dctx.amblobj + 8u) : 0u;
        g_dctx.shadow_be  = raw32(r13 + (uint32_t)-21836);
        g_dctx.toon_be    = raw32(r13 + (uint32_t)-21840);
        g_dctx.spec_lmask_be = raw32(r13 + (uint32_t)-21800);
        g_dctx.nlights_be = raw32(r13 + (uint32_t)-21808);
        {
            const int32_t nl = (int32_t)bswap32(g_dctx.nlights_be);
            bool hs = false;
            uint32_t slh = 0x811C9DC5u ^ g_dctx.spec_lmask_be ^ g_dctx.nlights_be;
            uint32_t slh_meta = slh;
            for (int32_t li = 0; li < nl && li < 8; li++) {
                const uint32_t lo = ram_r32(0x8031D268u + (uint32_t)li * 4u);
                slh = (slh ^ lo) * 16777619u;
                slh_meta = (slh_meta ^ lo) * 16777619u;
                if (lo != 0u) {
                    const uint8_t* const lp = g_mem + (lo & 0x01FFFFFFu);
                    const uint32_t lspec = raw32_p(lp + 144u);
                    if (lspec != 0u) hs = true;
                    const uint32_t lf = (uint32_t)ram_r16(lo + 8u) & 0xFE7Fu;
                    const uint32_t lc = raw32_p(lp + 16u);
                    slh = (slh ^ lf) * 16777619u;
                    slh = (slh ^ lc) * 16777619u;
                    slh = (slh ^ lspec) * 16777619u;
                    slh_meta = (slh_meta ^ lf) * 16777619u;
                    slh_meta = (slh_meta ^ lc) * 16777619u;
                    slh_meta = (slh_meta ^ lspec) * 16777619u;
                    if (lspec != 0u) {
                        slh = (slh ^ raw32_p(lp + 60u)) * 16777619u;
                        slh = (slh ^ raw32_p(lp + 64u)) * 16777619u;
                        slh = (slh ^ raw32_p(lp + 68u)) * 16777619u;
                    }
                }
            }
            g_dctx.has_spec_light = hs;
            g_dctx.spec_lobj_hash = slh;
            g_dctx.spec_lobj_meta_hash = slh_meta;
        }
        const uint32_t cur_cobj = ram_r32(r13 + (uint32_t)-21780);
        const uint32_t ui_wrap  = ram_r32(0x803504F4u);
        g_dctx.is_ui_cam = (cur_cobj != 0u && ui_wrap >= 0x80000000u && ui_wrap + 0x64u <= 0x81800000u &&
                            cur_cobj == ram_r32(ui_wrap + 0x60u));
        g_dctx.valid      = g_in_disp_all;
    }
    const uint32_t gx = g_dctx.gx;

    const uint8_t* const mp_obj = g_mem + (mobj & 0x01FFFFFFu);
    const uint32_t mcls_be   = raw32_p(mp_obj + 0u);
    const uint32_t rmode_be  = raw32_p(mp_obj + 4u);
    const uint32_t tobj0_be  = raw32_p(mp_obj + 8u);
    const uint32_t mat_be    = raw32_p(mp_obj + 12u);
    const uint32_t pe0_be    = raw32_p(mp_obj + 16u);
    const uint32_t tev0_be   = raw32_p(mp_obj + 24u);
    const uint32_t tevreg0_be = raw32_p(mp_obj + 28u);

    const uint32_t set = (((mobj >> 5) * 2654435761u) >> 22) & (kMObjSets - 1u);
    uint32_t* const tags = g_mobj_tags[set];
    int32_t hit_way = -1;
    MObjEntry* ce_ptr = nullptr;
    if (__builtin_expect(mobj == g_last_mobj_ptr && g_last_mobj_ent != nullptr, 0)) {
        ce_ptr = g_last_mobj_ent;
        hit_way = (int32_t)(ce_ptr - (g_mobj_entries + set * kMObjWays));
    } else if (tags[0] == mobj) { hit_way = 0; ce_ptr = &g_mobj_entries[set * kMObjWays + 0]; }
    else if (tags[1] == mobj)   { hit_way = 1; ce_ptr = &g_mobj_entries[set * kMObjWays + 1]; }
    else if (tags[2] == mobj)   { hit_way = 2; ce_ptr = &g_mobj_entries[set * kMObjWays + 2]; }
    else if (tags[3] == mobj)   { hit_way = 3; ce_ptr = &g_mobj_entries[set * kMObjWays + 3]; }

    const bool bypass_spec_mobj = ((rmode_be & 0x08000000u) != 0u) &&
                                  (g_dtree_rec != nullptr || g_stree_rec != nullptr);
    if (__builtin_expect(!bypass_spec_mobj && ce_ptr != nullptr && g_stree_rec == nullptr && g_dtree_rec == nullptr &&
                         (g_vita_direct_ok == 0u || g_gp_len != 0u), 0)) {
        gp_dir_reserve(64u);
    }
    if (__builtin_expect(!bypass_spec_mobj && ce_ptr != nullptr && g_vita_direct_ok != 0u && g_gp_len == 0u, 1)) {
        MObjEntry& ce = *ce_ptr;
        if (__builtin_expect(ce.mcls_be == mcls_be && ce.rmode_be == rmode_be && ce.mat_be_ptr == mat_be &&
                             ce.tobj0_be == tobj0_be && ce.pe0_be == pe0_be && ce.tev0_be == tev0_be &&
                             ce.lmask_be == g_dctx.lmask_be && ce.amask_be == g_dctx.amask_be &&
                             ce.amblobj_be == g_dctx.amblobj_be &&
                             (g_dctx.amblobj == 0u || (ce.amb_col_be == g_dctx.amb_col_be && ce.amb_fl_be == g_dctx.amb_fl_be)), 1)) {
            // Big-endian bit masks: bswap32(0x8)=0x08000000, bswap32(0x04000000)=0x00000004, bswap32(0x1000)=0x00100000
            bool ok = true;
            if (__builtin_expect((rmode_be & 0x00000004u) != 0u && g_dctx.shadow_be != 0u, 0)) ok = false;
            if (ok && __builtin_expect((rmode_be & 0x00100000u) != 0u && g_dctx.toon_be != 0u, 0)) ok = false;

            const bool live_aobj = (ce.has_aobj != 0u) || (raw32_p(mp_obj + 20u) != 0u);
            const bool is_spec = (rmode_be & 0x08000000u) != 0u;
            const bool is_static_world = (ok && !g_dctx.is_ui_cam && !live_aobj && tev0_be == 0u);
            bool same_frame_validated = (is_static_world && ce.val_seen_frame == g_dctx.cur_frame);
            if (same_frame_validated && is_spec) {
                const MObjVal& cv_sp = g_mobj_vals[set * kMObjWays + (uint32_t)hit_way];
                if (cv_sp.spec_lmask_be != g_dctx.spec_lmask_be ||
                    cv_sp.nlights_be != g_dctx.nlights_be ||
                    cv_sp.mat_be_4 != raw32_p(g_mem + ((cv_sp.mat + 16u) & 0x01FFFFFFu))) {
                    same_frame_validated = false;
                }
            }
            const bool deep_check = !same_frame_validated && (g_dctx.is_ui_cam || live_aobj || ((((mobj >> 5) + g_dctx.cur_frame) & 15u) == 0u));
            if (ok && ce.pkt_hash != g_active_pkt_hash) {
                __builtin_prefetch(g_mobj_pool + ce.pool_off, 0, 1);
            }
            if (ok && !same_frame_validated) {
                const MObjVal& cv = g_mobj_vals[set * kMObjWays + (uint32_t)hit_way];
                const uint8_t* const mp_mat = g_mem + (cv.mat & 0x01FFFFFFu);
#ifdef __ARM_NEON
                {
                    const uint32x4_t m_cur = vld1q_u32(reinterpret_cast<const uint32_t*>(mp_mat));
                    const uint32x4_t m_ref = vld1q_u32(cv.mat_be);
                    const uint32x4_t diff  = veorq_u32(m_cur, m_ref);
                    const uint32x2_t d2    = vorr_u32(vget_low_u32(diff), vget_high_u32(diff));
                    if ((vget_lane_u32(d2, 0) | vget_lane_u32(d2, 1)) != 0u) ok = false;
                }
#else
                if (cv.mat_be[0] != raw32_p(mp_mat + 0u) || cv.mat_be[1] != raw32_p(mp_mat + 4u) ||
                    cv.mat_be[2] != raw32_p(mp_mat + 8u) || cv.mat_be[3] != raw32_p(mp_mat + 12u)) {
                    ok = false;
                }
#endif
                // Always validate custom TEV chains (rare in 3D world, common on dynamic UI buttons).
                if (ok && cv.tev0 != 0u) {
                    bool tev_ok = false;
                    if (hash_tev_chain(cv.tev0, tev_ok) != cv.tev0_hash || !tev_ok) ok = false;
                }
                if (ok && __builtin_expect(is_spec, 0)) {
                    if (cv.mat_be_4 != raw32_p(mp_mat + 16u) ||
                        cv.spec_lmask_be != raw32(r13 + (uint32_t)-21800) ||
                        cv.nlights_be != raw32(r13 + (uint32_t)-21808)) ok = false;
                }
                if (ok && pe0_be != 0u) {
                    const uint8_t* const mp_pe = g_mem + (cv.pe0 & 0x01FFFFFFu);
                    if (cv.pe_be[0] != raw32_p(mp_pe) || cv.pe_be[1] != raw32_p(mp_pe + 4u) || cv.pe_be[2] != raw32_p(mp_pe + 8u)) ok = false;
                }
                // Always check core dynamic texture/TLUT pointers every frame (eye/mouth swaps, TV CRT);
                // skip cold static metadata & 48-byte tmtx hash on non-animated world materials (!live_aobj)
                // between periodic deep checks (every 16 frames).
                if (ok && ce.n_tobj > 0u) {
                    if (!deep_check) {
                        for (uint8_t i = 0; i < ce.n_tobj; i++) {
                            const uint8_t* const tp = g_mem + (cv.tobj_ptr[i] & 0x01FFFFFFu);
                            const uint8_t* const ip = g_mem + (cv.im_ptr[i] & 0x01FFFFFFu);
                            if (raw32_p(tp + 88u) != cv.im_ptr_be[i] ||
                                tp[113u] != cv.img_idx[i] ||
                                raw32_p(ip) != cv.img_ptr_be[i] ||
                                raw32_p(ip + 4u) != cv.im_wh_be[i]) { ok = false; break; }
                            if (cv.tlut_ptr[i] != 0u) {
                                const uint8_t* const lp = g_mem + (cv.tlut_ptr[i] & 0x01FFFFFFu);
                                if (tp[112u] != cv.tlut_idx[i] ||
                                    raw32_p(lp) != cv.tlut_data_be[i]) { ok = false; break; }
                            }
                        }
                    } else {
                        for (uint8_t i = 0; i < ce.n_tobj; i++) {
                            const uint8_t* const tp = g_mem + (cv.tobj_ptr[i] & 0x01FFFFFFu);
                            const uint8_t* const ip = g_mem + (cv.im_ptr[i] & 0x01FFFFFFu);
                            if (raw32_p(tp + 8u) != cv.tobj_next_be[i] ||
                                raw32_p(tp + 12u) != cv.tobj_id_be[i] ||
                                raw32_p(tp + 16u) != cv.tobj_src_be[i] ||
                                raw32_p(tp + 64u) != cv.twrap_s_be[i] ||
                                raw32_p(tp + 68u) != cv.twrap_t_be[i] ||
                                raw32_p(tp + 72u) != cv.tobj_lod_be[i] ||
                                raw32_p(tp + 76u) != cv.tflags_be[i] ||
                                raw32_p(tp + 88u) != cv.im_ptr_be[i] ||
                                raw32_p(tp + 96u) != cv.tobj_tev_be[i] ||
                                raw32_p(tp + 104u) != cv.tobj_imlist_be[i] ||
                                raw32_p(tp + 108u) != cv.tobj_tllist_be[i] ||
                                tp[113u] != cv.img_idx[i] ||
                                raw32_p(ip) != cv.img_ptr_be[i] ||
                                raw32_p(ip + 4u) != cv.im_wh_be[i] ||
                                raw32_p(ip + 8u) != cv.im_fmt_be[i]) { ok = false; break; }
                            if (cv.tlut_ptr[i] != 0u) {
                                const uint8_t* const lp = g_mem + (cv.tlut_ptr[i] & 0x01FFFFFFu);
                                if (tp[112u] != cv.tlut_idx[i] ||
                                    raw32_p(tp + 92u) != cv.tlut_obj_be[i] ||
                                    raw32_p(lp) != cv.tlut_data_be[i] ||
                                    (raw32_p(lp + 4u) ^ raw32_p(lp + 12u)) != cv.tlut_meta_be[i]) { ok = false; break; }
                            }
                            if (quick_words_hash(tp + 116u, 12u) != cv.tmtx_hash[i]) { ok = false; break; }
                        }
                    }
                }
                if (ok && is_static_world) {
                    ce.val_seen_frame = g_dctx.cur_frame;
                    if (deep_check) ce.val_frame = g_dctx.cur_frame;
                }
            }
            if (__builtin_expect(ok, 1)) {
                const uint32_t cur_epoch = g_vita_shadow_epoch ^ (g_mobj_epoch * 0x9E3779B9u);
                g_last_mobj_ptr = mobj;
                g_last_mobj_ent = &ce;
                // Case A: GPU already holds this exact material packet!
                if (__builtin_expect(ce.pkt_hash == g_active_pkt_hash && g_active_pkt_epoch == cur_epoch &&
                                     (g_active_tevreg_dirty & ~(uint32_t)ce.tevreg_dirty) == 0u &&
                                     ((rmode_be & 0x08000000u) == 0u || g_active_spec_epoch == g_spec_epoch), 1)) {
                    raw_w32(r13 + (uint32_t)-21956, tobj0_be);
                    g_cur_tobj_cached_be = tobj0_be;
                    g_cur_tobj_cmask = ce.coord_mask;
                    if (__builtin_expect(tevreg0_be != 0u, 0)) {
                        g_active_tevreg_dirty |= do_hsd_state_set_tev_reg(c, bswap32(tevreg0_be));
                    }
                    if (__builtin_expect(prof, 0)) {
                        g_jp.n_mobj_hit++;
                        g_jp.t_mobj_hit += sceKernelGetProcessTimeWide() - t_m0;
                    }
                    return;
                }
                // Case B: Replay compact BP/XF stream in a single tight buffer-reserved pass!
                const uint32_t max_need = (uint32_t)ce.n_tlut * 10u + ((uint32_t)ce.n_bp + (uint32_t)ce.n_bp_ck) * 5u + 5u +
                                          (uint32_t)ce.n_xf1 * 15u + (uint32_t)ce.n_xfb * 69u;
                if (__builtin_expect(g_vita_dir_ptr == nullptr || g_vita_dir_ptr + max_need > g_vita_dir_end, 0)) {
                    if (!gp_dir_reserve(max_need)) goto slow_mobj_path;
                }
                uint8_t* p = g_vita_dir_ptr;
                if (__builtin_expect(ce.n_tlut > 0u, 0)) {
                    if (g_tlut_epoch != g_vita_shadow_epoch) {
                        g_tlut_valid = 0u;
                        g_tlut_epoch = g_vita_shadow_epoch;
                    }
                    for (uint8_t ti = 0; ti < ce.n_tlut; ti++) {
                        const uint8_t tn = ce.tlut_name[ti];
                        const uint32_t w4 = ce.tlut_w4[ti];
                        const uint32_t r0 = ce.tlut_r0[ti];
                        const uint32_t bit = 1u << tn;
                        if ((g_tlut_valid & bit) && g_tlut_w4[tn] == w4 && g_tlut_r0[tn] == r0) {
                            if (g_tlut_stamp_frame[tn] == g_dctx.cur_frame) {
                                continue;
                            }
                            const uint32_t lut_phys = (w4 & 0x1FFFFFu) << 5;
                            const uint32_t stamp = tlut_stamp_hash(lut_phys, r0);
                            g_tlut_stamp_frame[tn] = g_dctx.cur_frame;
                            if (g_tlut_stamp[tn] == stamp) continue;
                            g_tlut_stamp[tn] = stamp;
                        } else {
                            g_tlut_valid |= bit;
                            g_tlut_w4[tn] = w4; g_tlut_r0[tn] = r0;
                            g_tlut_stamp[tn] = 0xDEADBEEFu;
                            g_tlut_stamp_frame[tn] = g_dctx.cur_frame;
                        }
                        const uint32_t be4 = bswap32(w4), ber = bswap32(r0);
                        p[0] = 0x61u; memcpy(p + 1, &be4, 4);
                        p[5] = 0x61u; memcpy(p + 6, &ber, 4);
                        p += 10u;
                    }
                }
                const uint32_t* stream = g_mobj_pool + ce.pool_off;
                uint32_t* const bp_sh = g_vita_bp_shadow;
                // Regular BP writes (single-check sentinel shadow: 0xFFFFFFFFu = invalid)
                for (uint32_t i = 0, n = ce.n_bp; i < n; i++) {
                    const uint32_t word = *stream++;
                    const uint32_t reg = word >> 24;
                    const uint32_t val = word & 0xFFFFFFu;
                    if (bp_sh[reg] == val) continue;
                    bp_sh[reg] = val;
                    const uint32_t be = bswap32(word);
                    p[0] = 0x61u; memcpy(p + 1, &be, 4); p += 5u;
                }
                // TEV color/konst BP writes (0xE0..0xE7)
                if (__builtin_expect(ce.n_bp_ck > 0u, 0)) {
                    if (g_tev_ck_epoch != g_vita_shadow_epoch) {
                        g_tev_col_valid = 0; g_tev_kon_valid = 0; g_tev_ck_epoch = g_vita_shadow_epoch;
                    }
                    for (uint32_t i = 0, n = ce.n_bp_ck; i < n; i++) {
                        const uint32_t word = *stream++;
                        const uint32_t idx = (word >> 24) - 0xE0u;
                        const uint8_t bit = (uint8_t)(1u << idx);
                        const uint32_t val = word & 0xFFFFFFu;
                        if (val & 0x800000u) {
                            if ((g_tev_kon_valid & bit) && g_tev_kon_shadow[idx] == val) continue;
                            g_tev_kon_valid |= bit; g_tev_kon_shadow[idx] = val;
                        } else {
                            if ((g_tev_col_valid & bit) && g_tev_col_shadow[idx] == val) continue;
                            g_tev_col_valid |= bit; g_tev_col_shadow[idx] = val;
                        }
                        const uint32_t be = bswap32(word);
                        p[0] = 0x61u; memcpy(p + 1, &be, 4); p += 5u;
                    }
                }
                {
                    const uint32_t new_gm = (ram_r32(gx + 516u) & 0x0000C000u) | ce.gx_genmode;
                    ram_w32(gx + 516u, new_gm);
                    const uint32_t val = new_gm & 0xFFFFFFu;
                    if (bp_sh[0] != val) {
                        bp_sh[0] = val;
                        const uint32_t be = bswap32(new_gm);
                        p[0] = 0x61u; memcpy(p + 1, &be, 4); p += 5u;
                    }
                }
                for (uint32_t i = 0, n = ce.n_xf1; i < n; i++) {
                    const uint32_t addr = *stream++;
                    const uint32_t val  = *stream++;
                    if (addr == 0x1018u || addr == 0x1019u) {
                        const uint8_t cpreg = (addr == 0x1018u) ? 0x30u : 0x40u;
                        const uint32_t cw = cpreg >> 5;
                        const uint32_t cbit = 1u << (cpreg & 31u);
                        if (!((g_vita_cp_valid[cw] & cbit) && g_vita_cp_shadow[cpreg] == val)) {
                            g_vita_cp_valid[cw] |= cbit;
                            g_vita_cp_shadow[cpreg] = val;
                            const uint32_t cbe = bswap32(val);
                            p[0] = 0x08u; p[1] = cpreg; memcpy(p + 2, &cbe, 4); p += 6u;
                        }
                    }
                    if (addr >= 0x1000u && addr < 0x1060u) {
                        const uint32_t r = addr - 0x1000u;
                        const uint32_t w = r >> 5;
                        const uint32_t bit = 1u << (r & 31u);
                        if ((g_vita_xfr_valid[w] & bit) && g_vita_xfr_shadow[r] == val) continue;
                        g_vita_xfr_valid[w] |= bit; g_vita_xfr_shadow[r] = val;
                    }
                    const uint32_t hdr = bswap32(addr & 0xFFFFu);
                    const uint32_t be  = bswap32(val);
                    p[0] = 0x10u; memcpy(p + 1, &hdr, 4); memcpy(p + 5, &be, 4); p += 9u;
                }
                for (uint32_t i = 0, n = ce.n_xfb; i < n; i++) {
                    const uint32_t xhdr = *stream++;
                    const uint32_t xa = xhdr & 0xFFFFu;
                    const uint32_t cnt = xhdr >> 16;
                    const uint32_t* xdat = stream;
                    stream += cnt;
                    if (xa >= 0x1000u && xa < 0x1060u) {
                        memset(g_vita_xfr_valid, 0, sizeof(g_vita_xfr_valid));
                    }
                    if (xa >= 0x500u && xa < 0x560u && ((xa - 0x500u) % 12u) == 0u) {
                        const uint32_t ts = (xa - 0x500u) / 12u;
                        if (g_tmtx_epoch != g_vita_shadow_epoch) { g_tmtx_valid = 0u; g_tmtx_epoch = g_vita_shadow_epoch; }
                        const uint8_t bit = (uint8_t)(1u << ts);
                        if ((g_tmtx_valid & bit) && g_tmtx_cnt[ts] == (uint8_t)cnt && words_eq32(g_tmtx_words[ts], xdat, cnt)) continue;
                        memcpy(g_tmtx_words[ts], xdat, cnt * 4u);
                        g_tmtx_cnt[ts] = (uint8_t)cnt;
                        g_tmtx_valid |= bit;
                    } else if (xa >= 0x500u && xa < 0x560u) {
                        g_tmtx_valid = 0u;
                    }
                    const uint32_t hdr = bswap32(((cnt - 1u) << 16) | xa);
                    p[0] = 0x10u; memcpy(p + 1, &hdr, 4); memcpy(p + 5, xdat, cnt * 4u);
                    p += 5u + cnt * 4u;
                }
                g_vita_dir_ptr = p;
                memcpy(g_mem + ((gx + 464u) & 0x01FFFFFFu), ce.gx_pe_be, 16u);
                const uint32_t ds_cur = ram_r32(gx + 1268u);
                if (ds_cur & 5u) ram_w32(gx + 1268u, ds_cur & ~5u);
                raw_w32(r13 + (uint32_t)-21956, tobj0_be);
                g_cur_tobj_cached_be = tobj0_be;
                g_cur_tobj_cmask = ce.coord_mask;
                g_mobj_gx_stale = true;
                g_hsd_state_dirty = true;
                if (__builtin_expect(tevreg0_be != 0u, 0)) {
                    g_active_tevreg_dirty = do_hsd_state_set_tev_reg(c, bswap32(tevreg0_be));
                } else {
                    g_active_tevreg_dirty = 0u;
                }
                g_active_pkt_hash = ce.pkt_hash;
                g_active_pkt_epoch = cur_epoch;
                g_active_spec_epoch = g_spec_epoch;
                if (__builtin_expect(prof, 0)) {
                    g_jp.n_mobj_replay++;
                    g_jp.t_mobj_hit += sceKernelGetProcessTimeWide() - t_m0;
                }
                return;
            }
        }
    }

slow_mobj_path:
    g_cur_tobj_cached_be = 0xFFFFFFFFu;
    if (__builtin_expect(g_mobj_gx_stale, 0)) sync_gx_shadows_from_vita(gx);
    const uint32_t rmode = bswap32(rmode_be);
    const uint32_t tobj0 = bswap32(tobj0_be);
    const uint32_t mat   = bswap32(mat_be);
    const uint32_t pe0   = bswap32(pe0_be);
    const uint32_t tev0  = bswap32(tev0_be);
    uint8_t n_tobj = 0u;
    uint8_t coord_mask = 0u;
    uint32_t tobj_ptr[2] = {}, tobj_next_be[2] = {}, tobj_id_be[2] = {}, tobj_src_be[2] = {}, tobj_lod_be[2] = {};
    uint32_t tobj_tev_be[2] = {}, tobj_imlist_be[2] = {}, tobj_tllist_be[2] = {};
    uint32_t im_ptr[2] = {}, im_ptr_be[2] = {}, img_ptr_be[2] = {}, im_wh_be[2] = {}, im_fmt_be[2] = {};
    uint32_t tflags_be[2] = {}, twrap_s_be[2] = {}, twrap_t_be[2] = {}, tlut_obj_be[2] = {}, tlut_ptr[2] = {}, tlut_data_be[2] = {}, tlut_meta_be[2] = {}, tmtx_hash[2] = {};
    uint8_t tlut_idx[2] = {}, img_idx[2] = {};
    uint8_t has_aobj = (ram_r32(mobj + 20u) != 0u) ? 1u : 0u;
    bool tobj_ok = true;
    for (uint32_t ti = tobj0; ti != 0u; ti = ram_r32(ti + 8u)) {
        if (n_tobj >= 2u) { tobj_ok = false; break; }
        const uint32_t tf = ram_r32(ti + 76u);
        if ((tf & 0x8100010Fu) != 0u) { tobj_ok = false; break; }
        const uint32_t coord = tf & 0xFu;
        if (coord == 1u) coord_mask |= 3u;
        else if (coord == 2u) coord_mask |= 5u;
        const uint32_t im_be = raw32(ti + 88u);
        const uint32_t im = bswap32(im_be);
        if (im == 0u) { tobj_ok = false; break; }
        if (ram_r32(ti + 100u) != 0u) has_aobj = 1u;
        tobj_ptr[n_tobj] = ti;
        tobj_next_be[n_tobj] = raw32(ti + 8u);
        tobj_id_be[n_tobj] = raw32(ti + 12u);
        tobj_src_be[n_tobj] = raw32(ti + 16u);
        twrap_s_be[n_tobj] = raw32(ti + 64u);
        twrap_t_be[n_tobj] = raw32(ti + 68u);
        tobj_lod_be[n_tobj] = raw32(ti + 72u);
        im_ptr[n_tobj] = im;
        im_ptr_be[n_tobj] = im_be;
        tobj_tev_be[n_tobj] = raw32(ti + 96u);
        tobj_imlist_be[n_tobj] = raw32(ti + 104u);
        tobj_tllist_be[n_tobj] = raw32(ti + 108u);
        img_idx[n_tobj] = ram_r8(ti + 113u);
        tflags_be[n_tobj] = bswap32(tf);
        img_ptr_be[n_tobj] = raw32(im);
        im_wh_be[n_tobj] = raw32(im + 4u);
        im_fmt_be[n_tobj] = raw32(im + 8u);
        tmtx_hash[n_tobj] = quick_words_hash(phys_ptr(ti + 116u), 12u);
        const int32_t fmt = (int32_t)ram_r32(im + 8u);
        if (fmt >= 8 && fmt <= 10) {
            const uint8_t tidx = ram_r8(ti + 112u);
            const uint32_t tl = (tidx != 0xFFu)
                ? ram_r32(ram_r32(ti + 108u) + ((uint32_t)tidx << 2))
                : ram_r32(ti + 92u);
            if (tl == 0u) { tobj_ok = false; break; }
            tlut_idx[n_tobj] = tidx;
            tlut_obj_be[n_tobj] = raw32(ti + 92u);
            tlut_ptr[n_tobj] = tl;
            tlut_data_be[n_tobj] = raw32(tl);
            tlut_meta_be[n_tobj] = raw32(tl + 4u) ^ raw32(tl + 12u);
        }
        n_tobj++;
    }
    const bool no_shadow = ((rmode & 0x04000000u) == 0u || ram_r32(r13 + (uint32_t)-21836) == 0u);
    const bool no_toon   = ((rmode & 0x1000u) == 0u || ram_r32(r13 + (uint32_t)-21840) == 0u);
    bool tev_ok = true;
    const uint32_t tev0_hash = (tev0 != 0u) ? hash_tev_chain(tev0, tev_ok) : 0u;
    const bool dir_ok    = (g_vita_direct_ok != 0u && g_gp_len == 0u);
    const bool cls_ok    = (ram_r32(ram_r32(mobj) + 72u) == 0x800EC224u);
    const bool tgen_ok   = (ram_r32(r13 + (uint32_t)-21880) == 0u);
    const bool s10_ok    = (ram_r32(0x802A88B8u) == 0u && ram_r32(0x802A88C4u) == 0u &&
                            ram_r32(0x802A88D0u) == 0u && ram_r32(0x802A88DCu) == 0u);
    const bool cacheable = (dir_ok && no_shadow && no_toon && tev_ok && tobj_ok && cls_ok && tgen_ok && s10_ok);
    if (__builtin_expect(prof, 0)) {
        if (!cacheable) g_jp.m_uncache++;
        else if (hit_way >= 0) g_jp.m_val++;
        else if (tags[0] && tags[1] && tags[2] && tags[3]) g_jp.m_evict++;
    }

    MObjRecord rec{};
    bool do_rec = cacheable;
    if (do_rec) {
        g_hsd_state_dirty = false;
        fn_800EA540(c);
        do_hsd_state_invalidate_color_channel(r13);
        ram_w32(r13 + (uint32_t)-21880, 0u);
        g_mobj_rec = &rec;
    } else {
        sync_dirty_hsd_state(c);
    }
#else
    const uint32_t r13 = c->r[13];
    const uint32_t rmode = ram_r32(mobj + 4u);
    const uint32_t mat   = ram_r32(mobj + 12u);
    const uint32_t tobj0 = ram_r32(mobj + 8u);
#endif
    ram_w32(r13 + (uint32_t)-21856, 0u); // HSD_StateInitTev
    do_hsd_state_set_color(ram_r32(mat + 0u), ram_r32(mat + 4u), ram_r32(mat + 8u), rd_f32(mat + 12u));
    if (rmode & 8u) {
        ram_w32(0x8031D198u + 16u, ram_r32(mat + 16u));
    }

    uint32_t tobj = tobj0;
    uint32_t tail_link = 0u;
    if (rmode & 0x04000000u) {
        const uint32_t shadow = ram_r32(r13 + (uint32_t)-21836);
        if (shadow != 0u) {
            if (tobj == 0u) {
                tobj = shadow;
            } else {
                uint32_t cur = tobj;
                while (ram_r32(cur + 8u) != 0u) cur = ram_r32(cur + 8u);
                tail_link = cur + 8u;
                ram_w32(tail_link, shadow);
            }
        }
    }
    if (rmode & 0x1000u) {
        const uint32_t toon = ram_r32(r13 + (uint32_t)-21840);
        if (toon != 0u && ram_r32(toon + 88u) != 0u) {
            ram_w32(toon + 8u, tobj);
            tobj = toon;
        }
    }

    do_hsd_tobj_load_all(c, tobj);
    do_hsd_tobj_setup_tex_coord_gen(c, tobj);

    const uint32_t cls = ram_r32(mobj);
    const uint32_t setup_tev = ram_r32(cls + 72u);
    if (setup_tev == 0x800EC224u) {
        do_hsd_mobj_setup_tev(c, mobj, tobj, rmode);
    } else {
        c->r[3] = mobj;
        c->r[4] = tobj;
        c->r[5] = rmode;
        call_indirect(c, setup_tev);
    }

    do_hsd_state_set_render_mode(c, rmode, ram_r32(mobj + 16u));

    if (tail_link != 0u) {
        ram_w32(tail_link, 0u);
    }
#ifdef __vita__
    if (do_rec) {
        const uint32_t ds = ram_r32(gx + 1268u);
        if (ds & 1u) do_gx_set_su_tex_regs(gx);
        if (ds & 4u) do_gx_set_gen_mode(gx);
        if (ds & 5u) ram_w32(gx + 1268u, ds & ~5u);
        g_mobj_rec = nullptr;
        if (rec.overflow && prof) g_jp.m_ovf++;
        if (!rec.overflow && g_vita_direct_ok != 0u && g_gp_len == 0u) {
            uint32_t need_words = (uint32_t)rec.n_bp + (uint32_t)rec.n_bp_ck + (uint32_t)rec.n_xf1 * 2u;
            for (uint8_t i = 0; i < rec.n_xfb; i++) need_words += 1u + rec.xfb_cnt[i];

            uint32_t way;
            if (hit_way >= 0) {
                way = (uint32_t)hit_way;
            } else {
                way = kMObjWays;
                for (uint32_t w = 0; w < kMObjWays; w++) {
                    if (tags[w] == 0u) { way = w; break; }
                }
                if (way == kMObjWays) way = (g_mobj_rr[set]++) & (kMObjWays - 1u);
            }
            MObjEntry& dst = g_mobj_entries[set * kMObjWays + way];
            uint32_t poff;
            uint16_t pcap;
            if (hit_way >= 0 && need_words <= dst.pool_cap) {
                poff = dst.pool_off;
                pcap = dst.pool_cap;
            } else {
                if (g_mobj_pool_pos + need_words > kMObjPoolWords) {
                    memset(g_mobj_tags, 0, sizeof(g_mobj_tags));
                    g_mobj_pool_pos = 0u;
                    g_last_mobj_ptr = 0u;
                    g_last_mobj_ent = nullptr;
                    way = 0u;
                }
                poff = g_mobj_pool_pos;
                pcap = (uint16_t)need_words;
                g_mobj_pool_pos += need_words;
            }
            MObjEntry& ent = g_mobj_entries[set * kMObjWays + way];
            MObjVal&   val = g_mobj_vals[set * kMObjWays + way];
            ent.n_tlut = rec.n_tlut;
            ent.n_tobj = n_tobj;
            ent.n_bp = rec.n_bp;
            ent.n_bp_ck = rec.n_bp_ck;
            ent.n_xf1 = rec.n_xf1;
            ent.n_xfb = rec.n_xfb;
            ent.has_aobj = has_aobj;
            ent.tevreg_dirty = (tevreg0_be != 0u) ? tevreg_dirty_mask(bswap32(tevreg0_be)) : 0u;
            ent.coord_mask = coord_mask;
            ent.val_frame = (has_aobj == 0u && !g_dctx.is_ui_cam && tev0 == 0u) ? g_dctx.cur_frame : 0u;
            ent.val_seen_frame = ent.val_frame;
            ent.mcls_be = mcls_be;
            ent.rmode_be = rmode_be;
            ent.mat_be_ptr = mat_be;
            ent.tobj0_be = tobj0_be;
            ent.pe0_be = pe0_be;
            ent.tev0_be = tev0_be;
            ent.lmask_be = raw32(r13 + (uint32_t)-21804);
            ent.amask_be = raw32(r13 + (uint32_t)-21792);
            ent.amblobj_be = raw32(0x8031D288u);
            const uint32_t ambl = bswap32(ent.amblobj_be);
            ent.amb_col_be = (ambl != 0u) ? raw32(ambl + 16u) : 0u;
            ent.amb_fl_be  = (ambl != 0u) ? raw16(ambl + 8u) : 0u;

            val.mat = mat;
            val.pe0 = pe0;
            val.tev0 = tev0;
            val.tev0_hash = tev0_hash;
            for (int k = 0; k < 4; k++) val.mat_be[k] = raw32(mat + k * 4u);
            val.mat_be_4 = (rmode & 8u) ? raw32(mat + 16u) : 0u;
            val.spec_lmask_be = (rmode & 8u) ? raw32(r13 + (uint32_t)-21800) : 0u;
            val.nlights_be    = (rmode & 8u) ? raw32(r13 + (uint32_t)-21808) : 0u;
            if (pe0 != 0u) {
                val.pe_be[0] = raw32(pe0); val.pe_be[1] = raw32(pe0 + 4u); val.pe_be[2] = raw32(pe0 + 8u);
            }
            for (uint8_t i = 0; i < n_tobj; i++) {
                val.tobj_ptr[i] = tobj_ptr[i];
                val.tobj_next_be[i] = tobj_next_be[i];
                val.tobj_id_be[i] = tobj_id_be[i];
                val.tobj_src_be[i] = tobj_src_be[i];
                val.tobj_lod_be[i] = tobj_lod_be[i];
                val.tobj_tev_be[i] = tobj_tev_be[i];
                val.tobj_imlist_be[i] = tobj_imlist_be[i];
                val.tobj_tllist_be[i] = tobj_tllist_be[i];
                val.twrap_s_be[i] = twrap_s_be[i];
                val.twrap_t_be[i] = twrap_t_be[i];
                val.im_ptr[i] = im_ptr[i];
                val.im_ptr_be[i] = im_ptr_be[i];
                val.tflags_be[i] = tflags_be[i];
                val.img_ptr_be[i] = img_ptr_be[i];
                val.im_wh_be[i] = im_wh_be[i];
                val.im_fmt_be[i] = im_fmt_be[i];
                val.tlut_idx[i] = tlut_idx[i];
                val.img_idx[i] = img_idx[i];
                val.tlut_obj_be[i] = tlut_obj_be[i];
                val.tlut_ptr[i] = tlut_ptr[i];
                val.tlut_data_be[i] = tlut_data_be[i];
                val.tlut_meta_be[i] = tlut_meta_be[i];
                val.tmtx_hash[i] = tmtx_hash[i];
            }
            for (uint8_t i = 0; i < rec.n_tlut; i++) {
                ent.tlut_name[i] = rec.tlut_name[i];
                ent.tlut_w4[i] = rec.tlut_w4[i];
                ent.tlut_r0[i] = rec.tlut_r0[i];
            }
            memcpy(ent.gx_pe_be, g_mem + ((gx + 464u) & 0x01FFFFFFu), 16u);
            ent.gx_genmode = ram_r32(gx + 516u) & ~0x0000C000u;
            ent.pool_off   = poff;
            ent.pool_cap   = pcap;

            uint32_t* out = g_mobj_pool + poff;
            uint64_t h = 14695981039346656037ull;
            auto mix = [&](uint32_t v) { h = (h ^ v) * 1099511628211ull; };
            mix(ent.gx_genmode);
            for (uint8_t i = 0; i < rec.n_tlut; i++) { mix(rec.tlut_name[i]); mix(rec.tlut_w4[i]); mix(rec.tlut_r0[i]); }
            for (uint8_t i = 0; i < rec.n_bp; i++) { *out++ = rec.bp[i]; mix(rec.bp[i]); }
            for (uint8_t i = 0; i < rec.n_bp_ck; i++) { *out++ = rec.bp_ck[i]; mix(rec.bp_ck[i]); }
            for (uint8_t i = 0; i < rec.n_xf1; i++) {
                *out++ = rec.xf1_addr[i]; *out++ = rec.xf1_val[i];
                mix(rec.xf1_addr[i]); mix(rec.xf1_val[i]);
            }
            for (uint8_t i = 0; i < rec.n_xfb; i++) {
                const uint32_t xhdr = (rec.xfb_addr[i] & 0xFFFFu) | ((uint32_t)rec.xfb_cnt[i] << 16);
                *out++ = xhdr;
                mix(xhdr);
                for (uint8_t j = 0; j < rec.xfb_cnt[i]; j++) {
                    *out++ = rec.xfb_data[i][j];
                    mix(rec.xfb_data[i][j]);
                }
            }
            if (h == 0u) h = 1u;
            ent.pkt_hash = h;
            tags[way] = mobj;
            g_last_mobj_ptr = mobj;
            g_last_mobj_ent = &ent;
            g_cur_tobj_cached_be = tobj0_be;
            g_cur_tobj_cmask = coord_mask;
            g_active_pkt_hash = h;
            g_active_pkt_epoch = g_vita_shadow_epoch ^ (g_mobj_epoch * 0x9E3779B9u);
            g_active_tevreg_dirty = ent.tevreg_dirty;
            g_active_spec_epoch = g_spec_epoch;
        } else {
            g_active_pkt_hash = 0u;
            g_active_tevreg_dirty = 0u;
            g_last_mobj_ptr = 0u;
            g_last_mobj_ent = nullptr;
        }
    } else {
        g_active_pkt_hash = 0u;
        g_active_tevreg_dirty = 0u;
        g_last_mobj_ptr = 0u;
        g_last_mobj_ent = nullptr;
    }
    if (__builtin_expect(prof, 0)) {
        g_jp.n_mobj_miss++;
        g_jp.t_mobj_miss += sceKernelGetProcessTimeWide() - t_m0;
    }
#endif
}

extern "C" void hle_HSD_MObjDisp(CPU* c) {
    do_hsd_mobj_disp(c, c->r[3]);
}

extern "C" void hle_HSD_MtxScaledAdd(CPU* c) {
    const float w = (float)c->f[1].d;
    float a[12], b[12];
    mtx_load_be(c->r[3], a);
    mtx_load_be(c->r[4], b);
    uint32_t* dp = reinterpret_cast<uint32_t*>(phys_ptr(c->r[5]));
    for (int i = 0; i < 12; i++) {
        const float v = w * a[i] + b[i];
        uint32_t u;
        memcpy(&u, &v, 4);
        dp[i] = bswap32(u);
    }
}

#ifdef __vita__
static inline void load_vmtx_cached(uint32_t vmtx, float32x4_t& a0, float32x4_t& a1, float32x4_t& a2);

static inline uint16_t dtree_intern_bone(DynamicTreeEntry* e, uint32_t bj, uint8_t need_ib) {
    for (uint32_t i = 0; i < (uint32_t)e->bones.size(); i++) {
        if (e->bones[i].bj == bj && e->bones[i].need_ib == need_ib) return (uint16_t)i;
    }
    if (e->bones.size() >= 192u) { gp_dir_record_abort(); return 0u; }
    DynBone b{};
    b.bj = bj;
    b.need_ib = need_ib;
    if (need_ib) {
        const uint32_t ib_be = raw32(bj + 120u);
        const uint32_t ib_addr = bswap32(ib_be);
        if (ib_addr < 0x80000000u || ib_addr + 48u >= 0x81800000u) { gp_dir_record_abort(); return 0u; }
        b.ib_addr_be = ib_be;
        mtx_load_be(ib_addr, b.ib_le);
    }
    const uint16_t idx = (uint16_t)e->bones.size();
    e->bones.push_back(b);
    return idx;
}

static inline uint8_t dtree_intern_scale(DynamicTreeEntry* e, uint32_t jobj) {
    for (uint32_t i = 0; i < (uint32_t)e->scale_nodes.size(); i++) {
        if (e->scale_nodes[i] == jobj) return (uint8_t)i;
    }
    if (e->scale_nodes.size() >= 16u) { gp_dir_record_abort(); return 0xFFu; }
    const uint8_t idx = (uint8_t)e->scale_nodes.size();
    e->scale_nodes.push_back(jobj);
    return idx;
}

static inline void dtree_record_env_patch(DynamicTreeEntry* e, uint32_t jobj, bool has_scale, uint32_t env,
                                          uint32_t pos_off, uint32_t nrm_off, uint32_t tex_off) {
    if (!e || env == 0u) { gp_dir_record_abort(); return; }
    if (pos_off == 0xFFFFFFFFu && nrm_off == 0xFFFFFFFFu && tex_off == 0xFFFFFFFFu) return;
    const uint8_t sidx = has_scale ? dtree_intern_scale(e, jobj) : 0xFFu;
    const uint16_t w_start = (uint16_t)e->env_weights.size();
    const float w0 = rd_f32(env + 8u);
    if (w0 >= 1.0f) {
        const uint32_t bj = ram_r32(env + 4u);
        const uint16_t bi = dtree_intern_bone(e, bj, has_scale ? 1u : 0u);
        e->env_weights.push_back({ bi, 1.0f });
    } else {
        uint32_t guard = 0u;
        for (uint32_t pe = env; pe != 0u && guard < 16u; pe = ram_r32(pe), guard++) {
            const uint32_t bj = ram_r32(pe + 4u);
            const float w = rd_f32(pe + 8u);
            const uint16_t bi = dtree_intern_bone(e, bj, 1u);
            e->env_weights.push_back({ bi, w });
        }
    }
    const uint16_t w_count = (uint16_t)(e->env_weights.size() - w_start);
    if (w_count == 0u || e->env_weights.size() >= 4096u) { gp_dir_record_abort(); return; }
    e->env_patches.push_back({ pos_off, nrm_off, tex_off, w_start, w_count, sidx });
}
#endif
static inline void do_hsd_pobj_load_single_mtx(CPU* c, uint32_t pobj, uint32_t vmtx, uint32_t pmtx) {
    const uint32_t r13 = c->r[13];
    const uint32_t jobj = ram_r32(r13 + (uint32_t)-21724);
    const uint32_t mark = 0x8031D2C0u;
    uint32_t mask = 0u;
    if (ram_r32(mark + 0u) != jobj || ram_r32(mark + 4u) != 1u) mask |= 1u;
    const uint32_t ref_jobj = ram_r32(pobj + 20u);
    if (ram_r32(mark + 8u) != ref_jobj || ram_r32(mark + 12u) != 1u) mask |= 2u;
    if (mask == 0u) return;
#ifdef __vita__
    pmtx_cache_invalidate();
    const uint32_t gx = g_dctx.valid ? g_dctx.gx : gx_data_ptr(c);
    if (__builtin_expect(g_dtree_rec != nullptr, 0)) {
        if (g_vita_direct_ok == 0u || g_gp_len != 0u ||
            !((g_vita_dir_ptr != nullptr && g_vita_dir_ptr + 384u <= g_vita_dir_end) || gp_dir_reserve(384u))) {
            gp_dir_record_abort();
        }
    }
#else
    const uint32_t gx = gx_data_ptr(c);
#endif

    const uint32_t jflags = ram_r32(jobj + 20u);
    uint32_t nf = current_tobj_coord_mask(r13);
    if (jflags & 0x80u) nf |= 1u;
    const bool do_nrm = (nf & 1u) && (jflags & 0x80u);
    const bool do_tex = (nf & 1u) && (nf & 6u);

    const uint32_t stat_addr = 0x802AA34Cu;
#ifdef __vita__
    {
        const uint32_t cur_midx = (g_vita_xfr_valid[0] & (1u << 0x18u)) ? g_vita_xfr_shadow[0x18u] : ram_r32(gx + 128u);
        if ((cur_midx & 0x3Fu) != 0u ||
            g_vita_direct_ok == 0u || g_gp_len != 0u ||
            !(g_vita_cp_valid[0x30u >> 5] & (1u << (0x30u & 31u))) ||
            g_vita_cp_shadow[0x30u] != cur_midx ||
            !(g_vita_xfr_valid[0] & (1u << 0x18u)) ||
            g_vita_xfr_shadow[0x18u] != cur_midx) {
            if (__builtin_expect(g_mobj_gx_stale, 0)) sync_gx_shadows_from_vita(gx);
            do_gx_set_current_mtx(c, gx, 0u);
        }
    }
    g_env_xf_valid = false;
#else
    do_gx_set_current_mtx(c, gx, 0u);
#endif
    uint32_t stat_inc = 0u;
    auto emit_slot_nrm_tex = [&](const float m[12], uint32_t nrm_slot, uint32_t tex_slot,
                                 uint32_t* out_nrm_off, uint32_t* out_tex_off) {
        if (!(nf & 1u)) return;
        alignas(16) float nrm[12];
        const float d00 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
        const float d11 = m[4] * m[4] + m[5] * m[5] + m[6] * m[6];
        const float d22 = m[8] * m[8] + m[9] * m[9] + m[10] * m[10];
        const float d01 = m[0] * m[4] + m[1] * m[5] + m[2] * m[6];
        const float d02 = m[0] * m[8] + m[1] * m[9] + m[2] * m[10];
        const float d12 = m[4] * m[8] + m[5] * m[9] + m[6] * m[10];
        const float tol = 1e-4f * d00;
        const bool is_unif = (d00 > 1e-6f && fabsf(d11 - d00) < tol && fabsf(d22 - d00) < tol &&
                              fabsf(d01) < tol && fabsf(d02) < tol && fabsf(d12) < tol);
        const float* np = m;
        if (is_unif) {
            if (fabsf(d00 - 1.0f) >= 1e-4f) {
                const float inv = 1.0f / d00;
                nrm[0] = m[0] * inv; nrm[1] = m[1] * inv; nrm[2] = m[2] * inv; nrm[3] = 0.0f;
                nrm[4] = m[4] * inv; nrm[5] = m[5] * inv; nrm[6] = m[6] * inv; nrm[7] = 0.0f;
                nrm[8] = m[8] * inv; nrm[9] = m[9] * inv; nrm[10] = m[10] * inv; nrm[11] = 0.0f;
                np = nrm;
            }
        } else {
            if (!mtx_inv_xpose_f(m, nrm)) memcpy(nrm, m, sizeof(nrm));
            np = nrm;
        }
        if (do_nrm) {
#ifdef __vita__
            if (__builtin_expect(out_nrm_off != nullptr, 0)) {
                const uint32_t o = gp_dir_record_offset();
                if (o == 0xFFFFFFFFu) gp_dir_record_abort();
                else *out_nrm_off = o + 5u;
            }
#else
            (void)out_nrm_off;
#endif
            gp_emit_nrm_mtx_f(np, nrm_slot); stat_inc++;
        }
        if (do_tex) {
#ifdef __vita__
            if (__builtin_expect(out_tex_off != nullptr, 0)) {
                const uint32_t o = gp_dir_record_offset();
                if (o == 0xFFFFFFFFu) gp_dir_record_abort();
                else *out_tex_off = o + 5u;
            }
#else
            (void)out_tex_off;
#endif
            gp_emit_tex_mtx_f(np, tex_slot, 0); stat_inc++;
        }
    };

    if (mask & 1u) {
#ifdef __vita__
        uint32_t d_pos = 0xFFFFFFFFu, d_nrm = 0xFFFFFFFFu, d_tex = 0xFFFFFFFFu;
        if (__builtin_expect(g_dtree_rec != nullptr, 0)) {
            const uint32_t o = gp_dir_record_offset();
            if (o == 0xFFFFFFFFu) gp_dir_record_abort();
            else d_pos = o + 5u;
        }
#endif
        gp_emit_xf_block(0u, 12u, phys_ptr(pmtx));
        stat_inc++;
        if (nf & 1u) {
            alignas(16) float m[12];
            mtx_load_be(pmtx, m);
#ifdef __vita__
            emit_slot_nrm_tex(m, 0u, 0x1Eu, g_dtree_rec ? &d_nrm : nullptr, g_dtree_rec ? &d_tex : nullptr);
#else
            emit_slot_nrm_tex(m, 0u, 0x1Eu, nullptr, nullptr);
#endif
        }
#ifdef __vita__
        if (__builtin_expect(g_dtree_rec != nullptr && d_pos != 0xFFFFFFFFu, 0)) {
            g_dtree_rec->rigid_patches.push_back({ jobj, d_pos, d_nrm, d_tex, (uint16_t)(jflags & 0x2E00u) });
        }
#endif
        ram_w32(mark + 0u, jobj);
        ram_w32(mark + 4u, 1u);
    }

    if (mask & 2u) {
        do_hsd_jobj_ensure_mtx(c, ref_jobj);
        alignas(16) float vm[12], jm[12], m3[12];
#ifdef __vita__
        {
            float32x4_t v0, v1, v2;
            load_vmtx_cached(vmtx, v0, v1, v2);
            vst1q_f32(vm + 0, v0); vst1q_f32(vm + 4, v1); vst1q_f32(vm + 8, v2);
        }
#else
        mtx_load_be(vmtx, vm);
#endif
        mtx_load_be(ref_jobj + 68u, jm);
        mtx_concat_f(vm, jm, m3);
#ifdef __vita__
        uint32_t d_pos = 0xFFFFFFFFu, d_nrm = 0xFFFFFFFFu, d_tex = 0xFFFFFFFFu;
        if (__builtin_expect(g_dtree_rec != nullptr, 0)) {
            const uint32_t o = gp_dir_record_offset();
            if (o == 0xFFFFFFFFu) gp_dir_record_abort();
            else d_pos = o + 5u;
        }
#endif
        gp_emit_pos_mtx_f(m3, 3u);
        stat_inc++;
#ifdef __vita__
        emit_slot_nrm_tex(m3, 3u, 0x21u, g_dtree_rec ? &d_nrm : nullptr, g_dtree_rec ? &d_tex : nullptr);
        if (__builtin_expect(g_dtree_rec != nullptr && d_pos != 0xFFFFFFFFu, 0)) {
            g_dtree_rec->rigid_patches.push_back({ ref_jobj, d_pos, d_nrm, d_tex, 0u });
        }
#else
        emit_slot_nrm_tex(m3, 3u, 0x21u, nullptr, nullptr);
#endif
        ram_w32(mark + 8u, ref_jobj);
        ram_w32(mark + 12u, 1u);
    }
    if (stat_inc) ram_w32(stat_addr, ram_r32(stat_addr) + stat_inc);
}

extern "C" void hle_HSD_PObjLoadSingleMtx(CPU* c) {
    do_hsd_pobj_load_single_mtx(c, c->r[3], c->r[4], c->r[5]);
}

static inline bool do_hsd_mk_envelope_model_node_mtx(CPU* c, uint32_t jobj, float out[12]) {
    if ((ram_r32(jobj + 20u) & 2u) != 0u) return false;
    uint32_t p = jobj;
    while (p != 0u && (ram_r32(p + 20u) & 3u) == 0u) {
        p = ram_r32(p + 12u);
    }
    if (__builtin_expect(p == 0u, 0)) {
        c->r[3] = 0x802A9B80u;
        c->r[4] = 0x1D4u;
        c->r[5] = c->r[13] + (uint32_t)-24488;
        fn_801125DC(c);
        return false;
    }
    if (p == jobj) {
        float ib[12];
        mtx_load_be(ram_r32(p + 120u), ib);
        mtx_inverse_f(ib, out);
    } else if ((ram_r32(p + 20u) & 2u) != 0u) {
        float pm[12], jm[12];
        mtx_load_be(p + 68u, pm);
        mtx_load_be(jobj + 68u, jm);
        mtx_inv_concat_f(pm, jm, out);
    } else {
        float pm[12], ib[12], tmp[12], jm[12];
        mtx_load_be(p + 68u, pm);
        mtx_load_be(ram_r32(p + 120u), ib);
        mtx_concat_f(pm, ib, tmp);
        mtx_load_be(jobj + 68u, jm);
        mtx_inv_concat_f(tmp, jm, out);
    }
    return true;
}

extern "C" void hle__HSD_mkEnvelopeModelNodeMtx(CPU* c) {
    float out[12];
    if (!do_hsd_mk_envelope_model_node_mtx(c, c->r[3], out)) {
        c->r[3] = 0u;
        return;
    }
    uint32_t* dp = reinterpret_cast<uint32_t*>(g_mem + (c->r[4] & 0x01FFFFFFu));
    for (int i = 0; i < 12; i++) {
        uint32_t u;
        memcpy(&u, &out[i], 4);
        dp[i] = bswap32(u);
    }
    c->r[3] = c->r[4];
}

extern "C" void hle_HSD_MtxInverseConcat(CPU* c) {
    float a[12], b[12], out[12];
    mtx_load_be(c->r[3], a);
    mtx_load_be(c->r[4], b);
    if (!mtx_inv_concat_f(a, b, out)) {
        c->r[3] = 0u;
        return;
    }
    uint32_t* dp = reinterpret_cast<uint32_t*>(g_mem + (c->r[5] & 0x01FFFFFFu));
    for (int i = 0; i < 12; i++) {
        uint32_t u;
        memcpy(&u, &out[i], 4);
        dp[i] = bswap32(u);
    }
    c->r[3] = 1u;
}

#ifdef __vita__
static inline void load_vmtx_cached(uint32_t vmtx, float32x4_t& a0, float32x4_t& a1, float32x4_t& a2);
#endif
static inline void do_hsd_pobj_load_envelope_mtx(CPU* c, uint32_t pobj, uint32_t vmtx) {
    const uint32_t r13 = c->r[13];
    const uint32_t jobj = ram_r32(r13 + (uint32_t)-21724);
    const uint32_t mark = 0x8031D2C0u;
    ram_w32(mark + 0u, 0u); ram_w32(mark + 4u, 2u);
    ram_w32(mark + 8u, 0u); ram_w32(mark + 12u, 2u);

    uint32_t nf = current_tobj_coord_mask(r13);
    const uint32_t jflags = ram_r32(jobj + 20u);
    if (jflags & 0x80u) nf |= 1u;

    const uint32_t stat_addr = 0x802AA34Cu;
    uint32_t elist = ram_r32(pobj + 20u);
    alignas(16) float scale_m[12];
#ifdef __vita__
    const uint32_t cur_fr = g_dctx.valid ? g_dctx.cur_frame : gx_frames_submitted();
    const uint32_t env_ep = g_vita_shadow_epoch ^ (g_pmtx_epoch * 0x9E3779B9u);
    alignas(16) float vm[12];
    {
        float32x4_t v0, v1, v2;
        load_vmtx_cached(vmtx, v0, v1, v2);
        vst1q_f32(vm + 0, v0);
        vst1q_f32(vm + 4, v1);
        vst1q_f32(vm + 8, v2);
    }
    const uint32_t vm_s0 = g_vmtx_s0, vm_s5 = g_vmtx_s5, vm_s7 = g_vmtx_s7, vm_s11 = g_vmtx_s11;
    // Level-1 Active XF Envelope Dedup: consecutive skinned PObjs sharing elist/jobj/vmtx/nf
    // in the same HSD_JObjDispAll pass already have slots 0..N-1 loaded in XF RAM.
    static uint32_t s_l1_elist = 0u, s_l1_jobj = 0u, s_l1_vmtx = 0u, s_l1_nf = 0u;
    static uint32_t s_l1_jf80 = 0u, s_l1_ep = 0u, s_l1_fr = 0xFFFFFFFFu, s_l1_disp = 0u, s_l1_mgen = 0u;
    static uint32_t s_l1_s0 = 0u, s_l1_s5 = 0u, s_l1_s7 = 0u, s_l1_s11 = 0u;
    static uint32_t s_l1_stat_inc = 0u;
    static uint8_t  s_l1_nw_cnt = 0u;
    static uint8_t  s_l1_nw_list[10] = {};
    if (__builtin_expect(g_vita_direct_ok != 0u && g_gp_len == 0u && g_env_xf_valid &&
                         g_in_disp_all && elist != 0u &&
                         s_l1_ep == env_ep && s_l1_elist == elist && s_l1_jobj == jobj &&
                         s_l1_vmtx == vmtx && s_l1_nf == nf && s_l1_jf80 == (jflags & 0x80u) &&
                         s_l1_fr == cur_fr && s_l1_disp == g_disp_call_id &&
                         s_l1_mgen == g_skel_mtx_build_gen &&
                         s_l1_s0 == vm_s0 && s_l1_s5 == vm_s5 && s_l1_s7 == vm_s7 && s_l1_s11 == vm_s11, 0)) {
        ram_w32(stat_addr, ram_r32(stat_addr) + s_l1_stat_inc);
        for (uint8_t k = 0; k < s_l1_nw_cnt; k++) {
            const uint32_t nw = s_l1_nw_list[k];
            if (nw < 32u) {
                const uint32_t saddr = 0x802AA350u + (nw << 2);
                ram_w32(saddr, ram_r32(saddr) + 1u);
            }
        }
        return;
    }
    const uint32_t cur_vm_sig = vm_s0 ^ (vm_s5 * 0x9E3779B1u) ^ (vm_s7 * 0x85EBCA6Bu) ^ vm_s11;
    struct EnvSlotShadow {
        uint32_t key, jobj, stamp, mgen;
        uint8_t  has_nrm, has_tex;
    };
    static EnvSlotShadow s_env_slot[10] = {};
    static uint32_t s_env_slot_ep = 0u, s_env_slot_vm = 0u;
    const bool had_env_xf = (g_vita_direct_ok != 0u && g_gp_len == 0u && g_env_xf_valid &&
                             s_env_slot_ep == env_ep && s_env_slot_vm == cur_vm_sig);
    pmtx_cache_invalidate();
    const uint32_t new_env_ep = g_vita_shadow_epoch ^ (g_pmtx_epoch * 0x9E3779B9u);
    if (!had_env_xf) {
        for (int k = 0; k < 10; k++) s_env_slot[k].key = 0u;
    }
    s_env_slot_ep = new_env_ep;
    s_env_slot_vm = cur_vm_sig;
    static uint32_t s_env_sc_jobj = 0u;
    static uint32_t s_env_sc_fr   = 0xFFFFFFFFu;
    static uint32_t s_env_sc_mgen = 0u;
    static bool     s_env_sc_has  = false;
    static float    s_env_sc_m[12] = {};
    bool has_scale;
    if (jobj == s_env_sc_jobj && cur_fr == s_env_sc_fr && g_jobj_mtx_build_gen == s_env_sc_mgen) {
        has_scale = s_env_sc_has;
        if (has_scale) memcpy(scale_m, s_env_sc_m, 48u);
    } else {
        has_scale = do_hsd_mk_envelope_model_node_mtx(c, jobj, scale_m);
        s_env_sc_jobj = jobj;
        s_env_sc_fr = cur_fr;
        s_env_sc_mgen = g_jobj_mtx_build_gen;
        s_env_sc_has = has_scale;
        if (has_scale) memcpy(s_env_sc_m, scale_m, 48u);
    }
    uint32_t sc_stamp = 0u;
    if (has_scale) {
        uint32_t s0u, s5u, s10u, s3u;
        memcpy(&s0u, &scale_m[0], 4); memcpy(&s5u, &scale_m[5], 4);
        memcpy(&s10u, &scale_m[10], 4); memcpy(&s3u, &scale_m[3], 4);
        sc_stamp = s0u ^ (s5u * 0x9E3779B1u) ^ (s10u * 0x85EBCA6Bu) ^ s3u;
    }
    const uint32_t jobj_key = has_scale ? jobj : 0u;
    // Level-2 Cross-Frame + Same-Frame Final Envelope Matrix Cache (compact 128B/entry, 64KB total)
    struct EnvFinalCache {
        uint32_t key, jobj, vm_s0, vm_s5, vm_s7, vm_s11, stamp, mgen, frame;
        uint8_t  has_scale, has_nrm, nweights, miss_streak;
        uint32_t pos_be[12];
        uint32_t nrm_be[9];
    };
    static EnvFinalCache s_ef[512] = {};
    const uint32_t elist0 = elist;
    const bool do_nrm = ((nf & 1u) != 0u) && ((jflags & 0x80u) != 0u);
    const bool do_tex = ((nf & 1u) != 0u) && ((nf & 6u) != 0u);
    uint32_t total_stat_inc = 0u;
    uint8_t  nw_cnt = 0u;
    uint8_t  nw_list[10] = {};
#else
    const bool has_scale = do_hsd_mk_envelope_model_node_mtx(c, jobj, scale_m);
    float vm[12];
    mtx_load_be(vmtx, vm);
#endif
#ifdef __vita__
    auto bone_mtx_stamp = [&](uint32_t bj) -> uint32_t {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(g_mem + ((bj + 68u) & 0x01FFFFFFu));
        const uint32x4_t v0 = vld1q_u32(p + 0);
        const uint32x4_t v1 = vld1q_u32(p + 4);
        const uint32x4_t v2 = vld1q_u32(p + 8);
        uint32x4_t acc = veorq_u32(v0, veorq_u32(vshlq_n_u32(v1, 1), vshrq_n_u32(v1, 31)));
        acc = veorq_u32(acc, veorq_u32(vshlq_n_u32(v2, 2), vshrq_n_u32(v2, 30)));
        uint32_t h = vgetq_lane_u32(acc, 0) ^ (vgetq_lane_u32(acc, 1) * 0x9E3779B1u) ^
                     (vgetq_lane_u32(acc, 2) * 0x85EBCA6Bu) ^ (vgetq_lane_u32(acc, 3) * 0xC2B2AE35u);
        return h ? h : 1u;
    };
    auto load_bone_mul = [&](uint32_t bj, uint32_t* out_stamp = nullptr) -> const float* {
        const uint32_t ib_addr = ram_r32(bj + 120u);
        EnvBoneCache& e = g_env_bone_cache[((bj >> 5) * 2654435761u) >> 24];
        if (__builtin_expect(e.bj == bj && e.ib == ib_addr &&
                             e.frame == cur_fr && e.mgen == g_skel_mtx_build_gen, 1)) {
            if (out_stamp) *out_stamp = e.stamp;
            return e.m;
        }
        const uint32_t stamp = bone_mtx_stamp(bj);
        if (e.bj == bj && e.ib == ib_addr && e.stamp == stamp) {
            e.frame = cur_fr;
            e.mgen = g_skel_mtx_build_gen;
            if (out_stamp) *out_stamp = stamp;
            return e.m;
        }
        alignas(16) float jm[12], ib[12];
        mtx_load_be(bj + 68u, jm);
        mtx_load_be(ib_addr, ib);
        mtx_concat_f(jm, ib, e.m);
        e.bj = bj; e.ib = ib_addr; e.stamp = stamp;
        e.frame = cur_fr; e.mgen = g_skel_mtx_build_gen;
        if (out_stamp) *out_stamp = stamp;
        return e.m;
    };
    // Pre-reserve direct GP space for up to 10 envelope slots (pos 53B + nrm 41B + tex 53B = 147B/slot)
    const bool env_direct_ok = (g_vita_direct_ok != 0u && g_gp_len == 0u &&
                                ((g_vita_dir_ptr != nullptr && g_vita_dir_ptr + 1500u <= g_vita_dir_end) ||
                                 gp_dir_reserve(1500u)));
    if (__builtin_expect(g_dtree_rec != nullptr && !env_direct_ok, 0)) gp_dir_record_abort();
    auto env_emit_xf = [&](uint32_t xf_addr, uint32_t cnt, const void* words_be) {
        if (__builtin_expect(env_direct_ok && g_vita_dir_ptr + 5u + cnt * 4u <= g_vita_dir_end && g_gp_len == 0u, 1)) {
            uint8_t* dp = g_vita_dir_ptr;
            const uint32_t hdr = bswap32(((cnt - 1u) << 16) | (xf_addr & 0xFFFFu));
            dp[0] = 0x10u;
            memcpy(dp + 1, &hdr, 4u);
            memcpy(dp + 5, words_be, cnt * 4u);
            g_vita_dir_ptr = dp + 5u + cnt * 4u;
        } else {
            gp_emit_xf_block(xf_addr, cnt, words_be);
        }
    };
    auto emit_from_efc = [&](const EnvFinalCache& efc, int32_t slot_idx, uint32_t pnmtx, uint32_t env_ptr) {
        const uint32_t nw = efc.nweights;
        if (nw < 32u) {
            const uint32_t saddr = 0x802AA350u + (nw << 2);
            ram_w32(saddr, ram_r32(saddr) + 1u);
        }
        if (nw_cnt < 10u) nw_list[nw_cnt++] = (uint8_t)nw;
        EnvSlotShadow& ss = s_env_slot[slot_idx];
        const bool slot_hit = (had_env_xf && ss.key == efc.key && ss.jobj == efc.jobj &&
                               ss.stamp == efc.stamp && ss.mgen == efc.mgen);
        uint32_t inc = 0u;
        uint32_t d_pos = 0xFFFFFFFFu, d_nrm = 0xFFFFFFFFu;
        if (!slot_hit) {
            if (__builtin_expect(g_dtree_rec != nullptr, 0)) {
                const uint32_t o = gp_dir_record_offset();
                if (o == 0xFFFFFFFFu) gp_dir_record_abort();
                else d_pos = o + 5u;
            }
            env_emit_xf((pnmtx << 2) & 0xFFFFu, 12u, efc.pos_be);
            inc++;
            ss.key = efc.key; ss.jobj = efc.jobj; ss.stamp = efc.stamp; ss.mgen = efc.mgen;
            ss.has_nrm = 0u; ss.has_tex = 0u;
        }
        if (do_nrm && !ss.has_nrm) {
            if (__builtin_expect(g_dtree_rec != nullptr, 0)) {
                const uint32_t o = gp_dir_record_offset();
                if (o == 0xFFFFFFFFu) gp_dir_record_abort();
                else d_nrm = o + 5u;
            }
            env_emit_xf(0x400u + (uint32_t)((int32_t)pnmtx * 3), 9u, efc.nrm_be);
            ss.has_nrm = 1u;
            inc++;
        }
        if (__builtin_expect(g_dtree_rec != nullptr && (d_pos != 0xFFFFFFFFu || d_nrm != 0xFFFFFFFFu), 0)) {
            dtree_record_env_patch(g_dtree_rec, jobj, has_scale, env_ptr, d_pos, d_nrm, 0xFFFFFFFFu);
        }
        total_stat_inc += inc;
    };
#endif
    for (int32_t idx = 0; idx < 10 && elist != 0u; idx++, elist = ram_r32(elist)) {
        uint32_t env = ram_r32(elist + 4u);
        const uint32_t pnmtx_id = (uint32_t)idx * 3u;
#ifdef __vita__
        const float w0_pre = rd_f32(env + 8u);
        const bool is_single_bone = (w0_pre >= 1.0f);
        const uint32_t single_bj = is_single_bone ? ram_r32(env + 4u) : 0u;
        const uint32_t ef_key = is_single_bone ? (single_bj | 1u) : env;
        const uint32_t ef_idx = (((ef_key >> 4) ^ (jobj_key >> 5)) * 2654435761u) >> 23;
        EnvFinalCache& efc = s_ef[ef_idx];
        const bool efc_hdr_ok = (g_in_disp_all && !do_tex && efc.key == ef_key && efc.jobj == jobj_key &&
                                 efc.has_scale == (uint8_t)has_scale &&
                                 efc.vm_s0 == vm_s0 && efc.vm_s5 == vm_s5 && efc.vm_s7 == vm_s7 && efc.vm_s11 == vm_s11 &&
                                 (!do_nrm || efc.has_nrm));
        // Fast path A: already computed this frame with same view mtx & no bone dirtying -> 0 bone walks/hashes!
        if (__builtin_expect(efc_hdr_ok && efc.frame == cur_fr && efc.mgen == g_skel_mtx_build_gen, 0)) {
            emit_from_efc(efc, idx, pnmtx_id, env);
            continue;
        }
        uint32_t ef_stamp = sc_stamp;
        uint32_t nweights = 0u;
        alignas(16) float acc[12];
        if (is_single_bone) {
            do_hsd_jobj_ensure_mtx(c, single_bj);
            ef_stamp = bone_mtx_stamp(single_bj) ^
                       (has_scale ? (ram_r32(single_bj + 120u) ^ sc_stamp) : 0u);
            if (efc_hdr_ok && efc.stamp == ef_stamp) {
                efc.frame = cur_fr;
                efc.mgen = g_skel_mtx_build_gen;
                efc.miss_streak = 0u;
                emit_from_efc(efc, idx, pnmtx_id, env);
                continue;
            }
            if (has_scale) {
                memcpy(acc, load_bone_mul(single_bj), 48u);
            } else {
                mtx_load_be(single_bj + 68u, acc);
            }
        } else {
            // Multi-bone: skip speculative double-walk when this animated envelope missed 2+ frames in a row!
            uint32_t stash_bj[8];
            float    stash_w[8];
            uint32_t stash_n = 0u;
            if (efc_hdr_ok && efc.miss_streak < 2u) {
                uint32_t mh = sc_stamp ^ 0x811C9DC5u;
                bool overflow = false;
                for (uint32_t pe = env; pe != 0u; pe = ram_r32(pe)) {
                    const uint32_t bj = ram_r32(pe + 4u);
                    do_hsd_jobj_ensure_mtx(c, bj);
                    const uint32_t w_raw = raw32(pe + 8u);
                    mh = (mh ^ bj) * 16777619u;
                    mh = (mh ^ ram_r32(bj + 120u)) * 16777619u;
                    mh = (mh ^ w_raw) * 16777619u;
                    mh = (mh ^ bone_mtx_stamp(bj)) * 16777619u;
                    if (stash_n < 8u) {
                        stash_bj[stash_n] = bj;
                        uint32_t wh = bswap32(w_raw);
                        memcpy(&stash_w[stash_n], &wh, 4u);
                        stash_n++;
                    } else {
                        overflow = true;
                    }
                }
                ef_stamp = mh;
                if (efc.stamp == ef_stamp) {
                    efc.frame = cur_fr;
                    efc.mgen = g_skel_mtx_build_gen;
                    efc.miss_streak = 0u;
                    emit_from_efc(efc, idx, pnmtx_id, env);
                    continue;
                }
                if (efc.miss_streak < 4u) efc.miss_streak++;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f);
                if (!overflow) {
                    nweights = stash_n;
                    for (uint32_t k = 0; k < stash_n; k++) {
                        const float* tmp = load_bone_mul(stash_bj[k]);
                        const float w = stash_w[k];
                        a0 = vmlaq_n_f32(a0, vld1q_f32(tmp + 0), w);
                        a1 = vmlaq_n_f32(a1, vld1q_f32(tmp + 4), w);
                        a2 = vmlaq_n_f32(a2, vld1q_f32(tmp + 8), w);
                    }
                } else {
                    for (uint32_t pe = env; pe != 0u; pe = ram_r32(pe), nweights++) {
                        const uint32_t bj = ram_r32(pe + 4u);
                        const float* tmp = load_bone_mul(bj);
                        const float w = rd_f32(pe + 8u);
                        a0 = vmlaq_n_f32(a0, vld1q_f32(tmp + 0), w);
                        a1 = vmlaq_n_f32(a1, vld1q_f32(tmp + 4), w);
                        a2 = vmlaq_n_f32(a2, vld1q_f32(tmp + 8), w);
                    }
                }
                vst1q_f32(acc + 0, a0);
                vst1q_f32(acc + 4, a1);
                vst1q_f32(acc + 8, a2);
            } else {
                // Single-pass accumulate + stamp computation (zero redundant walks, hashes, or memcpy!)
                uint32_t mh = sc_stamp ^ 0x811C9DC5u;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f);
                for (uint32_t pe = env; pe != 0u; pe = ram_r32(pe), nweights++) {
                    const uint32_t bj = ram_r32(pe + 4u);
                    do_hsd_jobj_ensure_mtx(c, bj);
                    uint32_t bstamp = 0u;
                    const float* tmp = load_bone_mul(bj, &bstamp);
                    const uint32_t w_raw = raw32(pe + 8u);
                    mh = (mh ^ bj) * 16777619u;
                    mh = (mh ^ ram_r32(bj + 120u)) * 16777619u;
                    mh = (mh ^ w_raw) * 16777619u;
                    mh = (mh ^ bstamp) * 16777619u;
                    uint32_t wh = bswap32(w_raw);
                    float w;
                    memcpy(&w, &wh, 4u);
                    a0 = vmlaq_n_f32(a0, vld1q_f32(tmp + 0), w);
                    a1 = vmlaq_n_f32(a1, vld1q_f32(tmp + 4), w);
                    a2 = vmlaq_n_f32(a2, vld1q_f32(tmp + 8), w);
                }
                vst1q_f32(acc + 0, a0);
                vst1q_f32(acc + 4, a1);
                vst1q_f32(acc + 8, a2);
                ef_stamp = mh;
                if (efc_hdr_ok && efc.stamp == ef_stamp) efc.miss_streak = 0u;
            }
        }
        const uint32_t ef_mgen = g_skel_mtx_build_gen;
#else
        uint32_t nweights = 0u;
        float acc[12];
        const float w0 = rd_f32(env + 8u);
        if (w0 >= 1.0f) {
            const uint32_t bj = ram_r32(env + 4u);
            do_hsd_jobj_ensure_mtx(c, bj);
            if (has_scale) {
                float jm[12], ib[12];
                mtx_load_be(bj + 68u, jm);
                mtx_load_be(ram_r32(bj + 120u), ib);
                mtx_concat_f(jm, ib, acc);
            } else {
                mtx_load_be(bj + 68u, acc);
            }
        } else {
            memset(acc, 0, sizeof(acc));
            for (; env != 0u; env = ram_r32(env), nweights++) {
                const uint32_t bj = ram_r32(env + 4u);
                do_hsd_jobj_ensure_mtx(c, bj);
                float tmp[12];
                float jm[12], ib[12];
                mtx_load_be(bj + 68u, jm);
                mtx_load_be(ram_r32(bj + 120u), ib);
                mtx_concat_f(jm, ib, tmp);
                const float w = rd_f32(env + 8u);
                for (int k = 0; k < 12; k++) acc[k] += w * tmp[k];
            }
        }
#endif
        // Record envelope weight count stat (fn_80109154)
        if (nweights < 32u) {
            const uint32_t saddr = 0x802AA350u + (nweights << 2);
            ram_w32(saddr, ram_r32(saddr) + 1u);
        }
        if (has_scale) {
            float tmp[12];
            mtx_concat_f(acc, scale_m, tmp);
            memcpy(acc, tmp, sizeof(acc));
        }
        alignas(16) float out[12];
        mtx_concat_f(vm, acc, out);
#ifdef __vita__
        if (nw_cnt < 10u) nw_list[nw_cnt++] = (uint8_t)nweights;
        alignas(16) uint8_t pos_be_b[48];
        vst1q_u8(pos_be_b + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 0))));
        vst1q_u8(pos_be_b + 16, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 4))));
        vst1q_u8(pos_be_b + 32, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 8))));
        uint32_t d_pos = 0xFFFFFFFFu, d_nrm = 0xFFFFFFFFu, d_tex = 0xFFFFFFFFu;
        if (__builtin_expect(g_dtree_rec != nullptr, 0)) {
            const uint32_t o = gp_dir_record_offset();
            if (o == 0xFFFFFFFFu) gp_dir_record_abort();
            else d_pos = o + 5u;
        }
        env_emit_xf((pnmtx_id << 2) & 0xFFFFu, 12u, pos_be_b);
        uint32_t inc = 1u;
        const bool same_key = (efc.key == ef_key && efc.jobj == jobj_key);
        efc.key = ef_key; efc.jobj = jobj_key;
        efc.vm_s0 = vm_s0; efc.vm_s5 = vm_s5; efc.vm_s7 = vm_s7; efc.vm_s11 = vm_s11;
        efc.stamp = ef_stamp; efc.mgen = ef_mgen; efc.frame = cur_fr;
        if (!same_key) efc.miss_streak = 0u;
        efc.has_scale = (uint8_t)has_scale;
        efc.nweights = (uint8_t)(nweights < 255u ? nweights : 255u);
        efc.has_nrm = 0u;
        memcpy(efc.pos_be, pos_be_b, 48u);
        EnvSlotShadow& ss = s_env_slot[idx];
        ss.key = ef_key; ss.jobj = jobj_key; ss.stamp = ef_stamp; ss.mgen = ef_mgen;
        ss.has_nrm = 0u; ss.has_tex = 0u;
        if (do_nrm || do_tex) {
            alignas(16) float nrm[12];
            const float d00 = out[0] * out[0] + out[1] * out[1] + out[2] * out[2];
            const float d11 = out[4] * out[4] + out[5] * out[5] + out[6] * out[6];
            const float d22 = out[8] * out[8] + out[9] * out[9] + out[10] * out[10];
            const float d01 = out[0] * out[4] + out[1] * out[5] + out[2] * out[6];
            const float d02 = out[0] * out[8] + out[1] * out[9] + out[2] * out[10];
            const float d12 = out[4] * out[8] + out[5] * out[9] + out[6] * out[10];
            const float tol = 5e-3f * d00;
            const bool is_unif = (d00 > 1e-6f && fabsf(d11 - d00) < tol && fabsf(d22 - d00) < tol &&
                                  fabsf(d01) < tol && fabsf(d02) < tol && fabsf(d12) < tol);
            const float* np = out;
            if (is_unif) {
                if (fabsf(d00 - 1.0f) >= 2e-3f) {
                    const float inv = 1.0f / d00;
                    vst1q_f32(nrm + 0, vmulq_n_f32(vld1q_f32(out + 0), inv));
                    vst1q_f32(nrm + 4, vmulq_n_f32(vld1q_f32(out + 4), inv));
                    vst1q_f32(nrm + 8, vmulq_n_f32(vld1q_f32(out + 8), inv));
                    nrm[3] = 0.0f; nrm[7] = 0.0f; nrm[11] = 0.0f;
                    np = nrm;
                }
            } else {
                if (!mtx_inv_xpose_cofactor_f(out, nrm)) memcpy(nrm, out, sizeof(nrm));
                np = nrm;
            }
            if (do_nrm) {
                alignas(16) uint8_t nb[40];
                vst1q_u8(nb + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(np + 0))));
                vst1q_u8(nb + 12, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(np + 4))));
                vst1q_u8(nb + 24, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(np + 8))));
                memcpy(efc.nrm_be, nb, 36u);
                efc.has_nrm = 1u;
                ss.has_nrm = 1u;
                if (__builtin_expect(g_dtree_rec != nullptr, 0)) {
                    const uint32_t o = gp_dir_record_offset();
                    if (o == 0xFFFFFFFFu) gp_dir_record_abort();
                    else d_nrm = o + 5u;
                }
                env_emit_xf(0x400u + (uint32_t)((int32_t)pnmtx_id * 3), 9u, nb);
                inc++;
            }
            if (do_tex) {
                alignas(16) uint8_t tb[48];
                vst1q_u8(tb + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(np + 0))));
                vst1q_u8(tb + 16, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(np + 4))));
                vst1q_u8(tb + 32, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(np + 8))));
                ss.has_tex = 1u;
                if (__builtin_expect(g_dtree_rec != nullptr, 0)) {
                    const uint32_t o = gp_dir_record_offset();
                    if (o == 0xFFFFFFFFu) gp_dir_record_abort();
                    else d_tex = o + 5u;
                }
                env_emit_xf((0x1Eu + (uint32_t)idx * 3u) * 4u, 12u, tb);
                inc++;
            }
        }
        if (__builtin_expect(g_dtree_rec != nullptr && d_pos != 0xFFFFFFFFu, 0)) {
            dtree_record_env_patch(g_dtree_rec, jobj, has_scale, env, d_pos, d_nrm, d_tex);
        }
        total_stat_inc += inc;
#else
        gp_emit_pos_mtx_f(out, pnmtx_id);
        ram_w32(stat_addr, ram_r32(stat_addr) + 1u);

        if (nf & 1u) {
            emit_nrm_and_tex_fast(out, pnmtx_id, 0x1Eu + (uint32_t)idx * 3u,
                                  (jflags & 0x80u) != 0u, (nf & 6u) != 0u, stat_addr);
        }
#endif
    }
#ifdef __vita__
    if (total_stat_inc != 0u) ram_w32(stat_addr, ram_r32(stat_addr) + total_stat_inc);
    if (g_vita_direct_ok != 0u && g_gp_len == 0u && g_in_disp_all && elist0 != 0u) {
        s_l1_elist = elist0; s_l1_jobj = jobj; s_l1_vmtx = vmtx;
        s_l1_nf = nf; s_l1_jf80 = (jflags & 0x80u);
        s_l1_ep = g_vita_shadow_epoch ^ (g_pmtx_epoch * 0x9E3779B9u);
        s_l1_fr = cur_fr; s_l1_disp = g_disp_call_id; s_l1_mgen = g_skel_mtx_build_gen;
        s_l1_s0 = vm_s0; s_l1_s5 = vm_s5; s_l1_s7 = vm_s7; s_l1_s11 = vm_s11;
        s_l1_stat_inc = total_stat_inc;
        s_l1_nw_cnt = nw_cnt;
        memcpy(s_l1_nw_list, nw_list, sizeof(nw_list));
        g_env_xf_valid = true;
    }
#endif
}

extern "C" void hle_HSD_PObjLoadEnvelopeMtx(CPU* c) {
    do_hsd_pobj_load_envelope_mtx(c, c->r[3], c->r[4]);
}

static inline void do_hsd_pobj_load_mtx(CPU* c, uint32_t pobj, uint32_t vmtx, uint32_t pmtx, const float* pmtx_le = nullptr) {
    const uint32_t type = ram_r16(pobj + 12u) & 0x3000u;
    if (type == 0x2000u) {
        do_hsd_pobj_load_envelope_mtx(c, pobj, vmtx);
        return;
    }
    if (type == 0x0000u && ram_r32(pobj + 20u) != 0u) {
        do_hsd_pobj_load_single_mtx(c, pobj, vmtx, pmtx);
        return;
    }
    if (type != 0x0000u && type != 0x1000u) return;

    const uint32_t r13 = c->r[13];
#ifdef __vita__
    const uint32_t gx = g_dctx.valid ? g_dctx.gx : gx_data_ptr(c);
#else
    const uint32_t gx = gx_data_ptr(c);
#endif
    const uint32_t jobj = ram_r32(r13 + (uint32_t)-21724);
    const uint32_t mark = 0x8031D2C0u;
    if (ram_r32(mark + 0u) == jobj && ram_r32(mark + 4u) == 1u) return;

    const uint32_t stat_addr = 0x802AA34Cu;
    const uint32_t jflags = ram_r32(jobj + 20u);
    uint32_t nf = current_tobj_coord_mask(r13);
    if (jflags & 0x80u) nf |= 1u;

#ifdef __vita__
    const bool need_nrm = (jflags & 0x80u) != 0u;
    const bool need_tex = (nf & 6u) != 0u;
    const uint32_t pmtx_ep = g_vita_shadow_epoch ^ (g_pmtx_epoch * 0x9E3779B9u);
    const void* pmtx_ptr = g_mem + (pmtx & 0x01FFFFFFu);
    if (__builtin_expect(g_stree_rec == nullptr && g_dtree_rec == nullptr && g_vita_direct_ok != 0u && g_gp_len == 0u && g_pmtx_valid &&
                         g_pmtx_shadow_ep == pmtx_ep &&
                         (!need_nrm || g_pmtx_nrm_ok) && (!need_tex || g_pmtx_tex_ok) &&
                         words_eq32(pmtx_ptr, g_pmtx_words, 12u), 1)) {
        if (__builtin_expect(jp_on(), 0)) g_jp.n_pmtx_skip++;
        ram_w32(mark + 0u, jobj);
        ram_w32(mark + 4u, 1u);
        return;
    }
#endif

#ifdef __vita__
    {
        const uint32_t cur_midx = (g_vita_xfr_valid[0] & (1u << 0x18u)) ? g_vita_xfr_shadow[0x18u] : ram_r32(gx + 128u);
        if ((cur_midx & 0x3Fu) != 0u ||
            g_vita_direct_ok == 0u || g_gp_len != 0u ||
            !(g_vita_cp_valid[0x30u >> 5] & (1u << (0x30u & 31u))) ||
            g_vita_cp_shadow[0x30u] != cur_midx ||
            !(g_vita_xfr_valid[0] & (1u << 0x18u)) ||
            g_vita_xfr_shadow[0x18u] != cur_midx) {
            if (__builtin_expect(g_mobj_gx_stale, 0)) sync_gx_shadows_from_vita(gx);
            do_gx_set_current_mtx(c, gx, 0u);
        }
    }
#else
    do_gx_set_current_mtx(c, gx, 0u);
#endif
#ifdef __vita__
    g_env_xf_valid = false;
    // Direct single-reserve fast-path for pos_mtx (+ optional unit-scale nrm_mtx)
    const bool direct_mtx = (g_vita_direct_ok != 0u && g_gp_len == 0u &&
                             (g_vita_dir_ptr != nullptr && g_vita_dir_ptr + 160u <= g_vita_dir_end || gp_dir_reserve(160u)));
    if (__builtin_expect(direct_mtx, 1)) {
        if (__builtin_expect(g_stree_rec != nullptr, 0)) {
            const uint32_t base_off = gp_dir_record_offset();
            if ((nf & 6u) != 0u || base_off == 0xFFFFFFFFu) {
                gp_dir_record_abort();
            } else {
                StaticMtxPatch patch{};
                patch.jobj = jobj;
                patch.pos_off = base_off + 5u;
                patch.nrm_off = ((nf & 1u) && (jflags & 0x80u)) ? (base_off + 58u) : 0xFFFFFFFFu;
                patch.bb_flags = (uint16_t)(jflags & 0x2E00u);
                if (__builtin_expect(!g_stree_has_inst, 1)) {
                    mtx_load_be(jobj + 68u, patch.jm_le);
                } else {
                    alignas(16) float jm_tmp[12];
                    mtx_load_be(jobj + 68u, jm_tmp);
                    mtx_concat_f(g_stree_inst_world_le, jm_tmp, patch.jm_le);
                }
                g_stree_rec->patches.push_back(patch);
            }
        } else if (__builtin_expect(g_dtree_rec != nullptr, 0)) {
            const uint32_t base_off = gp_dir_record_offset();
            if (base_off == 0xFFFFFFFFu) {
                gp_dir_record_abort();
            } else {
                const bool emit_n = ((nf & 1u) != 0u) && ((jflags & 0x80u) != 0u);
                const bool emit_t = ((nf & 1u) != 0u) && ((nf & 6u) != 0u);
                const uint32_t pos_off = base_off + 5u;
                const uint32_t nrm_off = emit_n ? (base_off + 58u) : 0xFFFFFFFFu;
                const uint32_t tex_off = emit_t ? (base_off + (emit_n ? 99u : 58u)) : 0xFFFFFFFFu;
                g_dtree_rec->rigid_patches.push_back({ jobj, pos_off, nrm_off, tex_off, (uint16_t)(jflags & 0x2E00u) });
            }
        }
        uint8_t* dp = g_vita_dir_ptr;
        // XF pos_mtx @ 0x0000, 12 words (cnt-1 = 11 -> 0x000B0000)
        static const uint32_t kPosHdrBe = 0x00000B00u; // bswap32(0x000B0000)
        dp[0] = 0x10u;
        memcpy(dp + 1, &kPosHdrBe, 4u);
        memcpy(dp + 5, pmtx_ptr, 48u);
        dp += 53u;
        uint32_t stat_inc = 1u;
        if (nf & 1u) {
            alignas(16) float m_buf[12];
            const float* m = pmtx_le;
            if (__builtin_expect(m == nullptr, 0)) {
                mtx_load_be(pmtx, m_buf);
                m = m_buf;
            }
            const float d00 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
            const float d11 = m[4] * m[4] + m[5] * m[5] + m[6] * m[6];
            const float d22 = m[8] * m[8] + m[9] * m[9] + m[10] * m[10];
            const float d01 = m[0] * m[4] + m[1] * m[5] + m[2] * m[6];
            const float d02 = m[0] * m[8] + m[1] * m[9] + m[2] * m[10];
            const float d12 = m[4] * m[8] + m[5] * m[9] + m[6] * m[10];
            const float tol = 1e-4f * d00;
            const bool is_unif_ortho = (d00 > 1e-6f && fabsf(d11 - d00) < tol && fabsf(d22 - d00) < tol &&
                                        fabsf(d01) < tol && fabsf(d02) < tol && fabsf(d12) < tol);
            static const uint32_t kNrmHdrBe = 0x00040800u; // bswap32(0x00080400)
            if (is_unif_ortho && fabsf(d00 - 1.0f) < 1e-4f) {
                if (jflags & 0x80u) {
                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(pmtx_ptr);
                    dp[0] = 0x10u;
                    memcpy(dp + 1, &kNrmHdrBe, 4u);
                    memcpy(dp + 5, sp + 0, 12u);
                    memcpy(dp + 17, sp + 4, 12u);
                    memcpy(dp + 29, sp + 8, 12u);
                    dp += 41u;
                    stat_inc++;
                }
                if (nf & 6u) {
                    g_vita_dir_ptr = dp;
                    gp_emit_tex_mtx_f(m, 0x1Eu, 0);
                    dp = g_vita_dir_ptr;
                    stat_inc++;
                }
            } else {
                alignas(16) float nrm[12];
                if (is_unif_ortho) {
                    const float inv = 1.0f / d00;
                    nrm[0] = m[0] * inv; nrm[1] = m[1] * inv; nrm[2] = m[2] * inv; nrm[3] = 0.0f;
                    nrm[4] = m[4] * inv; nrm[5] = m[5] * inv; nrm[6] = m[6] * inv; nrm[7] = 0.0f;
                    nrm[8] = m[8] * inv; nrm[9] = m[9] * inv; nrm[10] = m[10] * inv; nrm[11] = 0.0f;
                } else {
                    if (!mtx_inv_xpose_cofactor_f(m, nrm)) memcpy(nrm, m, sizeof(nrm));
                }
                if (jflags & 0x80u) {
                    dp[0] = 0x10u;
                    memcpy(dp + 1, &kNrmHdrBe, 4u);
                    alignas(16) uint8_t nb[40];
                    vst1q_u8(nb + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(nrm + 0))));
                    vst1q_u8(nb + 12, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(nrm + 4))));
                    vst1q_u8(nb + 24, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(nrm + 8))));
                    memcpy(dp + 5, nb, 36u);
                    dp += 41u;
                    stat_inc++;
                }
                if (nf & 6u) {
                    g_vita_dir_ptr = dp;
                    gp_emit_tex_mtx_f(nrm, 0x1Eu, 0);
                    dp = g_vita_dir_ptr;
                    stat_inc++;
                }
            }
        }
        g_vita_dir_ptr = dp;
        ram_w32(stat_addr, ram_r32(stat_addr) + stat_inc);
        memcpy(g_pmtx_words, pmtx_ptr, 48u);
        g_pmtx_shadow_ep = pmtx_ep;
        g_pmtx_nrm_ok = need_nrm;
        g_pmtx_tex_ok = need_tex;
        g_pmtx_valid = true;
        ram_w32(mark + 0u, jobj);
        ram_w32(mark + 4u, 1u);
        return;
    }
    if (__builtin_expect(g_stree_rec != nullptr || g_dtree_rec != nullptr, 0)) gp_dir_record_abort();
#endif
    gp_emit_xf_block(0u, 12u, phys_ptr(pmtx));
    ram_w32(stat_addr, ram_r32(stat_addr) + 1u);

    if (nf & 1u) {
        alignas(16) float m_buf[12];
        const float* m = pmtx_le;
        if (__builtin_expect(m == nullptr, 0)) {
            mtx_load_be(pmtx, m_buf);
            m = m_buf;
        }
        const float d00 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
        const float d11 = m[4] * m[4] + m[5] * m[5] + m[6] * m[6];
        const float d22 = m[8] * m[8] + m[9] * m[9] + m[10] * m[10];
        const float d01 = m[0] * m[4] + m[1] * m[5] + m[2] * m[6];
        const float d02 = m[0] * m[8] + m[1] * m[9] + m[2] * m[10];
        const float d12 = m[4] * m[8] + m[5] * m[9] + m[6] * m[10];
        const float tol = 1e-4f * d00;
        const bool is_unif_ortho = (d00 > 1e-6f && fabsf(d11 - d00) < tol && fabsf(d22 - d00) < tol &&
                                    fabsf(d01) < tol && fabsf(d02) < tol && fabsf(d12) < tol);
        if (is_unif_ortho) {
            if (fabsf(d00 - 1.0f) < 1e-4f) {
                if (jflags & 0x80u) {
                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(g_mem + (pmtx & 0x01FFFFFFu));
                    uint32_t be[9] = { sp[0], sp[1], sp[2], sp[4], sp[5], sp[6], sp[8], sp[9], sp[10] };
                    gp_emit_xf_block(0x400u, 9u, be);
                    ram_w32(stat_addr, ram_r32(stat_addr) + 1u);
                }
                if (nf & 6u) {
                    gp_emit_tex_mtx_f(m, 0x1Eu, 0);
                    ram_w32(stat_addr, ram_r32(stat_addr) + 1u);
                }
            } else {
                const float inv = 1.0f / d00;
                alignas(16) float nrm[12] = {
                    m[0] * inv, m[1] * inv, m[2] * inv, 0.0f,
                    m[4] * inv, m[5] * inv, m[6] * inv, 0.0f,
                    m[8] * inv, m[9] * inv, m[10] * inv, 0.0f
                };
                if (jflags & 0x80u) {
                    gp_emit_nrm_mtx_f(nrm, 0u);
                    ram_w32(stat_addr, ram_r32(stat_addr) + 1u);
                }
                if (nf & 6u) {
                    gp_emit_tex_mtx_f(nrm, 0x1Eu, 0);
                    ram_w32(stat_addr, ram_r32(stat_addr) + 1u);
                }
            }
        } else {
            alignas(16) float nrm[12];
            if (!mtx_inv_xpose_f(m, nrm)) memcpy(nrm, m, sizeof(nrm));
            if (jflags & 0x80u) {
                gp_emit_nrm_mtx_f(nrm, 0u);
                ram_w32(stat_addr, ram_r32(stat_addr) + 1u);
            }
            if (nf & 6u) {
                gp_emit_tex_mtx_f(nrm, 0x1Eu, 0);
                ram_w32(stat_addr, ram_r32(stat_addr) + 1u);
            }
        }
    }
#ifdef __vita__
    if (g_vita_direct_ok != 0u && g_gp_len == 0u) {
        memcpy(g_pmtx_words, pmtx_ptr, 48u);
        g_pmtx_shadow_ep = pmtx_ep;
        g_pmtx_nrm_ok = need_nrm;
        g_pmtx_tex_ok = need_tex;
        g_pmtx_valid = true;
    }
#endif
    ram_w32(mark + 0u, jobj);
    ram_w32(mark + 4u, 1u);
}

extern "C" void hle_HSD_PObjLoadMtx(CPU* c) {
    do_hsd_pobj_load_mtx(c, c->r[3], c->r[4], c->r[5]);
}

#ifdef __vita__
static inline void shape_decode_elem(uint32_t comp_type, float inv_scale, uint32_t stride,
                                     const uint8_t* base_p, uint32_t idx, uint32_t ncomp, float* out) {
    const uint8_t* p = base_p + idx * stride;
    if (comp_type == 4u) {
        for (uint32_t k = 0; k < ncomp; k++) {
            uint32_t u;
            memcpy(&u, p + k * 4u, 4u);
            u = bswap32(u);
            memcpy(&out[k], &u, 4u);
        }
    } else if (comp_type == 3u) {
        for (uint32_t k = 0; k < ncomp; k++) {
            uint16_t u;
            memcpy(&u, p + k * 2u, 2u);
            out[k] = (float)(int16_t)bswap16(u) * inv_scale;
        }
    } else if (comp_type == 2u) {
        for (uint32_t k = 0; k < ncomp; k++) {
            uint16_t u;
            memcpy(&u, p + k * 2u, 2u);
            out[k] = (float)bswap16(u) * inv_scale;
        }
    } else if (comp_type == 1u) {
        for (uint32_t k = 0; k < ncomp; k++) {
            out[k] = (float)(int8_t)p[k] * inv_scale;
        }
    } else {
        for (uint32_t k = 0; k < ncomp; k++) {
            out[k] = (float)p[k] * inv_scale;
        }
    }
}

static inline uint32_t shape_read_idx(const uint8_t* idx_p, bool idx16, uint32_t i) {
    return idx16 ? (((uint32_t)idx_p[i * 2u] << 8) | (uint32_t)idx_p[i * 2u + 1u]) : (uint32_t)idx_p[i];
}

static inline void shape_bswap_floats(const float* src, uint32_t* dst, uint32_t nfloats) {
    uint32_t i = 0u;
    for (; i + 4u <= nfloats; i += 4u) {
        vst1q_u8(reinterpret_cast<uint8_t*>(dst + i),
                 vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(src + i))));
    }
    for (; i < nfloats; i++) {
        uint32_t u;
        memcpy(&u, src + i, 4u);
        dst[i] = bswap32(u);
    }
}

static bool do_hsd_pobj_disp_shape_anim_fast(CPU* c, uint32_t gx, uint32_t pobj) {
    const uint32_t shape = ram_r32(pobj + 20u);
    if (shape == 0u || g_vita_direct_ok == 0u || g_gp_len != 0u) return false;

    const uint16_t sflags   = ram_r16(shape + 0u);
    const uint16_t nb_shape = ram_r16(shape + 2u);
    const uint32_t nb_vtx   = ram_r32(shape + 4u);
    const uint32_t vdesc    = ram_r32(shape + 8u);
    const uint32_t vidx_lst = ram_r32(shape + 12u);
    const uint32_t nb_nrm   = ram_r32(shape + 16u);
    const uint32_t ndesc    = ram_r32(shape + 20u);
    const uint32_t nidx_lst = ram_r32(shape + 24u);

    constexpr uint32_t kMaxSaVerts = 4096u;
    if (nb_vtx == 0u || nb_vtx > kMaxSaVerts || nb_nrm > kMaxSaVerts || nb_shape == 0u || nb_shape > 64u) {
        return false;
    }
    const bool has_nrm = (ndesc != 0u && nb_nrm > 0u);
    const bool is_nbt  = (has_nrm && ram_r32(ndesc + 0u) != 10u);
    const uint32_t nrm_comps = is_nbt ? 9u : 3u;
    if (is_nbt && nb_nrm > (kMaxSaVerts / 3u)) return false;

    // Parse PObj vertex attribute descriptor list once
    struct SaAttr { uint8_t kind; uint8_t in_sz; };
    SaAttr attrs[16];
    uint32_t n_attrs = 0u;
    uint32_t out_vtx_bytes = 0u;
    for (uint32_t v = ram_r32(pobj + 8u); ; v += 24u) {
        const uint32_t attr = ram_r32(v);
        if ((int32_t)attr == 255) break;
        if (n_attrs >= 16u) return false;
        const uint32_t type = ram_r32(v + 4u);
        SaAttr a{};
        if (attr <= 8u) {
            a.kind = 0u; a.in_sz = 1u; out_vtx_bytes += 1u;
        } else if (attr == 9u) {
            a.kind = 1u; a.in_sz = (type == 3u) ? 2u : 1u; out_vtx_bytes += 12u;
        } else if (attr == 10u) {
            a.kind = 2u; a.in_sz = (type == 3u) ? 2u : 1u; out_vtx_bytes += 12u;
        } else if (attr == 25u) {
            a.kind = 3u; a.in_sz = (type == 3u) ? 2u : 1u; out_vtx_bytes += 36u;
        } else if (attr == 11u || attr == 12u) {
            a.kind = 0u;
            if (type == 3u) a.in_sz = 2u;
            else if (type == 2u) a.in_sz = 1u;
            else {
                const uint32_t ct = ram_r32(v + 12u);
                if (ct == 0u || ct == 3u) a.in_sz = 2u;
                else if (ct == 1u || ct == 4u) a.in_sz = 3u;
                else if (ct == 2u || ct == 5u) a.in_sz = 4u;
                else return false;
            }
            out_vtx_bytes += a.in_sz;
        } else if (attr >= 13u && attr <= 20u) {
            a.kind = 0u; a.in_sz = (type == 3u) ? 2u : 1u; out_vtx_bytes += a.in_sz;
        } else {
            return false;
        }
        attrs[n_attrs++] = a;
    }

    alignas(16) static float    s_pos_le[kMaxSaVerts * 3u + 4u];
    alignas(16) static float    s_nrm_le[kMaxSaVerts * 3u + 4u];
    alignas(16) static uint32_t s_pos_be[kMaxSaVerts * 3u + 4u];
    alignas(16) static uint32_t s_nrm_be[kMaxSaVerts * 3u + 4u];

    auto eval_stream = [&](uint32_t desc, uint32_t idx_lst, uint32_t count, uint32_t ncomp,
                           float* out_le, uint32_t* out_be) {
        const bool     idx16     = (ram_r32(desc + 4u) == 3u);
        const uint32_t comp_type = ram_r32(desc + 12u);
        const float    inv_scale = (comp_type == 4u) ? 1.0f : ldexpf(1.0f, -(int)ram_r8(desc + 16u));
        const uint32_t stride    = ram_r16(desc + 18u);
        const uint8_t* base_p    = g_mem + (ram_r32(desc + 20u) & 0x01FFFFFFu);

        if ((sflags & 1u) != 0u) {
            // Linear interpolation between s0 and s1
            const float f = rd_f32(shape + 28u);
            int32_t s0 = (int32_t)f;
            if (s0 < 0) s0 = 0;
            if (s0 > (int32_t)nb_shape - 1) s0 = (int32_t)nb_shape - 1;
            const int32_t s1 = (s0 + 1 < (int32_t)nb_shape) ? (s0 + 1) : ((int32_t)nb_shape - 1);
            float frac = f - (float)s0;
            if (frac < 0.0f) frac = 0.0f;
            else if (frac > 1.0f) frac = 1.0f;

            const uint8_t* ip0 = g_mem + (ram_r32(idx_lst + (uint32_t)s0 * 4u) & 0x01FFFFFFu);
            if (s0 == s1 || frac == 0.0f) {
                if (ncomp == 3u && comp_type == 3u) {
                    const float32x4_t v_sc = vdupq_n_f32(inv_scale);
                    for (uint32_t i = 0; i < count; i++) {
                        const uint8_t* p = base_p + shape_read_idx(ip0, idx16, i) * stride;
                        uint64_t r0 = 0u;
                        memcpy(&r0, p, 6u);
                        const int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vreinterpret_u8_u64(vcreate_u64(r0))));
                        const float32x4_t vf = vmulq_f32(vcvtq_f32_s32(vmovl_s16(s16)), v_sc);
                        vst1q_u8(reinterpret_cast<uint8_t*>(out_be + i * 3u), vrev32q_u8(vreinterpretq_u8_f32(vf)));
                    }
                    return;
                } else if (ncomp == 3u && comp_type == 4u) {
                    for (uint32_t i = 0; i < count; i++) {
                        const uint8_t* p = base_p + shape_read_idx(ip0, idx16, i) * stride;
                        memcpy(out_be + i * 3u, p, 12u);
                    }
                    return;
                } else {
                    for (uint32_t i = 0; i < count; i++) {
                        shape_decode_elem(comp_type, inv_scale, stride, base_p,
                                          shape_read_idx(ip0, idx16, i), ncomp, out_le + i * ncomp);
                    }
                }
            } else {
                const uint8_t* ip1 = g_mem + (ram_r32(idx_lst + (uint32_t)s1 * 4u) & 0x01FFFFFFu);
                if (ncomp == 3u && comp_type == 3u) {
                    const float32x4_t v_sc = vdupq_n_f32(inv_scale);
                    const float32x4_t v_w0 = vdupq_n_f32((1.0f - frac) * inv_scale);
                    const float32x4_t v_w1 = vdupq_n_f32(frac * inv_scale);
                    for (uint32_t i = 0; i < count; i++) {
                        const uint32_t i0 = shape_read_idx(ip0, idx16, i);
                        const uint32_t i1 = shape_read_idx(ip1, idx16, i);
                        const uint8_t* p0 = base_p + i0 * stride;
                        uint64_t r0 = 0u;
                        memcpy(&r0, p0, 6u);
                        const int16x4_t a16 = vreinterpret_s16_u8(vrev16_u8(vreinterpret_u8_u64(vcreate_u64(r0))));
                        float32x4_t vf;
                        if (i0 == i1) {
                            vf = vmulq_f32(vcvtq_f32_s32(vmovl_s16(a16)), v_sc);
                        } else {
                            const uint8_t* p1 = base_p + i1 * stride;
                            uint64_t r1 = 0u;
                            memcpy(&r1, p1, 6u);
                            const int16x4_t b16 = vreinterpret_s16_u8(vrev16_u8(vreinterpret_u8_u64(vcreate_u64(r1))));
                            vf = vmlaq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(a16)), v_w0),
                                           vcvtq_f32_s32(vmovl_s16(b16)), v_w1);
                        }
                        vst1q_u8(reinterpret_cast<uint8_t*>(out_be + i * 3u), vrev32q_u8(vreinterpretq_u8_f32(vf)));
                    }
                    return;
                } else if (ncomp == 3u && comp_type == 4u) {
                    const float32x4_t v_w0 = vdupq_n_f32(1.0f - frac);
                    const float32x4_t v_w1 = vdupq_n_f32(frac);
                    for (uint32_t i = 0; i < count; i++) {
                        const uint32_t i0 = shape_read_idx(ip0, idx16, i);
                        const uint32_t i1 = shape_read_idx(ip1, idx16, i);
                        const uint8_t* p0 = base_p + i0 * stride;
                        if (i0 == i1) {
                            memcpy(out_be + i * 3u, p0, 12u);
                        } else {
                            const uint8_t* p1 = base_p + i1 * stride;
                            alignas(16) uint32_t t0[4] = {}, t1[4] = {};
                            memcpy(t0, p0, 12u);
                            memcpy(t1, p1, 12u);
                            const float32x4_t f0 = vreinterpretq_f32_u8(vrev32q_u8(vreinterpretq_u8_u32(vld1q_u32(t0))));
                            const float32x4_t f1 = vreinterpretq_f32_u8(vrev32q_u8(vreinterpretq_u8_u32(vld1q_u32(t1))));
                            const float32x4_t vf = vmlaq_f32(vmulq_f32(f0, v_w0), f1, v_w1);
                            vst1q_u8(reinterpret_cast<uint8_t*>(out_be + i * 3u), vrev32q_u8(vreinterpretq_u8_f32(vf)));
                        }
                    }
                    return;
                } else {
                    float v0[9], v1[9];
                    for (uint32_t i = 0; i < count; i++) {
                        const uint32_t i0 = shape_read_idx(ip0, idx16, i);
                        const uint32_t i1 = shape_read_idx(ip1, idx16, i);
                        float* dst = out_le + i * ncomp;
                        if (i0 == i1) {
                            shape_decode_elem(comp_type, inv_scale, stride, base_p, i0, ncomp, dst);
                        } else {
                            shape_decode_elem(comp_type, inv_scale, stride, base_p, i0, ncomp, v0);
                            shape_decode_elem(comp_type, inv_scale, stride, base_p, i1, ncomp, v1);
                            for (uint32_t k = 0; k < ncomp; k++) dst[k] = v0[k] + frac * (v1[k] - v0[k]);
                        }
                    }
                }
            }
        } else {
            // Additive blend: base shape 0 + sum_{k: w[k] > 0} w[k] * shape[k+1]
            const uint32_t blend_ptr = ram_r32(shape + 28u);
            const uint8_t* ip0 = g_mem + (ram_r32(idx_lst + 0u) & 0x01FFFFFFu);
            for (uint32_t i = 0; i < count; i++) {
                shape_decode_elem(comp_type, inv_scale, stride, base_p,
                                  shape_read_idx(ip0, idx16, i), ncomp, out_le + i * ncomp);
            }
            for (uint32_t s = 0; s < nb_shape; s++) {
                const float w = rd_f32(blend_ptr + s * 4u);
                if (w <= 0.0f) continue;
                const uint8_t* ips = g_mem + (ram_r32(idx_lst + (s + 1u) * 4u) & 0x01FFFFFFu);
                float tmp[9];
                for (uint32_t i = 0; i < count; i++) {
                    shape_decode_elem(comp_type, inv_scale, stride, base_p,
                                      shape_read_idx(ips, idx16, i), ncomp, tmp);
                    float* dst = out_le + i * ncomp;
                    for (uint32_t k = 0; k < ncomp; k++) dst[k] += tmp[k] * w;
                }
            }
        }
        shape_bswap_floats(out_le, out_be, count * ncomp);
    };

    if (__builtin_expect(ram_r32(gx + 1268u) != 0u, 0)) {
        do_gx_set_dirty_state(c, gx);
    }
    if (__builtin_expect(ram_r32(gx) == 0u, 0)) {
        ram_w16(gx + 2u, 1u);
    }

    const uint32_t dl_addr = ram_r32(pobj + 16u);
    const uint32_t dl_size = ((uint32_t)ram_r16(pobj + 14u)) << 5;

    // Fast path for non-recorded 3D shape-anim meshes (e.g. Cobalt Coast ocean waves):
    // Evaluate morphed LE float3 pos/nrm directly into g_vita_sa_ring and emit a 21-byte
    // 0x42 command instead of unrolling 254 KB/frame of BE GX_DIRECT vertices through the FIFO!
    const bool sa_fast_pn = (n_attrs >= 2u && attrs[0].kind == 1u && attrs[1].kind == 2u && has_nrm && !is_nbt);
    const bool sa_fast_po = (n_attrs >= 1u && attrs[0].kind == 1u && !has_nrm && (n_attrs == 1u || attrs[1].kind == 0u));
    uint32_t sa_tail_bytes = 0u;
    bool sa_tail_ok = false;
    if (sa_fast_pn) {
        sa_tail_ok = true;
        for (uint32_t ai = 2u; ai < n_attrs; ai++) {
            if (attrs[ai].kind != 0u) { sa_tail_ok = false; break; }
            sa_tail_bytes += attrs[ai].in_sz;
        }
    } else if (sa_fast_po) {
        sa_tail_ok = true;
        for (uint32_t ai = 1u; ai < n_attrs; ai++) {
            if (attrs[ai].kind != 0u) { sa_tail_ok = false; break; }
            sa_tail_bytes += attrs[ai].in_sz;
        }
    }
    if (__builtin_expect(g_stree_rec == nullptr && g_dtree_rec == nullptr &&
                         sa_tail_ok && sa_tail_bytes <= 16u &&
                         g_vita_direct_ok != 0u && g_gp_len == 0u, 1)) {
        static constexpr uint32_t kSaRingCap = 262144u;
        static uint32_t s_sa_ring_pos = 0u;
        const uint32_t pos_floats = (nb_vtx * 3u + 4u + 3u) & ~3u;
        const uint32_t nrm_floats = has_nrm ? ((nb_nrm * 3u + 4u + 3u) & ~3u) : 0u;
        const uint32_t total_floats = pos_floats + nrm_floats;
        if (total_floats <= kSaRingCap) {
            if (s_sa_ring_pos + total_floats > kSaRingCap) s_sa_ring_pos = 0u;
            const uint32_t pos_off = s_sa_ring_pos;
            const uint32_t nrm_off = has_nrm ? (pos_off + pos_floats) : 0xFFFFFFFFu;
            s_sa_ring_pos += total_floats;

            auto eval_stream_le = [&](uint32_t desc, uint32_t idx_lst, uint32_t count, float* out_le) {
                const bool     idx16     = (ram_r32(desc + 4u) == 3u);
                const uint32_t comp_type = ram_r32(desc + 12u);
                const float    inv_scale = (comp_type == 4u) ? 1.0f : ldexpf(1.0f, -(int)ram_r8(desc + 16u));
                const uint32_t stride    = ram_r16(desc + 18u);
                const uint8_t* base_p    = g_mem + (ram_r32(desc + 20u) & 0x01FFFFFFu);

                if ((sflags & 1u) != 0u) {
                    const float f = rd_f32(shape + 28u);
                    int32_t s0 = (int32_t)f;
                    if (s0 < 0) s0 = 0;
                    if (s0 > (int32_t)nb_shape - 1) s0 = (int32_t)nb_shape - 1;
                    const int32_t s1 = (s0 + 1 < (int32_t)nb_shape) ? (s0 + 1) : ((int32_t)nb_shape - 1);
                    float frac = f - (float)s0;
                    if (frac < 0.0f) frac = 0.0f;
                    else if (frac > 1.0f) frac = 1.0f;
                    const uint8_t* ip0 = g_mem + (ram_r32(idx_lst + (uint32_t)s0 * 4u) & 0x01FFFFFFu);
                    if (s0 == s1 || frac == 0.0f) {
                        if (comp_type == 4u) {
                            if (idx16) {
                                const uint16_t* ip0_16 = reinterpret_cast<const uint16_t*>(ip0);
                                for (uint32_t i = 0; i < count; i++) {
                                    const uint8_t* p0 = base_p + (uint32_t)__builtin_bswap16(ip0_16[i]) * stride;
                                    vst1q_f32(out_le + i * 3u, vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(p0))));
                                }
                            } else {
                                for (uint32_t i = 0; i < count; i++) {
                                    const uint8_t* p0 = base_p + (uint32_t)ip0[i] * stride;
                                    vst1q_f32(out_le + i * 3u, vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(p0))));
                                }
                            }
                            return;
                        } else if (comp_type == 3u) {
                            const float32x4_t v_sc = vdupq_n_f32(inv_scale);
                            for (uint32_t i = 0; i < count; i++) {
                                const uint8_t* p0 = base_p + shape_read_idx(ip0, idx16, i) * stride;
                                uint64_t r0 = 0u;
                                memcpy(&r0, p0, 6u);
                                const int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vreinterpret_u8_u64(vcreate_u64(r0))));
                                vst1q_f32(out_le + i * 3u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(s16)), v_sc));
                            }
                            return;
                        }
                        for (uint32_t i = 0; i < count; i++) {
                            shape_decode_elem(comp_type, inv_scale, stride, base_p,
                                              shape_read_idx(ip0, idx16, i), 3u, out_le + i * 3u);
                        }
                        return;
                    }
                    const uint8_t* ip1 = g_mem + (ram_r32(idx_lst + (uint32_t)s1 * 4u) & 0x01FFFFFFu);
                    if (comp_type == 4u) {
                        const float32x4_t v_w0 = vdupq_n_f32(1.0f - frac);
                        const float32x4_t v_w1 = vdupq_n_f32(frac);
                        if (idx16) {
                            const uint16_t* ip0_16 = reinterpret_cast<const uint16_t*>(ip0);
                            const uint16_t* ip1_16 = reinterpret_cast<const uint16_t*>(ip1);
                            for (uint32_t i = 0; i < count; i++) {
                                const uint32_t i0 = __builtin_bswap16(ip0_16[i]);
                                const uint32_t i1 = __builtin_bswap16(ip1_16[i]);
                                const float32x4_t f0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(base_p + i0 * stride)));
                                if (i0 == i1) {
                                    vst1q_f32(out_le + i * 3u, f0);
                                } else {
                                    const float32x4_t f1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(base_p + i1 * stride)));
                                    vst1q_f32(out_le + i * 3u, vmlaq_f32(vmulq_f32(f0, v_w0), f1, v_w1));
                                }
                            }
                        } else {
                            for (uint32_t i = 0; i < count; i++) {
                                const uint32_t i0 = ip0[i];
                                const uint32_t i1 = ip1[i];
                                const float32x4_t f0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(base_p + i0 * stride)));
                                if (i0 == i1) {
                                    vst1q_f32(out_le + i * 3u, f0);
                                } else {
                                    const float32x4_t f1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(base_p + i1 * stride)));
                                    vst1q_f32(out_le + i * 3u, vmlaq_f32(vmulq_f32(f0, v_w0), f1, v_w1));
                                }
                            }
                        }
                        return;
                    } else if (comp_type == 3u) {
                        const float32x4_t v_sc = vdupq_n_f32(inv_scale);
                        const float32x4_t v_w0 = vdupq_n_f32((1.0f - frac) * inv_scale);
                        const float32x4_t v_w1 = vdupq_n_f32(frac * inv_scale);
                        for (uint32_t i = 0; i < count; i++) {
                            const uint32_t i0 = shape_read_idx(ip0, idx16, i);
                            const uint32_t i1 = shape_read_idx(ip1, idx16, i);
                            uint64_t r0 = 0u;
                            memcpy(&r0, base_p + i0 * stride, 6u);
                            const int16x4_t a16 = vreinterpret_s16_u8(vrev16_u8(vreinterpret_u8_u64(vcreate_u64(r0))));
                            if (i0 == i1) {
                                vst1q_f32(out_le + i * 3u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(a16)), v_sc));
                            } else {
                                uint64_t r1 = 0u;
                                memcpy(&r1, base_p + i1 * stride, 6u);
                                const int16x4_t b16 = vreinterpret_s16_u8(vrev16_u8(vreinterpret_u8_u64(vcreate_u64(r1))));
                                vst1q_f32(out_le + i * 3u,
                                          vmlaq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(a16)), v_w0),
                                                    vcvtq_f32_s32(vmovl_s16(b16)), v_w1));
                            }
                        }
                        return;
                    }
                    float v0[3], v1[3];
                    for (uint32_t i = 0; i < count; i++) {
                        const uint32_t i0 = shape_read_idx(ip0, idx16, i);
                        const uint32_t i1 = shape_read_idx(ip1, idx16, i);
                        float* dst = out_le + i * 3u;
                        if (i0 == i1) {
                            shape_decode_elem(comp_type, inv_scale, stride, base_p, i0, 3u, dst);
                        } else {
                            shape_decode_elem(comp_type, inv_scale, stride, base_p, i0, 3u, v0);
                            shape_decode_elem(comp_type, inv_scale, stride, base_p, i1, 3u, v1);
                            dst[0] = v0[0] + frac * (v1[0] - v0[0]);
                            dst[1] = v0[1] + frac * (v1[1] - v0[1]);
                            dst[2] = v0[2] + frac * (v1[2] - v0[2]);
                        }
                    }
                } else {
                    const uint32_t blend_ptr = ram_r32(shape + 28u);
                    const uint8_t* ip0 = g_mem + (ram_r32(idx_lst + 0u) & 0x01FFFFFFu);
                    for (uint32_t i = 0; i < count; i++) {
                        shape_decode_elem(comp_type, inv_scale, stride, base_p,
                                          shape_read_idx(ip0, idx16, i), 3u, out_le + i * 3u);
                    }
                    for (uint32_t s = 0; s < nb_shape; s++) {
                        const float w = rd_f32(blend_ptr + s * 4u);
                        if (w <= 0.0f) continue;
                        const uint8_t* ips = g_mem + (ram_r32(idx_lst + (s + 1u) * 4u) & 0x01FFFFFFu);
                        float tmp[3];
                        for (uint32_t i = 0; i < count; i++) {
                            shape_decode_elem(comp_type, inv_scale, stride, base_p,
                                              shape_read_idx(ips, idx16, i), 3u, tmp);
                            float* dst = out_le + i * 3u;
                            dst[0] += tmp[0] * w; dst[1] += tmp[1] * w; dst[2] += tmp[2] * w;
                        }
                    }
                }
            };

            eval_stream_le(vdesc, vidx_lst, nb_vtx, g_vita_sa_ring + pos_off);
            if (has_nrm) {
                eval_stream_le(ndesc, nidx_lst, nb_nrm, g_vita_sa_ring + nrm_off);
            }
            if (__builtin_expect(g_vita_dir_ptr == nullptr || g_vita_dir_ptr + 21u > g_vita_dir_end, 0)) {
                if (!gp_dir_reserve(21u)) return false;
            }
            if (__builtin_expect(g_vita_dir_ptr != nullptr && g_gp_len == 0u &&
                                 g_vita_dir_ptr + 21u <= g_vita_dir_end, 1)) {
                uint8_t* p = g_vita_dir_ptr;
                const uint32_t be_addr = bswap32(dl_addr);
                const uint32_t be_size = bswap32(dl_size);
                const uint32_t be_poff = bswap32(pos_off);
                const uint32_t be_noff = bswap32(nrm_off);
                p[0] = 0x42u;
                memcpy(p + 1,  &be_addr, 4u);
                memcpy(p + 5,  &be_size, 4u);
                memcpy(p + 9,  &be_poff, 4u);
                memcpy(p + 13, &be_noff, 4u);
                p[17] = (uint8_t)((attrs[0].in_sz == 2u ? 1u : 0u) |
                                  (has_nrm ? 2u : 0u) |
                                  ((has_nrm && attrs[1].in_sz == 2u) ? 4u : 0u));
                p[18] = (uint8_t)sa_tail_bytes;
                p[19] = 0u;
                p[20] = 0u;
                g_vita_dir_ptr = p + 21u;
                return true;
            }
        }
    }

    // Exact shape-anim GP stream cache: avoids re-interpolating + re-unrolling when blend weight is unchanged
    // (e.g. 30Hz-keyed animations, static/idle frames, or multi-pass draws of the same shape).
    const uint32_t vbase_be = raw32(vdesc + 20u);
    uint32_t blend_sig = 0u;
    if ((sflags & 1u) != 0u) {
        blend_sig = raw32(shape + 28u);
    } else {
        const uint32_t bp = ram_r32(shape + 28u);
        blend_sig = (bp >= 0x80000000u && bp + nb_shape * 4u <= 0x81800000u)
                        ? quick_words_hash(phys_ptr(bp), nb_shape) : 0u;
    }
    struct ShapeGpCache {
        uint32_t pobj, shape, dl_addr, dl_size, sflags, vbase_be, blend_sig, prev_sig, used;
        bool has_prev;
        std::vector<uint8_t> data;
    };
    static ShapeGpCache s_sgc[16];
    static uint32_t s_sgc_rr = 0u;
    ShapeGpCache* sc_hit = nullptr;
    for (uint32_t i = 0; i < 16u; i++) {
        if (s_sgc[i].pobj == pobj && s_sgc[i].shape == shape && s_sgc[i].dl_addr == dl_addr &&
            s_sgc[i].dl_size == dl_size && s_sgc[i].sflags == sflags && s_sgc[i].vbase_be == vbase_be) {
            sc_hit = &s_sgc[i];
            break;
        }
    }
    if (sc_hit != nullptr && sc_hit->used > 0u && sc_hit->blend_sig == blend_sig) {
        const uint8_t* src = sc_hit->data.data();
        uint32_t rem = sc_hit->used;
        while (rem > 0u) {
            const uint32_t chunk = (rem > 32768u) ? 32768u : rem;
            if (__builtin_expect(g_vita_dir_ptr == nullptr || g_vita_dir_ptr + chunk > g_vita_dir_end, 0)) {
                if (!gp_dir_reserve(chunk)) return false;
            }
            if (__builtin_expect(g_vita_dir_ptr == nullptr || g_gp_len != 0u ||
                                 g_vita_dir_ptr + chunk > g_vita_dir_end, 0)) return false;
            memcpy(g_vita_dir_ptr, src, chunk);
            g_vita_dir_ptr += chunk;
            src += chunk;
            rem -= chunk;
        }
        return true;
    }

    eval_stream(vdesc, vidx_lst, nb_vtx, 3u, s_pos_le, s_pos_be);
    if (has_nrm) {
        eval_stream(ndesc, nidx_lst, nb_nrm, nrm_comps, s_nrm_le, s_nrm_be);
    }

    if (sc_hit == nullptr) {
        sc_hit = &s_sgc[(s_sgc_rr++) & 15u];
        sc_hit->pobj = pobj; sc_hit->shape = shape; sc_hit->dl_addr = dl_addr;
        sc_hit->dl_size = dl_size; sc_hit->sflags = sflags; sc_hit->vbase_be = vbase_be;
        sc_hit->has_prev = false;
        sc_hit->prev_sig = 0u;
    }
    // Only pay the memcpy cost to cache the unrolled GP stream once a blend_sig repeats
    // (avoids copying up to 196 KB/frame for 60Hz continuously morphing shapes like Cobalt Coast waves).
    bool rec_sc = (sc_hit->has_prev && sc_hit->prev_sig == blend_sig);
    sc_hit->prev_sig = blend_sig;
    sc_hit->has_prev = true;
    sc_hit->blend_sig = blend_sig;
    sc_hit->used = 0u;

    const uint8_t* const dl = g_mem + (dl_addr & 0x01FFFFFFu);
    uint32_t off = 0u;
    while (off + 3u <= dl_size) {
        const uint8_t cmd = dl[off];
        if ((cmd & 0xF8u) == 0u) break;
        const uint32_t nverts = ((uint32_t)dl[off + 1u] << 8) | (uint32_t)dl[off + 2u];
        off += 3u;
        const uint32_t total = 3u + nverts * out_vtx_bytes;
        if (total > 65536u) return false;
        if (__builtin_expect(g_vita_dir_ptr == nullptr || g_vita_dir_ptr + total > g_vita_dir_end, 0)) {
            if (!gp_dir_reserve(total)) return false;
        }
        if (__builtin_expect(g_vita_dir_ptr == nullptr || g_gp_len != 0u ||
                             g_vita_dir_ptr + total > g_vita_dir_end, 0)) return false;
        uint8_t* dst = g_vita_dir_ptr;
        dst[0] = cmd;
        dst[1] = (uint8_t)(nverts >> 8);
        dst[2] = (uint8_t)nverts;
        dst += 3u;
        // Fast specialized unroll for common shape-anim layouts:
        // (A) POS(1/2B) + NRM(1/2B) + fixed trailing raw bytes (UV/color)
        // (B) POS(1/2B) + fixed trailing raw bytes (no NRM)
        const bool fast_pos_nrm = (n_attrs >= 2u && attrs[0].kind == 1u && attrs[1].kind == 2u);
        const bool fast_pos_only = (n_attrs >= 1u && attrs[0].kind == 1u && (n_attrs == 1u || attrs[1].kind == 0u));
        uint32_t tail_bytes = 0u;
        bool tail_raw_ok = false;
        if (fast_pos_nrm) {
            tail_raw_ok = true;
            for (uint32_t ai = 2u; ai < n_attrs; ai++) {
                if (attrs[ai].kind != 0u) { tail_raw_ok = false; break; }
                tail_bytes += attrs[ai].in_sz;
            }
        } else if (fast_pos_only) {
            tail_raw_ok = true;
            for (uint32_t ai = 1u; ai < n_attrs; ai++) {
                if (attrs[ai].kind != 0u) { tail_raw_ok = false; break; }
                tail_bytes += attrs[ai].in_sz;
            }
        }
        const uint8_t* sp = dl + off;
        if (fast_pos_nrm && tail_raw_ok) {
            const bool p16 = (attrs[0].in_sz == 2u);
            const bool n16 = (attrs[1].in_sz == 2u);
            for (uint32_t vi = 0; vi < nverts; vi++) {
                const uint32_t pi = p16 ? (((uint32_t)sp[0] << 8) | sp[1]) : (uint32_t)sp[0];
                sp += attrs[0].in_sz;
                const uint32_t ni = n16 ? (((uint32_t)sp[0] << 8) | sp[1]) : (uint32_t)sp[0];
                sp += attrs[1].in_sz;
                memcpy(dst, s_pos_be + pi * 3u, 12u);
                memcpy(dst + 12u, s_nrm_be + ni * 3u, 12u);
                dst += 24u;
                if (tail_bytes == 1u) { *dst++ = *sp++; }
                else if (tail_bytes == 2u) { dst[0] = sp[0]; dst[1] = sp[1]; dst += 2u; sp += 2u; }
                else if (tail_bytes == 4u) { memcpy(dst, sp, 4u); dst += 4u; sp += 4u; }
                else if (tail_bytes > 0u) { memcpy(dst, sp, tail_bytes); dst += tail_bytes; sp += tail_bytes; }
            }
            off = (uint32_t)(sp - dl);
        } else if (fast_pos_only && tail_raw_ok) {
            const bool p16 = (attrs[0].in_sz == 2u);
            for (uint32_t vi = 0; vi < nverts; vi++) {
                const uint32_t pi = p16 ? (((uint32_t)sp[0] << 8) | sp[1]) : (uint32_t)sp[0];
                sp += attrs[0].in_sz;
                memcpy(dst, s_pos_be + pi * 3u, 12u);
                dst += 12u;
                if (tail_bytes == 1u) { *dst++ = *sp++; }
                else if (tail_bytes == 2u) { dst[0] = sp[0]; dst[1] = sp[1]; dst += 2u; sp += 2u; }
                else if (tail_bytes == 4u) { memcpy(dst, sp, 4u); dst += 4u; sp += 4u; }
                else if (tail_bytes > 0u) { memcpy(dst, sp, tail_bytes); dst += tail_bytes; sp += tail_bytes; }
            }
            off = (uint32_t)(sp - dl);
        } else {
            for (uint32_t vi = 0; vi < nverts; vi++) {
                for (uint32_t ai = 0; ai < n_attrs; ai++) {
                    const uint8_t kind = attrs[ai].kind;
                    const uint8_t sz   = attrs[ai].in_sz;
                    if (kind == 0u) {
                        if (sz == 1u) { *dst++ = dl[off++]; }
                        else if (sz == 2u) { dst[0] = dl[off]; dst[1] = dl[off + 1u]; dst += 2u; off += 2u; }
                        else if (sz == 3u) { dst[0] = dl[off]; dst[1] = dl[off + 1u]; dst[2] = dl[off + 2u]; dst += 3u; off += 3u; }
                        else { memcpy(dst, dl + off, 4u); dst += 4u; off += 4u; }
                    } else {
                        const uint32_t idx = (sz == 2u) ? (((uint32_t)dl[off] << 8) | (uint32_t)dl[off + 1u]) : (uint32_t)dl[off];
                        off += sz;
                        if (kind == 1u) {
                            memcpy(dst, s_pos_be + idx * 3u, 12u);
                            dst += 12u;
                        } else if (kind == 2u) {
                            memcpy(dst, s_nrm_be + idx * 3u, 12u);
                            dst += 12u;
                        } else {
                            memcpy(dst, s_nrm_be + idx * 9u, 36u);
                            dst += 36u;
                        }
                    }
                }
            }
        }
        if (rec_sc) {
            const uint32_t chunk_sz = (uint32_t)(dst - g_vita_dir_ptr);
            if (sc_hit->used + chunk_sz <= 196608u) {
                if (sc_hit->data.size() < sc_hit->used + chunk_sz) {
                    sc_hit->data.resize((sc_hit->used + chunk_sz + 4095u) & ~4095u);
                }
                memcpy(sc_hit->data.data() + sc_hit->used, g_vita_dir_ptr, chunk_sz);
                sc_hit->used += chunk_sz;
            } else {
                sc_hit->used = 0u;
                rec_sc = false;
            }
        }
        g_vita_dir_ptr = dst;
    }
    return true;
}
#endif

static inline void do_hsd_pobj_disp(CPU* c, uint32_t pobj, uint32_t vmtx, uint32_t pmtx, uint32_t rmode, const float* pmtx_le = nullptr) {
    const uint16_t flags = ram_r16(pobj + 12u);
    if (flags & 0x800u) return;

    const uint32_t cull = flags & 0xC000u;
    if (cull == 0xC000u) return;
    if (cull == 0x0000u)      do_hsd_state_set_cull_mode(c, 0u);
    else if (cull == 0x4000u) do_hsd_state_set_cull_mode(c, 1u);
    else if (cull == 0x8000u) do_hsd_state_set_cull_mode(c, 2u);

    const uint32_t cls = ram_r32(pobj);
    const uint32_t setup_mtx = ram_r32(cls + 64u);
#ifdef __vita__
    const bool prof = jp_on();
    const uint64_t t_p0 = prof ? sceKernelGetProcessTimeWide() : 0u;
    if (prof) {
        g_jp.n_pobj++;
        if (g_stree_rec == nullptr && g_dtree_rec == nullptr) {
            g_jp.slow_pobj[g_jp_slow_src]++;
        }
    }
#endif
    if (setup_mtx == 0x800F8300u) {
        do_hsd_pobj_load_mtx(c, pobj, vmtx, pmtx, pmtx_le);
    } else {
        c->r[3] = pobj;
        c->r[4] = vmtx;
        c->r[5] = pmtx;
        c->r[6] = rmode;
        call_indirect(c, setup_mtx);
#ifdef __vita__
        g_dctx.valid = false;
#endif
    }
#ifdef __vita__
    const uint64_t t_p1 = prof ? sceKernelGetProcessTimeWide() : 0u;
    if (prof) g_jp.t_pobj_mtx += (t_p1 - t_p0);
#endif

#ifdef __vita__
    const uint32_t gx = g_dctx.valid ? g_dctx.gx : gx_data_ptr(c);
#else
    const uint32_t gx = gx_data_ptr(c);
#endif
    const uint32_t r13 = c->r[13];
    const uint32_t verts = ram_r32(pobj + 8u);
    const uint16_t flags2 = ram_r16(pobj + 12u);

    if ((flags2 & 0x3000u) == 0x1000u) {
        for (uint32_t v = verts; ; v += 24u) {
            const uint32_t attr = ram_r32(v);
            if ((int32_t)attr == 255) break;
            if (ram_r32(v + 4u) != 1u && attr != 9u && attr != 10u && attr != 25u) {
                do_gx_set_array(gx, attr, ram_r32(v + 20u), ram_r16(v + 18u) & 0xFFu);
            }
        }
        ram_w32(r13 + (uint32_t)-21756, 0u);
        do_gx_clear_vtx_desc(gx);
        for (uint32_t v = verts; ; v += 24u) {
            const uint32_t attr = ram_r32(v);
            if ((int32_t)attr == 255) break;
            if (attr == 9u || attr == 10u || attr == 25u) {
                do_gx_set_vtx_desc(gx, attr, 1u);
                do_gx_set_vtx_attr_fmt(gx, 0u, attr, ram_r32(v + 8u), 4u, 0u);
            } else {
                do_gx_set_vtx_desc(gx, attr, ram_r32(v + 4u));
                if ((int32_t)attr < 0 || (int32_t)attr >= 9) {
                    do_gx_set_vtx_attr_fmt(gx, 0u, attr, ram_r32(v + 8u), ram_r32(v + 12u), ram_r8(v + 16u));
                }
            }
        }
        ram_w32(r13 + (uint32_t)-21752, 0u);
        if (__builtin_expect(ram_r32(pobj + 20u) == 0u, 0)) {
            c->r[3] = r13 + (uint32_t)-24600;
            c->r[4] = 0x77Au;
            c->r[5] = 0x802A976Cu;
            fn_801125DC(c);
        }
#ifdef __vita__
        const uint64_t t_sa0 = prof ? sceKernelGetProcessTimeWide() : 0u;
        if (__builtin_expect(do_hsd_pobj_disp_shape_anim_fast(c, gx, pobj), 1)) {
            if (prof) { g_jp.t_shape += sceKernelGetProcessTimeWide() - t_sa0; g_jp.n_shape++; }
            return;
        }
#endif
        c->r[3] = pobj;
        fn_800F75AC(c);
        return;
    }

    const uint32_t arr_cache = r13 + (uint32_t)-21756;
    const uint32_t vcd_cache = r13 + (uint32_t)-21752;
    const bool need_arr = (ram_r32(arr_cache) != verts);
    const bool need_vcd = (ram_r32(vcd_cache) != verts);
#ifdef __vita__
    if (__builtin_expect(need_arr || need_vcd, 0)) {
        struct VtxDescCacheEntry {
            uint32_t verts;
            uint32_t s0, s4, s20;
            uint8_t  n_arr, hn, hb, valid;
            uint8_t  arr_attr[8];
            uint8_t  arr_stride[8];
            uint32_t arr_base[8];
            uint32_t vlo, vhi, nt;
            uint32_t va_mask, va_val;
            uint32_t vb_mask, vb_val;
            uint32_t vc_mask, vc_val;
        };
        static VtxDescCacheEntry s_vd[256] = {};
        const uint32_t s0 = raw32(verts);
        const uint32_t s4 = raw32(verts + 4u);
        const uint32_t s20 = (s0 != 0xFF000000u) ? raw32(verts + 20u) : 0u;
        VtxDescCacheEntry& vce = s_vd[((verts >> 4) * 2654435761u) >> 24];
        bool vd_hit = (vce.valid != 0u && vce.verts == verts &&
                       vce.s0 == s0 && vce.s4 == s4 && vce.s20 == s20);
        if (!vd_hit) {
            uint8_t n_arr = 0u, hn = 0u, hb = 0u;
            uint32_t vlo = 0x200u, vhi = 0u, nt = 0u;
            uint32_t va_m = 0xFFFFFFFFu, va_v = 0u;
            uint32_t vb_m = 0xFFFFFFFFu, vb_v = 0u;
            uint32_t vc_m = 0xFFFFFFFFu, vc_v = 0u;
            bool ok_cache = true;
            for (uint32_t v = verts; ; v += 24u) {
                const uint32_t attr = ram_r32(v);
                if ((int32_t)attr == 255) break;
                const uint32_t type = ram_r32(v + 4u);
                if (type != 1u) {
                    if (n_arr < 8u) {
                        vce.arr_attr[n_arr] = (uint8_t)attr;
                        vce.arr_stride[n_arr] = (uint8_t)(ram_r16(v + 18u) & 0xFFu);
                        vce.arr_base[n_arr] = ram_r32(v + 20u);
                        n_arr++;
                    } else {
                        ok_cache = false;
                    }
                }
                if (attr <= 8u) {
                    const uint32_t m = 1u << attr;
                    vlo = (vlo & ~m) | ((type & 1u) << attr);
                } else if (attr == 9u) {
                    vlo = (vlo & 0xFFFFF9FFu) | ((type & 3u) << 9);
                } else if (attr == 10u) {
                    if (type != 0u) { hn = 1u; hb = 0u; nt = type; } else { hn = 0u; }
                } else if (attr == 25u) {
                    if (type != 0u) { hb = 1u; hn = 0u; nt = type; } else { hb = 0u; }
                } else if (attr == 11u) {
                    vlo = (vlo & 0xFFFF9FFFu) | ((type & 3u) << 13);
                } else if (attr == 12u) {
                    vlo = (vlo & 0xFFFE7FFFu) | ((type & 3u) << 15);
                } else if (attr >= 13u && attr <= 20u) {
                    const uint32_t sh = (attr - 13u) * 2u;
                    vhi = (vhi & ~(3u << sh)) | ((type & 3u) << sh);
                }
                if ((int32_t)attr < 0 || (int32_t)attr >= 9) {
                    const uint32_t cnt = ram_r32(v + 8u);
                    const uint32_t fmt = ram_r32(v + 12u);
                    const uint32_t frc = ram_r8(v + 16u);
                    switch (attr) {
                    case 9u:  va_m &= 0xFFFFFE00u; va_v = (va_v & 0xFFFFFE00u) | (cnt & 1u) | ((fmt & 7u) << 1) | ((frc & 0x1Fu) << 4); break;
                    case 10u:
                    case 25u: va_m &= 0x7FFFE1FFu; va_v = (va_v & 0x7FFFE1FFu) | ((fmt & 7u) << 10) | ((cnt == 2u) ? 0x80000200u : ((cnt & 1u) << 9)); break;
                    case 11u: va_m &= 0xFFFE1FFFu; va_v = (va_v & 0xFFFE1FFFu) | ((cnt & 1u) << 13) | ((fmt & 7u) << 14); break;
                    case 12u: va_m &= 0xFFE1FFFFu; va_v = (va_v & 0xFFE1FFFFu) | ((cnt & 1u) << 17) | ((fmt & 7u) << 18); break;
                    case 13u: va_m &= 0xC01FFFFFu; va_v = (va_v & 0xC01FFFFFu) | ((cnt & 1u) << 21) | ((fmt & 7u) << 22) | ((frc & 0x1Fu) << 25); break;
                    case 14u: vb_m &= 0xFFFFFE00u; vb_v = (vb_v & 0xFFFFFE00u) | (cnt & 1u) | ((fmt & 7u) << 1) | ((frc & 0x1Fu) << 4); break;
                    case 15u: vb_m &= 0xFFFC01FFu; vb_v = (vb_v & 0xFFFC01FFu) | ((cnt & 1u) << 9) | ((fmt & 7u) << 10) | ((frc & 0x1Fu) << 13); break;
                    case 16u: vb_m &= 0xF803FFFFu; vb_v = (vb_v & 0xF803FFFFu) | ((cnt & 1u) << 18) | ((fmt & 7u) << 19) | ((frc & 0x1Fu) << 22); break;
                    case 17u: vb_m &= 0x87FFFFFFu; vb_v = (vb_v & 0x87FFFFFFu) | ((cnt & 1u) << 27) | ((fmt & 7u) << 28);
                              vc_m &= 0xFFFFFFE0u; vc_v = (vc_v & 0xFFFFFFE0u) | (frc & 0x1Fu); break;
                    case 18u: vc_m &= 0xFFFFC01Fu; vc_v = (vc_v & 0xFFFFC01Fu) | ((cnt & 1u) << 5) | ((fmt & 7u) << 6) | ((frc & 0x1Fu) << 9); break;
                    case 19u: vc_m &= 0xFF803FFFu; vc_v = (vc_v & 0xFF803FFFu) | ((cnt & 1u) << 14) | ((fmt & 7u) << 15) | ((frc & 0x1Fu) << 18); break;
                    case 20u: vc_m &= 0x007FFFFFu; vc_v = (vc_v & 0x007FFFFFu) | ((cnt & 1u) << 23) | ((fmt & 7u) << 24) | ((frc & 0x1Fu) << 27); break;
                    default: break;
                    }
                }
            }
            if (hn != 0u || hb != 0u) vlo = (vlo & 0xFFFFE7FFu) | ((nt & 3u) << 11);
            else                      vlo &= 0xFFFFE7FFu;
            if (ok_cache) {
                vce.verts = verts; vce.s0 = s0; vce.s4 = s4; vce.s20 = s20;
                vce.n_arr = n_arr; vce.hn = hn; vce.hb = hb; vce.valid = 1u;
                vce.vlo = vlo; vce.vhi = vhi; vce.nt = nt;
                vce.va_mask = va_m; vce.va_val = va_v;
                vce.vb_mask = vb_m; vce.vb_val = vb_v;
                vce.vc_mask = vc_m; vce.vc_val = vc_v;
                vd_hit = true;
            }
        }
        if (vd_hit) {
            if (need_arr) {
                if (prof) g_jp.n_arr_miss++;
                for (uint8_t i = 0; i < vce.n_arr; i++) {
                    do_gx_set_array(gx, vce.arr_attr[i], vce.arr_base[i], vce.arr_stride[i]);
                }
                ram_w32(arr_cache, verts);
            }
            if (need_vcd) {
                if (prof) g_jp.n_vcd_miss++;
                const uint32_t old_vlo = ram_r32(gx + 20u);
                const uint32_t old_vhi = ram_r32(gx + 24u);
                const uint32_t old_va  = ram_r32(gx + 28u);
                const uint32_t old_vb  = ram_r32(gx + 60u);
                const uint32_t old_vc  = ram_r32(gx + 92u);
                const uint8_t  old_hn  = ram_r8(gx + 1052u);
                const uint8_t  old_hb  = ram_r8(gx + 1053u);
                const uint32_t va = (old_va & vce.va_mask) | vce.va_val;
                const uint32_t vb = (old_vb & vce.vb_mask) | vce.vb_val;
                const uint32_t vc = (old_vc & vce.vc_mask) | vce.vc_val;
                uint32_t dirty_add = 0u;
                if (vce.vlo != old_vlo || vce.vhi != old_vhi || vce.hn != old_hn || vce.hb != old_hb) {
                    ram_w32(gx + 20u, vce.vlo);
                    ram_w32(gx + 24u, vce.vhi);
                    ram_w8(gx + 1052u, vce.hn);
                    ram_w8(gx + 1053u, vce.hb);
                    if (vce.hn != 0u || vce.hb != 0u) ram_w32(gx + 1048u, vce.nt);
                    dirty_add |= 8u;
                }
                if (va != old_va || vb != old_vb || vc != old_vc) {
                    ram_w32(gx + 28u, va);
                    ram_w32(gx + 60u, vb);
                    ram_w32(gx + 92u, vc);
                    ram_w8(gx + 1267u, (uint8_t)(ram_r8(gx + 1267u) | 1u));
                    dirty_add |= 0x10u;
                }
                if (dirty_add != 0u) {
                    ram_w32(gx + 1268u, ram_r32(gx + 1268u) | dirty_add);
                }
                ram_w32(vcd_cache, verts);
            }
        } else {
            if (need_arr) {
                if (prof) g_jp.n_arr_miss++;
                for (uint32_t v = verts; ; v += 24u) {
                    const uint32_t attr = ram_r32(v);
                    if ((int32_t)attr == 255) break;
                    if (ram_r32(v + 4u) != 1u) {
                        do_gx_set_array(gx, attr, ram_r32(v + 20u), ram_r16(v + 18u) & 0xFFu);
                    }
                }
                ram_w32(arr_cache, verts);
            }
            if (need_vcd) {
                if (prof) g_jp.n_vcd_miss++;
                const uint32_t old_vlo = ram_r32(gx + 20u);
                const uint32_t old_vhi = ram_r32(gx + 24u);
                const uint32_t old_va  = ram_r32(gx + 28u);
                const uint32_t old_vb  = ram_r32(gx + 60u);
                const uint32_t old_vc  = ram_r32(gx + 92u);
                const uint8_t  old_hn  = ram_r8(gx + 1052u);
                const uint8_t  old_hb  = ram_r8(gx + 1053u);
                uint32_t vlo = 0x200u, vhi = 0u, nt = 0u;
                uint8_t hn = 0u, hb = 0u;
                uint32_t va = old_va, vb = old_vb, vc = old_vc;
                for (uint32_t v = verts; ; v += 24u) {
                    const uint32_t attr = ram_r32(v);
                    if ((int32_t)attr == 255) break;
                    const uint32_t type = ram_r32(v + 4u);
                    if (attr <= 8u) { const uint32_t m = 1u << attr; vlo = (vlo & ~m) | ((type & 1u) << attr); }
                    else if (attr == 9u) { vlo = (vlo & 0xFFFFF9FFu) | ((type & 3u) << 9); }
                    else if (attr == 10u) { if (type != 0u) { hn = 1u; hb = 0u; nt = type; } else { hn = 0u; } }
                    else if (attr == 25u) { if (type != 0u) { hb = 1u; hn = 0u; nt = type; } else { hb = 0u; } }
                    else if (attr == 11u) { vlo = (vlo & 0xFFFF9FFFu) | ((type & 3u) << 13); }
                    else if (attr == 12u) { vlo = (vlo & 0xFFFE7FFFu) | ((type & 3u) << 15); }
                    else if (attr >= 13u && attr <= 20u) { const uint32_t sh = (attr - 13u) * 2u; vhi = (vhi & ~(3u << sh)) | ((type & 3u) << sh); }
                    if ((int32_t)attr < 0 || (int32_t)attr >= 9) {
                        const uint32_t cnt = ram_r32(v + 8u), fmt = ram_r32(v + 12u), frc = ram_r8(v + 16u);
                        switch (attr) {
                        case 9u:  va = (va & 0xFFFFFE00u) | (cnt & 1u) | ((fmt & 7u) << 1) | ((frc & 0x1Fu) << 4); break;
                        case 10u:
                        case 25u: va = (va & 0x7FFFE1FFu) | ((fmt & 7u) << 10) | ((cnt == 2u) ? 0x80000200u : ((cnt & 1u) << 9)); break;
                        case 11u: va = (va & 0xFFFE1FFFu) | ((cnt & 1u) << 13) | ((fmt & 7u) << 14); break;
                        case 12u: va = (va & 0xFFE1FFFFu) | ((cnt & 1u) << 17) | ((fmt & 7u) << 18); break;
                        case 13u: va = (va & 0xC01FFFFFu) | ((cnt & 1u) << 21) | ((fmt & 7u) << 22) | ((frc & 0x1Fu) << 25); break;
                        case 14u: vb = (vb & 0xFFFFFE00u) | (cnt & 1u) | ((fmt & 7u) << 1) | ((frc & 0x1Fu) << 4); break;
                        case 15u: vb = (vb & 0xFFFC01FFu) | ((cnt & 1u) << 9) | ((fmt & 7u) << 10) | ((frc & 0x1Fu) << 13); break;
                        case 16u: vb = (vb & 0xF803FFFFu) | ((cnt & 1u) << 18) | ((fmt & 7u) << 19) | ((frc & 0x1Fu) << 22); break;
                        case 17u: vb = (vb & 0x87FFFFFFu) | ((cnt & 1u) << 27) | ((fmt & 7u) << 28); vc = (vc & 0xFFFFFFE0u) | (frc & 0x1Fu); break;
                        case 18u: vc = (vc & 0xFFFFC01Fu) | ((cnt & 1u) << 5) | ((fmt & 7u) << 6) | ((frc & 0x1Fu) << 9); break;
                        case 19u: vc = (vc & 0xFF803FFFu) | ((cnt & 1u) << 14) | ((fmt & 7u) << 15) | ((frc & 0x1Fu) << 18); break;
                        case 20u: vc = (vc & 0x007FFFFFu) | ((cnt & 1u) << 23) | ((fmt & 7u) << 24) | ((frc & 0x1Fu) << 27); break;
                        default: break;
                        }
                    }
                }
                if (hn != 0u || hb != 0u) vlo = (vlo & 0xFFFFE7FFu) | ((nt & 3u) << 11);
                else                      vlo &= 0xFFFFE7FFu;
                uint32_t dirty_add = 0u;
                if (vlo != old_vlo || vhi != old_vhi || hn != old_hn || hb != old_hb) {
                    ram_w32(gx + 20u, vlo); ram_w32(gx + 24u, vhi);
                    ram_w8(gx + 1052u, hn); ram_w8(gx + 1053u, hb);
                    if (hn != 0u || hb != 0u) ram_w32(gx + 1048u, nt);
                    dirty_add |= 8u;
                }
                if (va != old_va || vb != old_vb || vc != old_vc) {
                    ram_w32(gx + 28u, va); ram_w32(gx + 60u, vb); ram_w32(gx + 92u, vc);
                    ram_w8(gx + 1267u, (uint8_t)(ram_r8(gx + 1267u) | 1u));
                    dirty_add |= 0x10u;
                }
                if (dirty_add != 0u) ram_w32(gx + 1268u, ram_r32(gx + 1268u) | dirty_add);
                ram_w32(vcd_cache, verts);
            }
        }
    }
#else
    if (need_arr) {
        for (uint32_t v = verts; ; v += 24u) {
            const uint32_t attr = ram_r32(v);
            if ((int32_t)attr == 255) break;
            if (ram_r32(v + 4u) != 1u) {
                do_gx_set_array(gx, attr, ram_r32(v + 20u), ram_r16(v + 18u) & 0xFFu);
            }
        }
        ram_w32(arr_cache, verts);
    }

    if (need_vcd) {
        const uint32_t old_vlo = ram_r32(gx + 20u);
        const uint32_t old_vhi = ram_r32(gx + 24u);
        const uint32_t old_va  = ram_r32(gx + 28u);
        const uint32_t old_vb  = ram_r32(gx + 60u);
        const uint32_t old_vc  = ram_r32(gx + 92u);
        const uint8_t  old_hn  = ram_r8(gx + 1052u);
        const uint8_t  old_hb  = ram_r8(gx + 1053u);
        uint32_t vlo = 0x200u, vhi = 0u;
        uint8_t hn = 0u, hb = 0u;
        uint32_t nt = 0u;
        uint32_t va = old_va, vb = old_vb, vc = old_vc;
        for (uint32_t v = verts; ; v += 24u) {
            const uint32_t attr = ram_r32(v);
            if ((int32_t)attr == 255) break;
            const uint32_t type = ram_r32(v + 4u);
            if (attr <= 8u) {
                const uint32_t m = 1u << attr;
                vlo = (vlo & ~m) | ((type & 1u) << attr);
            } else if (attr == 9u) {
                vlo = (vlo & 0xFFFFF9FFu) | ((type & 3u) << 9);
            } else if (attr == 10u) {
                if (type != 0u) { hn = 1u; hb = 0u; nt = type; } else { hn = 0u; }
            } else if (attr == 25u) {
                if (type != 0u) { hb = 1u; hn = 0u; nt = type; } else { hb = 0u; }
            } else if (attr == 11u) {
                vlo = (vlo & 0xFFFF9FFFu) | ((type & 3u) << 13);
            } else if (attr == 12u) {
                vlo = (vlo & 0xFFFE7FFFu) | ((type & 3u) << 15);
            } else if (attr >= 13u && attr <= 20u) {
                const uint32_t sh = (attr - 13u) * 2u;
                vhi = (vhi & ~(3u << sh)) | ((type & 3u) << sh);
            }
            if ((int32_t)attr < 0 || (int32_t)attr >= 9) {
                const uint32_t cnt = ram_r32(v + 8u);
                const uint32_t fmt = ram_r32(v + 12u);
                const uint32_t frc = ram_r8(v + 16u);
                switch (attr) {
                case 9u:  va = (va & 0xFFFFFE00u) | (cnt & 1u) | ((fmt & 7u) << 1) | ((frc & 0x1Fu) << 4); break;
                case 10u:
                case 25u: va = (va & 0x7FFFE1FFu) | ((fmt & 7u) << 10) | ((cnt == 2u) ? 0x80000200u : ((cnt & 1u) << 9)); break;
                case 11u: va = (va & 0xFFFE1FFFu) | ((cnt & 1u) << 13) | ((fmt & 7u) << 14); break;
                case 12u: va = (va & 0xFFE1FFFFu) | ((cnt & 1u) << 17) | ((fmt & 7u) << 18); break;
                case 13u: va = (va & 0xC01FFFFFu) | ((cnt & 1u) << 21) | ((fmt & 7u) << 22) | ((frc & 0x1Fu) << 25); break;
                case 14u: vb = (vb & 0xFFFFFE00u) | (cnt & 1u) | ((fmt & 7u) << 1) | ((frc & 0x1Fu) << 4); break;
                case 15u: vb = (vb & 0xFFFC01FFu) | ((cnt & 1u) << 9) | ((fmt & 7u) << 10) | ((frc & 0x1Fu) << 13); break;
                case 16u: vb = (vb & 0xF803FFFFu) | ((cnt & 1u) << 18) | ((fmt & 7u) << 19) | ((frc & 0x1Fu) << 22); break;
                case 17u: vb = (vb & 0x87FFFFFFu) | ((cnt & 1u) << 27) | ((fmt & 7u) << 28); vc = (vc & 0xFFFFFFE0u) | (frc & 0x1Fu); break;
                case 18u: vc = (vc & 0xFFFFC01Fu) | ((cnt & 1u) << 5) | ((fmt & 7u) << 6) | ((frc & 0x1Fu) << 9); break;
                case 19u: vc = (vc & 0xFF803FFFu) | ((cnt & 1u) << 14) | ((fmt & 7u) << 15) | ((frc & 0x1Fu) << 18); break;
                case 20u: vc = (vc & 0x007FFFFFu) | ((cnt & 1u) << 23) | ((fmt & 7u) << 24) | ((frc & 0x1Fu) << 27); break;
                default: break;
                }
            }
        }
        if (hn != 0u || hb != 0u) vlo = (vlo & 0xFFFFE7FFu) | ((nt & 3u) << 11);
        else                      vlo &= 0xFFFFE7FFu;

        uint32_t dirty_add = 0u;
        if (vlo != old_vlo || vhi != old_vhi || hn != old_hn || hb != old_hb) {
            ram_w32(gx + 20u, vlo);
            ram_w32(gx + 24u, vhi);
            ram_w8(gx + 1052u, hn);
            ram_w8(gx + 1053u, hb);
            if (hn != 0u || hb != 0u) ram_w32(gx + 1048u, nt);
            dirty_add |= 8u;
        }
        if (va != old_va || vb != old_vb || vc != old_vc) {
            ram_w32(gx + 28u, va);
            ram_w32(gx + 60u, vb);
            ram_w32(gx + 92u, vc);
            ram_w8(gx + 1267u, (uint8_t)(ram_r8(gx + 1267u) | 1u));
            dirty_add |= 0x10u;
        }
        if (dirty_add != 0u) {
            ram_w32(gx + 1268u, ram_r32(gx + 1268u) | dirty_add);
        }
        ram_w32(vcd_cache, verts);
    }
#endif

#ifdef __vita__
    const uint64_t t_p2 = prof ? sceKernelGetProcessTimeWide() : 0u;
    if (prof) g_jp.t_pobj_vcd += (t_p2 - t_p1);
#endif
    const uint32_t dl_addr = ram_r32(pobj + 16u);
    const uint32_t dl_size = ((uint32_t)ram_r16(pobj + 14u)) << 5;
    do_gx_call_display_list(c, gx, dl_addr, dl_size);
#ifdef __vita__
    if (prof) g_jp.t_pobj_dl += (sceKernelGetProcessTimeWide() - t_p2);
#endif
}

extern "C" void hle_HSD_PObjDisp(CPU* c) {
    do_hsd_pobj_disp(c, c->r[3], c->r[4], c->r[5], c->r[6]);
}

static inline void do_hsd_dobj_disp(CPU* c, uint32_t dobj, uint32_t vmtx, uint32_t pmtx, uint32_t rmode, const float* pmtx_le = nullptr) {
    const uint32_t r13 = c->r[13];
    const uint32_t mobj = ram_r32(dobj + 8u);
    ram_w32(r13 + (uint32_t)-21844, mobj); // HSD_MObjSetCurrent

    const uint32_t no_mat = rmode & 0x04000000u;
    if (no_mat == 0u) {
        const uint32_t mcls = ram_r32(mobj);
        const uint32_t mdisp = ram_r32(mcls + 60u);
        if (mdisp == 0x800EC29Cu) {
            do_hsd_mobj_disp(c, mobj);
        } else {
            c->r[3] = mobj;
            c->r[4] = rmode;
            call_indirect(c, mdisp);
#ifdef __vita__
            g_dctx.valid = false;
            g_cur_tobj_cached_be = 0xFFFFFFFFu;
#endif
        }
    }

    for (uint32_t p = ram_r32(dobj + 12u); p != 0u; p = ram_r32(p + 4u)) {
        const uint32_t pcls = ram_r32(p);
        const uint32_t pdisp = ram_r32(pcls + 60u);
        if (pdisp == 0x800F8594u) {
            do_hsd_pobj_disp(c, p, vmtx, pmtx, rmode, pmtx_le);
        } else {
            c->r[3] = p;
            c->r[4] = vmtx;
            c->r[5] = pmtx;
            c->r[6] = rmode;
            call_indirect(c, pdisp);
#ifdef __vita__
            g_dctx.valid = false;
#endif
        }
    }

    if (no_mat == 0u) {
        const uint32_t mobj2 = ram_r32(dobj + 8u);
        const uint32_t mcls = ram_r32(mobj2);
        const uint32_t munset = ram_r32(mcls + 80u);
        if (munset == 0x800EC3E0u) {
            ram_w32(r13 + (uint32_t)-21956, 0u);
#ifdef __vita__
            g_cur_tobj_cached_be = 0u;
            g_cur_tobj_cmask = 0u;
#endif
        } else {
            c->r[3] = mobj2;
            c->r[4] = rmode;
            call_indirect(c, munset);
#ifdef __vita__
            g_dctx.valid = false;
            g_cur_tobj_cached_be = 0xFFFFFFFFu;
#endif
        }
    }

    ram_w32(r13 + (uint32_t)-21844, 0u);
}

extern "C" void hle_HSD_DObjDisp(CPU* c) {
    do_hsd_dobj_disp(c, c->r[3], c->r[4], c->r[5], c->r[6]);
}

static inline void do_hsd_jobj_set_current_fast(CPU* c, uint32_t jobj) {
    const uint32_t cur_addr = c->r[13] + (uint32_t)-21724;
    const uint32_t old = ram_r32(cur_addr);
    if (jobj != 0u) {
        const uint16_t nr = (uint16_t)(ram_r16(jobj + 4u) + 1u);
        if (__builtin_expect(nr == 0xFFFFu, 0)) {
            c->r[3] = jobj;
            fn_800FC66C(c);
            return;
        }
        ram_w16(jobj + 4u, nr);
    }
    if (old != 0u) {
        const uint16_t r = ram_r16(old + 4u);
        if (__builtin_expect(r == 0u || r == 0xFFFFu, 0)) {
            // Undo increment if we incremented jobj above, then defer to exact PPC ref_dec
            if (jobj != 0u) ram_w16(jobj + 4u, (uint16_t)(ram_r16(jobj + 4u) - 1u));
            c->r[3] = jobj;
            fn_800FC66C(c);
            return;
        }
        ram_w16(old + 4u, (uint16_t)(r - 1u));
    }
    ram_w32(cur_addr, jobj);
}

static inline void do_hsd_jobj_disp(CPU* c, uint32_t jobj, uint32_t vmtx, uint32_t pmtx,
                                    uint32_t pass_raw, uint32_t rmode, const float* pmtx_le = nullptr) {
    const uint32_t r13  = c->r[13];
    const uint32_t pass = pass_raw << 1;

    do_hsd_jobj_set_current_fast(c, jobj);
#ifdef __vita__
    if (g_dtree_rec != nullptr) g_dtree_spec_jobj = 0u;
    if (g_stree_rec != nullptr) g_stree_spec_jobj = 0u;
#endif
    if ((rmode & 0x04000000u) == 0u && (ram_r32(jobj + 20u) & 0x10000u) != 0u) {
        const int32_t nl = (int32_t)ram_r32(r13 + (uint32_t)-21808);
        bool has_spec_light = false;
        for (int32_t li = 0; li < nl && li < 8; li++) {
            const uint32_t lo = ram_r32(0x8031D268u + (uint32_t)li * 4u);
            if (lo != 0u && ram_r32(lo + 144u) != 0u) { has_spec_light = true; break; }
        }
        if (has_spec_light) {
            c->r[3] = pmtx;
            fn_800EF56C(c);
#ifdef __vita__
            g_spec_epoch++;
            g_dctx.valid = false;
            if (g_dtree_rec != nullptr) g_dtree_spec_jobj = jobj;
            if (g_stree_rec != nullptr) g_stree_spec_jobj = jobj;
#endif
        }
    }
    // Inline HSD_PObjClearMtxMark(0, 0)
    memset(g_mem + 0x0031D2C0u, 0, 16u);

    uint32_t d_idx = 0u;
    for (uint32_t d = ram_r32(jobj + 24u); d != 0u; d = ram_r32(d + 4u), d_idx++) {
#ifdef __vita__
        if (__builtin_expect(d_idx < 64u && ((g_dtree_dobj_mask >> d_idx) & 1ULL) == 0ULL, 0)) continue;
#endif
        const uint32_t df = ram_r32(d + 20u);
        if ((df & 1u) != 0u || (df & pass) == 0u) continue;
        ram_w32(r13 + (uint32_t)-21964, d); // Inline HSD_DObjSetCurrent(d)
        const uint32_t dcls = ram_r32(d);
        const uint32_t ddisp = ram_r32(dcls + 60u);
        if (ddisp == 0x800E67B8u) {
            do_hsd_dobj_disp(c, d, vmtx, pmtx, rmode, pmtx_le);
        } else {
            c->r[3] = d;
            c->r[4] = vmtx;
            c->r[5] = pmtx;
            c->r[6] = rmode;
            call_indirect(c, ddisp);
#ifdef __vita__
            g_dctx.valid = false;
#endif
        }
    }
    ram_w32(r13 + (uint32_t)-21964, 0u); // Inline HSD_DObjSetCurrent(0)
    do_hsd_jobj_set_current_fast(c, 0u);
}

extern "C" void hle_HSD_JObjDisp(CPU* c) {
    do_hsd_jobj_disp(c, c->r[3], c->r[4], c->r[5], c->r[6], c->r[7]);
}

static inline void mtx_store_be(uint32_t out_addr, const float m[12]) {
#ifdef __vita__
    uint8_t* dp = g_mem + (out_addr & 0x01FFFFFFu);
    vst1q_u8(dp + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 0))));
    vst1q_u8(dp + 16, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 4))));
    vst1q_u8(dp + 32, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m + 8))));
#else
    uint32_t* dp = reinterpret_cast<uint32_t*>(g_mem + (out_addr & 0x01FFFFFFu));
    for (int i = 0; i < 12; i++) {
        uint32_t u;
        memcpy(&u, &m[i], 4);
        dp[i] = bswap32(u);
    }
#endif
}

static inline void mtx_concat_ram(uint32_t a_addr, uint32_t b_addr, uint32_t out_addr) {
#ifdef __vita__
    const uint8_t* ap = g_mem + (a_addr & 0x01FFFFFFu);
    const uint8_t* bp = g_mem + (b_addr & 0x01FFFFFFu);
    const float32x4_t b0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(bp + 0)));
    const float32x4_t b1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(bp + 16)));
    const float32x4_t b2 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(bp + 32)));
    static const float kMask0001[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    const float32x4_t m0001 = vld1q_f32(kMask0001);
    float32x4_t r0, r1, r2;
    {
        const float32x4_t a0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(ap + 0)));
        const float32x2_t lo = vget_low_f32(a0), hi = vget_high_f32(a0);
        r0 = vmulq_lane_f32(b0, lo, 0);
        r0 = vmlaq_lane_f32(r0, b1, lo, 1);
        r0 = vmlaq_lane_f32(r0, b2, hi, 0);
        r0 = vmlaq_lane_f32(r0, m0001, hi, 1);
    }
    {
        const float32x4_t a1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(ap + 16)));
        const float32x2_t lo = vget_low_f32(a1), hi = vget_high_f32(a1);
        r1 = vmulq_lane_f32(b0, lo, 0);
        r1 = vmlaq_lane_f32(r1, b1, lo, 1);
        r1 = vmlaq_lane_f32(r1, b2, hi, 0);
        r1 = vmlaq_lane_f32(r1, m0001, hi, 1);
    }
    {
        const float32x4_t a2 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(ap + 32)));
        const float32x2_t lo = vget_low_f32(a2), hi = vget_high_f32(a2);
        r2 = vmulq_lane_f32(b0, lo, 0);
        r2 = vmlaq_lane_f32(r2, b1, lo, 1);
        r2 = vmlaq_lane_f32(r2, b2, hi, 0);
        r2 = vmlaq_lane_f32(r2, m0001, hi, 1);
    }
    uint8_t* dp = g_mem + (out_addr & 0x01FFFFFFu);
    vst1q_u8(dp + 0,  vrev32q_u8(vreinterpretq_u8_f32(r0)));
    vst1q_u8(dp + 16, vrev32q_u8(vreinterpretq_u8_f32(r1)));
    vst1q_u8(dp + 32, vrev32q_u8(vreinterpretq_u8_f32(r2)));
#else
    float a[12], b[12], out[12];
    mtx_load_be(a_addr, a);
    mtx_load_be(b_addr, b);
    mtx_concat_f(a, b, out);
    mtx_store_be(out_addr, out);
#endif
}

static inline void vec_cross(const float a[3], const float b[3], float o[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

static inline float vec_mag(const float v[3]) {
    const float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    return (s > 0.0f) ? sqrtf(s) : 0.0f;
}

#ifdef __vita__
static inline void load_vmtx_cached(uint32_t vmtx, float32x4_t& a0, float32x4_t& a1, float32x4_t& a2) {
    const uint8_t* const vp = g_mem + (vmtx & 0x01FFFFFFu);
    const uint32_t s0  = raw32_p(vp + 0u);
    const uint32_t s5  = raw32_p(vp + 20u);
    const uint32_t s7  = raw32_p(vp + 28u);
    const uint32_t s11 = raw32_p(vp + 44u);
    if (__builtin_expect(vmtx == g_vmtx_addr && s0 == g_vmtx_s0 && s5 == g_vmtx_s5 &&
                         s7 == g_vmtx_s7 && s11 == g_vmtx_s11, 1)) {
        a0 = g_vmtx_r0;
        a1 = g_vmtx_r1;
        a2 = g_vmtx_r2;
        return;
    }
    a0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(vp + 0u)));
    a1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(vp + 16u)));
    a2 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(vp + 32u)));
    g_vmtx_addr = vmtx;
    g_vmtx_s0 = s0; g_vmtx_s5 = s5; g_vmtx_s7 = s7; g_vmtx_s11 = s11;
    g_vmtx_r0 = a0; g_vmtx_r1 = a1; g_vmtx_r2 = a2;
}

static inline void mtx_concat_vmtx_ram(uint32_t vmtx, uint32_t b_addr, uint32_t out_addr, float* out_le) {
    float32x4_t a0, a1, a2;
    load_vmtx_cached(vmtx, a0, a1, a2);
    const uint8_t* bp = g_mem + (b_addr & 0x01FFFFFFu);
    const float32x4_t b0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(bp + 0)));
    const float32x4_t b1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(bp + 16)));
    const float32x4_t b2 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(bp + 32)));
    static const float kMask0001[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    const float32x4_t m0001 = vld1q_f32(kMask0001);
    float32x4_t r0, r1, r2;
    {
        const float32x2_t lo = vget_low_f32(a0), hi = vget_high_f32(a0);
        r0 = vmulq_lane_f32(b0, lo, 0);
        r0 = vmlaq_lane_f32(r0, b1, lo, 1);
        r0 = vmlaq_lane_f32(r0, b2, hi, 0);
        r0 = vmlaq_lane_f32(r0, m0001, hi, 1);
    }
    {
        const float32x2_t lo = vget_low_f32(a1), hi = vget_high_f32(a1);
        r1 = vmulq_lane_f32(b0, lo, 0);
        r1 = vmlaq_lane_f32(r1, b1, lo, 1);
        r1 = vmlaq_lane_f32(r1, b2, hi, 0);
        r1 = vmlaq_lane_f32(r1, m0001, hi, 1);
    }
    {
        const float32x2_t lo = vget_low_f32(a2), hi = vget_high_f32(a2);
        r2 = vmulq_lane_f32(b0, lo, 0);
        r2 = vmlaq_lane_f32(r2, b1, lo, 1);
        r2 = vmlaq_lane_f32(r2, b2, hi, 0);
        r2 = vmlaq_lane_f32(r2, m0001, hi, 1);
    }
    if (out_le != nullptr) {
        vst1q_f32(out_le + 0, r0);
        vst1q_f32(out_le + 4, r1);
        vst1q_f32(out_le + 8, r2);
    }
    uint8_t* dp = g_mem + (out_addr & 0x01FFFFFFu);
    vst1q_u8(dp + 0,  vrev32q_u8(vreinterpretq_u8_f32(r0)));
    vst1q_u8(dp + 16, vrev32q_u8(vreinterpretq_u8_f32(r1)));
    vst1q_u8(dp + 32, vrev32q_u8(vreinterpretq_u8_f32(r2)));
}
#endif

static inline void do_hsd_jobj_make_position_mtx(CPU* c, uint32_t jobj, uint32_t vmtx, uint32_t pmtx, float* pmtx_le = nullptr) {
    const uint32_t jf = ram_r32(jobj + 20u);
    const uint32_t bb = jf & 0xE00u;
    if (__builtin_expect(bb == 0u, 1)) {
#ifdef __vita__
        mtx_concat_vmtx_ram(vmtx, jobj + 68u, pmtx, pmtx_le);
#else
        mtx_concat_ram(vmtx, jobj + 68u, pmtx);
        if (pmtx_le) mtx_load_be(pmtx, pmtx_le);
#endif
        return;
    }
    float vm[12], jm[12], m[12], out[12];
    mtx_load_be(vmtx, vm);
    mtx_load_be(jobj + 68u, jm);
    mtx_concat_f(vm, jm, m);
    const float eps = 1.0e-10f; // rd_f32(r2 - 28652) = FLT_EPSILON/tiny; read exact constant below
    const float k_eps = rd_f32(c->r[2] + (uint32_t)-28628);
    (void)eps;

    if (bb == 0x200u) { // HSD_JObjMakeBdMtx (fn_800FE8D0)
        const float col0[3] = { m[0], m[4], m[8] };
        const float col1[3] = { m[1], m[5], m[9] };
        const float col2[3] = { m[2], m[6], m[10] };
        const float pos[3]  = { m[3], m[7], m[11] };
        float sx = vec_mag(col0);
        float sy = vec_mag(col1);
        float sz = vec_mag(col2);
        float z[3];
        if (jf & 0x2000u) {
            z[0] = 0.0f; z[1] = 0.0f; z[2] = 1.0f;
        } else {
            const float inv = -1.0f / (vec_mag(pos) + k_eps);
            z[0] = pos[0] * inv; z[1] = pos[1] * inv; z[2] = pos[2] * inv;
        }
        const float iy0 = 1.0f / (sy + k_eps);
        float y[3] = { col1[0] * iy0, col1[1] * iy0, col1[2] * iy0 };
        float x[3];
        vec_cross(y, z, x);
        const float xmag = vec_mag(x);
        if (xmag >= k_eps) {
            sx /= xmag;
            vec_cross(z, x, y);
            sy /= (vec_mag(y) + k_eps);
        } else {
            const float r = sqrtf(z[0] * z[0] + z[2] * z[2]);
            const float d = r + k_eps;
            const float s = -z[1] / d;
            y[0] = z[0] * s; y[1] = d; y[2] = z[2] * s;
            vec_cross(y, z, x);
            sx /= (vec_mag(x) + k_eps);
        }
        out[0] = x[0] * sx; out[1] = y[0] * sy; out[2] = z[0] * sz; out[3] = pos[0];
        out[4] = x[1] * sx; out[5] = y[1] * sy; out[6] = z[1] * sz; out[7] = pos[1];
        out[8] = x[2] * sx; out[9] = y[2] * sy; out[10] = z[2] * sz; out[11] = pos[2];
        if (pmtx_le) memcpy(pmtx_le, out, 48u);
        mtx_store_be(pmtx, out);
        return;
    } else if (bb == 0x400u) { // HSD_JObjMakeVBdMtx (fn_800FE2B0)
        const float col0[3] = { m[0], m[4], m[8] };
        const float col1[3] = { m[1], m[5], m[9] };
        const float col2[3] = { m[2], m[6], m[10] };
        const float pos[3]  = { m[3], m[7], m[11] };
        const float iy = 1.0f / (vec_mag(col1) + k_eps);
        const float y[3] = { col1[0] * iy, col1[1] * iy, col1[2] * iy };
        float sx = vec_mag(col0);
        float sz = vec_mag(col2);
        float z[3], x[3];
        if (jf & 0x2000u) {
            z[0] = 0.0f; z[1] = 0.0f; z[2] = 1.0f;
        } else {
            const float inv = -1.0f / (vec_mag(pos) + k_eps);
            z[0] = pos[0] * inv; z[1] = pos[1] * inv; z[2] = pos[2] * inv;
        }
        vec_cross(y, z, x);
        const float xmag = vec_mag(x);
        if (xmag < k_eps) {
            if (pmtx_le) memcpy(pmtx_le, m, 48u);
            mtx_store_be(pmtx, m);
            return;
        }
        sx /= xmag;
        vec_cross(x, y, z);
        sz /= (vec_mag(z) + k_eps);
        out[0] = x[0] * sx; out[1] = col1[0]; out[2] = z[0] * sz; out[3] = pos[0];
        out[4] = x[1] * sx; out[5] = col1[1]; out[6] = z[1] * sz; out[7] = pos[1];
        out[8] = x[2] * sx; out[9] = col1[2]; out[10] = z[2] * sz; out[11] = pos[2];
        if (pmtx_le) memcpy(pmtx_le, out, 48u);
        mtx_store_be(pmtx, out);
        return;
    } else if (bb == 0x600u) { // HSD_JObjMakeHBdMtx (fn_800FE58C)
        const float col0[3] = { m[0], m[4], m[8] };
        const float col1[3] = { m[1], m[5], m[9] };
        const float col2[3] = { m[2], m[6], m[10] };
        const float pos[3]  = { m[3], m[7], m[11] };
        const float ix = 1.0f / (vec_mag(col0) + k_eps);
        const float x[3] = { col0[0] * ix, col0[1] * ix, col0[2] * ix };
        float sy = vec_mag(col1);
        float sz = vec_mag(col2);
        float y[3];
        if (jf & 0x2000u) {
            y[0] = 0.0f; y[1] = 1.0f; y[2] = 0.0f;
        } else {
            const float r = sqrtf(pos[0] * pos[0] + pos[2] * pos[2]);
            const float d = r + k_eps;
            const float s = -pos[1] / d;
            y[0] = pos[0] * s; y[1] = d; y[2] = pos[2] * s;
            const float ym = vec_mag(y);
            if (ym > 0.0f) { const float iym = 1.0f / ym; y[0] *= iym; y[1] *= iym; y[2] *= iym; }
        }
        float z[3];
        vec_cross(x, y, z);
        const float zmag = vec_mag(z);
        if (zmag < k_eps) {
            if (pmtx_le) memcpy(pmtx_le, m, 48u);
            mtx_store_be(pmtx, m);
            return;
        }
        sz /= zmag;
        vec_cross(z, x, y);
        sy /= (vec_mag(y) + k_eps);
        out[0] = col0[0]; out[1] = y[0] * sy; out[2] = z[0] * sz; out[3] = pos[0];
        out[4] = col0[1]; out[5] = y[1] * sy; out[6] = z[1] * sz; out[7] = pos[1];
        out[8] = col0[2]; out[9] = y[2] * sy; out[10] = z[2] * sz; out[11] = pos[2];
        if (pmtx_le) memcpy(pmtx_le, out, 48u);
        mtx_store_be(pmtx, out);
        return;
    } else if (bb == 0x800u) { // HSD_JObjMakeRBdMtx (fn_800FEC68)
        const float col0[3] = { m[0], m[4], m[8] };
        const float col1[3] = { m[1], m[5], m[9] };
        const float col2[3] = { m[2], m[6], m[10] };
        const float sx = vec_mag(col0);
        const float sy = vec_mag(col1);
        const float sz = vec_mag(col2);
        const float rz = rd_f32(jobj + 36u);
        const float cs = (rz == 0.0f) ? 1.0f : cosf(rz);
        const float sn = (rz == 0.0f) ? 0.0f : sinf(rz);
        out[0] = cs * sx; out[1] = -sn * sy; out[2] = 0.0f; out[3] = m[3];
        out[4] = sn * sx; out[5] =  cs * sy; out[6] = 0.0f; out[7] = m[7];
        out[8] = 0.0f;    out[9] =  0.0f;    out[10] = sz;  out[11] = m[11];
        if (pmtx_le) memcpy(pmtx_le, out, 48u);
        mtx_store_be(pmtx, out);
        return;
    }
    c->r[3] = 0x802A9B80u;
    c->r[4] = 0x170u;
    c->r[5] = 0x802A9B90u;
    fn_80112638(c);
}

extern "C" void hle_HSD_JObjMakePositionMtx(CPU* c) {
    do_hsd_jobj_make_position_mtx(c, c->r[3], c->r[4], c->r[5]);
}

static uint32_t do_hsd_sort_disp_list(uint32_t list, int32_t count, uint32_t next_off) {
    if (count <= 1) {
        if (list != 0u) ram_w32(list + next_off, 0u);
        return list;
    }
    const int32_t half = count / 2;
    const int32_t right_cnt = count - half;
    uint32_t mid = list;
    for (int32_t i = 0; i < half; i++) {
        mid = ram_r32(mid + next_off);
    }
    uint32_t left = do_hsd_sort_disp_list(list, half, next_off);
    uint32_t right = do_hsd_sort_disp_list(mid, right_cnt, next_off);

    uint32_t head = 0u;
    uint32_t tail = 0u;
    while (left != 0u && right != 0u) {
        uint32_t pick;
        if (rd_f32(left + 44u) <= rd_f32(right + 44u)) {
            pick = left;
            left = ram_r32(left + next_off);
        } else {
            pick = right;
            right = ram_r32(right + next_off);
        }
        if (head == 0u) head = pick;
        else ram_w32(tail + next_off, pick);
        tail = pick;
    }
    const uint32_t rem = (left != 0u) ? left : right;
    if (head == 0u) head = rem;
    else ram_w32(tail + next_off, rem);
    return head;
}

extern "C" void hle_HSD_SortDispList(CPU* c) {
    c->r[3] = do_hsd_sort_disp_list(c->r[3], (int32_t)c->r[4], c->r[5]);
}

// Fast IEEE-float sincos (~15 cycles on ARMv7 vs ~150 for glibc sinf+cosf; max err < 1e-7)
static inline void fast_sincosf(float x, float& s, float& c) {
    constexpr float kInvHalfPi = 0.63661977236758134308f;
    constexpr float kHalfPiHi  = 1.57079637050628662109375f;
    constexpr float kHalfPiLo  = -4.37113900018624283e-8f;
    const float kf = floorf(x * kInvHalfPi + 0.5f);
    const int32_t k = (int32_t)kf;
    const float r = (x - kf * kHalfPiHi) - kf * kHalfPiLo;
    const float r2 = r * r;
    const float sr = r * (1.0f + r2 * (-0.1666666567f + r2 * (0.0083330255f - r2 * 0.0001980741f)));
    const float cr = 1.0f + r2 * (-0.5f + r2 * (0.0416666418f - r2 * 0.0013888397f));
    switch (k & 3) {
        case 0: s =  sr; c =  cr; break;
        case 1: s =  cr; c = -sr; break;
        case 2: s = -sr; c = -cr; break;
        default: s = -cr; c =  sr; break;
    }
}

// Compute SRT matrix into little-endian float[12]; returns true if rotation is zero (diagonal SRT).
static inline bool do_hsd_mtx_srt_le(CPU* c, float out[12], uint32_t s_addr, uint32_t r_addr,
                                     uint32_t t_addr, uint32_t ps_addr) {
    const float rx = rd_f32(r_addr + 0u);
    const float ry = rd_f32(r_addr + 4u);
    const float rz = rd_f32(r_addr + 8u);

    const float scx = rd_f32(s_addr + 0u);
    const float scy = rd_f32(s_addr + 4u);
    const float scz = rd_f32(s_addr + 8u);

    // When rx==ry==rz==0, sin=0 & cos=1 so all off-diagonal ps_addr shear terms are zero.
    if (rx == 0.0f && ry == 0.0f && rz == 0.0f) {
        out[0] = scx;  out[1] = 0.0f; out[2] = 0.0f; out[3]  = rd_f32(t_addr + 0u);
        out[4] = 0.0f; out[5] = scy;  out[6] = 0.0f; out[7]  = rd_f32(t_addr + 4u);
        out[8] = 0.0f; out[9] = 0.0f; out[10] = scz; out[11] = rd_f32(t_addr + 8u);
        return true;
    }

    float sx = 0.0f, cx = 1.0f, sy = 0.0f, cy = 1.0f, sz = 0.0f, cz = 1.0f;
    if (rx != 0.0f) fast_sincosf(rx, sx, cx);
    if (ry != 0.0f) fast_sincosf(ry, sy, cy);
    if (rz != 0.0f) fast_sincosf(rz, sz, cz);

    float sx0 = scx, sx1 = scx, sx2 = scx;
    float sy0 = scy, sy1 = scy, sy2 = scy;
    float sz0 = scz, sz1 = scz, sz2 = scz;

    if (__builtin_expect(ps_addr != 0u, 0)) {
        const float px = rd_f32(ps_addr + 0u);
        const float py = rd_f32(ps_addr + 4u);
        const float pz = rd_f32(ps_addr + 8u);
        if (px != py || py != pz) {
            const float c0  = rd_f32(c->r[2] + (uint32_t)-28392);
            const float c1  = rd_f32(c->r[2] + (uint32_t)-28388);
            const float eps = rd_f32(c->r[2] + (uint32_t)-28328);
            const float ix = c1 / ((px >= c0) ? (px + eps) : (px - eps));
            const float iy = c1 / ((py >= c0) ? (py + eps) : (py - eps));
            const float iz = c1 / ((pz >= c0) ? (pz + eps) : (pz - eps));
            sy0 *= py * ix;
            sz0 *= pz * ix;
            sx1 *= px * iy;
            sz1 *= pz * iy;
            sx2 *= px * iz;
            sy2 *= py * iz;
        }
    }

    const float sxsy = sx * sy;
    const float cxsy = cx * sy;
    out[0]  = cz * (sx0 * cy);
    out[1]  = sy0 * (cz * sxsy - cx * sz);
    out[2]  = sz0 * (cz * cxsy + sx * sz);
    out[3]  = rd_f32(t_addr + 0u);

    out[4]  = sz * (sx1 * cy);
    out[5]  = sy1 * (sz * sxsy + cx * cz);
    out[6]  = sz1 * (sz * cxsy - sx * cz);
    out[7]  = rd_f32(t_addr + 4u);

    out[8]  = -sx2 * sy;
    out[9]  = cy * (sy2 * sx);
    out[10] = cy * (sz2 * cx);
    out[11] = rd_f32(t_addr + 8u);
    return false;
}

static inline void do_hsd_mtx_srt(CPU* c, uint32_t m_addr, uint32_t s_addr, uint32_t r_addr,
                                  uint32_t t_addr, uint32_t ps_addr) {
    alignas(16) float out[12];
    do_hsd_mtx_srt_le(c, out, s_addr, r_addr, t_addr, ps_addr);
    mtx_store_be(m_addr, out);
}

static void do_hsd_jobj_setup_matrix_sub(CPU* c, uint32_t jobj, bool from_ensure = false);

static inline void do_hsd_jobj_make_matrix(CPU* c, uint32_t jobj, bool from_ensure = false) {
    const uint32_t parent = ram_r32(jobj + 12u);
    if (parent != 0u) {
        const uint32_t pf = ram_r32(parent + 20u);
        if ((pf & 0x800000u) == 0u && (pf & 0x40u) != 0u) {
            do_hsd_jobj_setup_matrix_sub(c, parent, from_ensure);
        }
    }
    const uint32_t jf = ram_r32(jobj + 20u);
    uint32_t pscl = (parent != 0u) ? ram_r32(parent + 116u) : 0u;
    uint32_t jscl = ram_r32(jobj + 116u);
    if ((jf & 8u) != 0u) {
        if (pscl != 0u) {
            if (jscl == 0u) {
                fn_80105398(c);
                jscl = c->r[3];
                ram_w32(jobj + 116u, jscl);
            }
            memcpy(g_mem + (jscl & 0x01FFFFFFu), g_mem + (pscl & 0x01FFFFFFu), 12u);
        } else if (jscl != 0u) {
            c->r[3] = jscl;
            fn_801053E4(c);
            ram_w32(jobj + 116u, 0u);
        }
    } else {
        if (jscl == 0u) {
            fn_80105398(c);
            jscl = c->r[3];
            ram_w32(jobj + 116u, jscl);
        }
        if (pscl != 0u) {
            const float sx = rd_f32(jobj + 44u) * rd_f32(pscl + 0u);
            const float sy = rd_f32(jobj + 48u) * rd_f32(pscl + 4u);
            const float sz = rd_f32(jobj + 52u) * rd_f32(pscl + 8u);
            uint32_t ux, uy, uz;
            memcpy(&ux, &sx, 4); memcpy(&uy, &sy, 4); memcpy(&uz, &sz, 4);
            ram_w32(jscl + 0u, ux); ram_w32(jscl + 4u, uy); ram_w32(jscl + 8u, uz);
        } else {
            memcpy(g_mem + (jscl & 0x01FFFFFFu), g_mem + ((jobj + 44u) & 0x01FFFFFFu), 12u);
        }
    }

    if (__builtin_expect((jf & 0x20000u) == 0u, 1)) {
        alignas(16) float local_m[12];
        const bool is_diag = do_hsd_mtx_srt_le(c, local_m, jobj + 44u, jobj + 28u, jobj + 56u, pscl);
        if (parent != 0u) {
#ifdef __vita__
            const uint32_t pm_addr = parent + 68u;
            const uint8_t* pp = g_mem + (pm_addr & 0x01FFFFFFu);
            const uint32_t s0  = raw32_p(pp + 0u);
            const uint32_t s3  = raw32_p(pp + 12u);
            const uint32_t s7  = raw32_p(pp + 28u);
            const uint32_t s11 = raw32_p(pp + 44u);
            float32x4_t a0, a1, a2;
            if (pm_addr == g_pm_cache_addr && s0 == g_pm_cache_s0 && s3 == g_pm_cache_s3 &&
                s7 == g_pm_cache_s7 && s11 == g_pm_cache_s11) {
                a0 = g_pm_cache_r0; a1 = g_pm_cache_r1; a2 = g_pm_cache_r2;
            } else {
                a0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(pp + 0u)));
                a1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(pp + 16u)));
                a2 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(pp + 32u)));
                g_pm_cache_addr = pm_addr;
                g_pm_cache_s0 = s0; g_pm_cache_s3 = s3; g_pm_cache_s7 = s7; g_pm_cache_s11 = s11;
                g_pm_cache_r0 = a0; g_pm_cache_r1 = a1; g_pm_cache_r2 = a2;
            }
            float32x4_t r0, r1, r2;
            if (is_diag) {
                const float scl[4] = { local_m[0], local_m[5], local_m[10], 1.0f };
                const float32x4_t vs = vld1q_f32(scl);
                r0 = vmulq_f32(a0, vs);
                r1 = vmulq_f32(a1, vs);
                r2 = vmulq_f32(a2, vs);
                const float tx = local_m[3], ty = local_m[7], tz = local_m[11];
                if (tx != 0.0f || ty != 0.0f || tz != 0.0f) {
                    const float p0x = vgetq_lane_f32(a0, 0) * tx + vgetq_lane_f32(a0, 1) * ty + vgetq_lane_f32(a0, 2) * tz + vgetq_lane_f32(a0, 3);
                    const float p1x = vgetq_lane_f32(a1, 0) * tx + vgetq_lane_f32(a1, 1) * ty + vgetq_lane_f32(a1, 2) * tz + vgetq_lane_f32(a1, 3);
                    const float p2x = vgetq_lane_f32(a2, 0) * tx + vgetq_lane_f32(a2, 1) * ty + vgetq_lane_f32(a2, 2) * tz + vgetq_lane_f32(a2, 3);
                    r0 = vsetq_lane_f32(p0x, r0, 3);
                    r1 = vsetq_lane_f32(p1x, r1, 3);
                    r2 = vsetq_lane_f32(p2x, r2, 3);
                }
            } else {
                const float32x4_t b0 = vld1q_f32(local_m + 0);
                const float32x4_t b1 = vld1q_f32(local_m + 4);
                const float32x4_t b2 = vld1q_f32(local_m + 8);
                static const float kMask0001[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                const float32x4_t m0001 = vld1q_f32(kMask0001);
                {
                    const float32x2_t lo = vget_low_f32(a0), hi = vget_high_f32(a0);
                    r0 = vmulq_lane_f32(b0, lo, 0);
                    r0 = vmlaq_lane_f32(r0, b1, lo, 1);
                    r0 = vmlaq_lane_f32(r0, b2, hi, 0);
                    r0 = vmlaq_lane_f32(r0, m0001, hi, 1);
                }
                {
                    const float32x2_t lo = vget_low_f32(a1), hi = vget_high_f32(a1);
                    r1 = vmulq_lane_f32(b0, lo, 0);
                    r1 = vmlaq_lane_f32(r1, b1, lo, 1);
                    r1 = vmlaq_lane_f32(r1, b2, hi, 0);
                    r1 = vmlaq_lane_f32(r1, m0001, hi, 1);
                }
                {
                    const float32x2_t lo = vget_low_f32(a2), hi = vget_high_f32(a2);
                    r2 = vmulq_lane_f32(b0, lo, 0);
                    r2 = vmlaq_lane_f32(r2, b1, lo, 1);
                    r2 = vmlaq_lane_f32(r2, b2, hi, 0);
                    r2 = vmlaq_lane_f32(r2, m0001, hi, 1);
                }
            }
            uint8_t* dp = g_mem + ((jobj + 68u) & 0x01FFFFFFu);
            vst1q_u8(dp + 0u,  vrev32q_u8(vreinterpretq_u8_f32(r0)));
            vst1q_u8(dp + 16u, vrev32q_u8(vreinterpretq_u8_f32(r1)));
            vst1q_u8(dp + 32u, vrev32q_u8(vreinterpretq_u8_f32(r2)));
#else
            float pm[12], out[12];
            mtx_load_be(parent + 68u, pm);
            mtx_concat_f(pm, local_m, out);
            mtx_store_be(jobj + 68u, out);
#endif
        } else {
            mtx_store_be(jobj + 68u, local_m);
        }
    } else {
        c->r[3] = jobj + 68u;
        c->r[4] = jobj + 44u;
        c->r[5] = jobj + 28u;
        c->r[6] = jobj + 56u;
        c->r[7] = pscl;
        fn_80105128(c);
        if (parent != 0u) {
            mtx_concat_ram(parent + 68u, jobj + 68u, jobj + 68u);
        }
    }
#ifdef __vita__
    if (g_pm_cache_addr == jobj + 68u) g_pm_cache_addr = 0u;
    env_bone_cache_invalidate(jobj);
    g_jobj_mtx_build_gen++;
    if (!from_ensure) g_skel_mtx_build_gen++;
#endif

    const uint32_t aobj = ram_r32(jobj + 124u);
    if (aobj != 0u) {
        const uint32_t target = ram_r32(aobj + 24u);
        if (target != 0u) {
            const uint32_t tf = ram_r32(target + 20u);
            if ((tf & 0x800000u) == 0u && (tf & 0x40u) != 0u) {
                do_hsd_jobj_setup_matrix_sub(c, target);
            }
            float tm[12];
            mtx_load_be(target + 68u, tm);
            const float px = rd_f32(jobj + 56u), py = rd_f32(jobj + 60u), pz = rd_f32(jobj + 64u);
            const float ox = tm[0] * px + tm[1] * py + tm[2] * pz + tm[3];
            const float oy = tm[4] * px + tm[5] * py + tm[6] * pz + tm[7];
            const float oz = tm[8] * px + tm[9] * py + tm[10] * pz + tm[11];
            uint32_t ux, uy, uz;
            memcpy(&ux, &ox, 4); memcpy(&uy, &oy, 4); memcpy(&uz, &oz, 4);
            ram_w32(jobj + 80u, ux); ram_w32(jobj + 96u, uy); ram_w32(jobj + 112u, uz);
        }
    }
}

extern "C" void hle_HSD_JObjMakeMatrix(CPU* c) {
    do_hsd_jobj_make_matrix(c, c->r[3], false);
}

static void do_hsd_jobj_setup_matrix_sub(CPU* c, uint32_t jobj, bool from_ensure) {
    const uint32_t cls = ram_r32(jobj);
    const uint32_t mk = ram_r32(cls + 64u);
    if (__builtin_expect(mk == 0x800F90BCu, 1)) {
        do_hsd_jobj_make_matrix(c, jobj, from_ensure);
    } else {
        c->r[3] = jobj;
        call_indirect(c, mk);
    }
    const uint32_t ik = ram_r32(jobj + 20u) & 0x600000u;
    if (__builtin_expect(ik == 0u, 1)) {
        const uint32_t robj = ram_r32(jobj + 128u);
        if (__builtin_expect(robj != 0u, 0)) {
            c->r[3] = robj;
            c->r[4] = jobj;
            c->r[5] = ram_r32(ram_r32(jobj) + 80u);
            fn_8010695C(c);
            const uint32_t jf2 = ram_r32(jobj + 20u);
            if ((jf2 & 0x800000u) == 0u && (jf2 & 0x40u) != 0u) {
                const uint32_t mk2 = ram_r32(ram_r32(jobj) + 64u);
                if (mk2 == 0x800F90BCu) do_hsd_jobj_make_matrix(c, jobj, from_ensure);
                else { c->r[3] = jobj; call_indirect(c, mk2); }
            }
        }
    } else if (ik == 0x200000u) {
        c->r[3] = jobj;
        fn_800FC804(c);
    } else if (ik == 0x400000u) {
        c->r[3] = jobj;
        fn_800FCFF4(c);
    } else { // 0x600000u JOBJ_EFFECTOR
        const uint32_t parent = ram_r32(jobj + 12u);
        if (parent != 0u) {
            c->r[3] = ram_r32(parent + 128u);
            c->r[4] = 0x40000000u;
            c->r[5] = 0u;
            fn_80105C44(c);
            const uint32_t r = c->r[3];
            if (r != 0u) {
                const float x0 = rd_f32(parent + 68u), x1 = rd_f32(parent + 84u), x2 = rd_f32(parent + 100u);
                const float p0 = rd_f32(parent + 80u), p1 = rd_f32(parent + 96u), p2 = rd_f32(parent + 112u);
                const float eps = rd_f32(c->r[2] + (uint32_t)-28660);
                const float sq = x0 * x0 + x1 * x1 + x2 * x2 + eps;
                const float inv = (sq > 0.0f) ? (1.0f / sqrtf(sq)) : 0.0f;
                const uint32_t pscl = ram_r32(parent + 116u);
                const float sx = (pscl != 0u) ? rd_f32(pscl) : 1.0f;
                const float len = rd_f32(r + 8u) * sx * inv;
                const float ox = p0 + x0 * len, oy = p1 + x1 * len, oz = p2 + x2 * len;
                uint32_t ux, uy, uz;
                memcpy(&ux, &ox, 4); memcpy(&uy, &oy, 4); memcpy(&uz, &oz, 4);
                ram_w32(jobj + 80u, ux); ram_w32(jobj + 96u, uy); ram_w32(jobj + 112u, uz);
            }
        }
    }
    ram_w32(jobj + 20u, ram_r32(jobj + 20u) & 0xFFFFFFBFu);
#ifdef __vita__
    if (g_pm_cache_addr == jobj + 68u) g_pm_cache_addr = 0u;
    env_bone_cache_invalidate(jobj);
    g_jobj_mtx_build_gen++;
    if (!from_ensure && (ram_r32(jobj + 120u) != 0u || (ram_r32(jobj + 20u) & 0x06000000u) != 0u)) {
        g_skel_mtx_build_gen++;
    }
#endif
}

extern "C" void hle_HSD_JObjSetupMatrixSub(CPU* c) {
    do_hsd_jobj_setup_matrix_sub(c, c->r[3], false);
}

static void do_hsd_jobj_setup_matrix_fast(CPU* c, uint32_t jobj) {
    do_hsd_jobj_setup_matrix_sub(c, jobj, g_in_disp_all);
}

#ifdef __vita__
struct JAnimStaticEntry {
    uint32_t jobj;
    uint32_t root_f;
    uint32_t root_child;
    uint32_t root_dobj;
    uint32_t root_aobj;
    uint32_t last_val_frame;
};
static JAnimStaticEntry g_janim_static[1024] = {};
static inline void janim_static_invalidate_ancestors(uint32_t jobj) {
    uint32_t p = jobj;
    for (int hops = 0; p >= 0x80000000u && p < 0x81800000u && hops < 16; hops++) {
        JAnimStaticEntry& e = g_janim_static[((p >> 5) * 2654435761u) >> 22];
        if (e.jobj == p) e.jobj = 0u;
        p = ram_r32(p + 12u);
    }
}
#endif

static void do_hsd_jobj_set_mtx_dirty_sub(uint32_t jobj) {
    if (jobj == 0u) return;
    const uint32_t f = ram_r32(jobj + 20u);
    if ((f & 0x1000000u) == 0u) {
        if (!((f & 0x800000u) == 0u && (f & 0x40u) != 0u)) {
            ram_w32(jobj + 20u, f | 0x40u);
#ifdef __vita__
            if (ram_r32(jobj + 120u) != 0u || (f & 0x06000000u) != 0u) {
                g_skel_mtx_build_gen++;
            }
#endif
            if ((f & 0x1000u) == 0u) {
                for (uint32_t ch = ram_r32(jobj + 16u); ch != 0u; ch = ram_r32(ch + 8u)) {
                    do_hsd_jobj_set_mtx_dirty_sub(ch);
                }
            }
        }
    }
}

extern "C" void hle_HSD_JObjSetMtxDirtySub(CPU* c) {
#ifdef __vita__
    if (c->r[3] != 0u) janim_static_invalidate_ancestors(c->r[3]);
#endif
    do_hsd_jobj_set_mtx_dirty_sub(c->r[3]);
}

static inline void do_hsd_jobj_disp_sub(CPU* c, uint32_t jobj, uint32_t vmtx, uint32_t flags, uint32_t rmode) {
    const uint32_t jf0 = ram_r32(jobj + 20u);
    if (jf0 & 0x10u) return;
    const uint32_t pass_mask = jf0 & ((flags << 18) & 0xFFFC0000u);
    if (pass_mask == 0u) return;

    if (jobj != 0u) {
        const uint32_t jf = ram_r32(jobj + 20u);
        if ((jf & 0x800000u) == 0u && (jf & 0x40u) != 0u) {
#ifdef __vita__
            const bool prof = jp_on();
            const uint64_t ts0 = prof ? sceKernelGetProcessTimeWide() : 0u;
            do_hsd_jobj_setup_matrix_fast(c, jobj);
            if (prof) g_jp.t_setup += sceKernelGetProcessTimeWide() - ts0;
#else
            do_hsd_jobj_setup_matrix_fast(c, jobj);
#endif
        }
    }
    if (vmtx == 0u) {
        vmtx = ram_r32(c->r[13] + (uint32_t)-21780) + 84u;
    }

    c->r[1] -= 64u;
    const uint32_t pmtx = c->r[1] + 8u;

    const uint32_t jcls = ram_r32(jobj);
    const uint32_t make_pmtx = ram_r32(jcls + 68u);
#ifdef __vita__
    const bool prof_p = jp_on();
    const uint64_t tp0 = prof_p ? sceKernelGetProcessTimeWide() : 0u;
    if (prof_p) g_jp.n_nodes++;
#endif
    alignas(16) float pmtx_le[12];
    const float* pmtx_le_ptr = nullptr;
    if (__builtin_expect(make_pmtx == 0x800FEE50u, 1)) {
        do_hsd_jobj_make_position_mtx(c, jobj, vmtx, pmtx, pmtx_le);
        pmtx_le_ptr = pmtx_le;
    } else {
        c->r[3] = jobj;
        c->r[4] = vmtx;
        c->r[5] = pmtx;
        call_indirect(c, make_pmtx);
#ifdef __vita__
        g_dctx.valid = false;
#endif
    }
#ifdef __vita__
    if (prof_p) g_jp.t_pmtx += sceKernelGetProcessTimeWide() - tp0;
#endif

    const uint32_t disp_fn = ram_r32(jcls + 72u);
    auto call_disp = [&](uint32_t pass) {
        if (__builtin_expect(disp_fn == 0x800FF05Cu, 1)) {
            do_hsd_jobj_disp(c, jobj, vmtx, pmtx, pass, rmode, pmtx_le_ptr);
        } else {
            c->r[3] = jobj;
            c->r[4] = vmtx;
            c->r[5] = pmtx;
            c->r[6] = pass;
            c->r[7] = rmode;
            call_indirect(c, disp_fn);
#ifdef __vita__
            g_dctx.valid = false;
#endif
        }
    };

    if (pass_mask & 0x40000u) {
        call_disp(1u);
    }

    const uint32_t r13 = c->r[13];
    if (ram_r32(r13 + (uint32_t)-21716) == 0u) {
        if (pass_mask & 0x100000u) call_disp(4u);
        if (pass_mask & 0x80000u)  call_disp(2u);
    } else if (pass_mask & 0x180000u) {
        c->r[3] = 0x8031D2D0u;
        fn_80105930(c);
        const uint32_t node = c->r[3];
        memset(g_mem + ((node + 48u) & 0x01FFFFFFu), 0, 24u);
        memcpy(g_mem + (node & 0x01FFFFFFu), g_mem + (pmtx & 0x01FFFFFFu), 48u);
        if (vmtx != 0u) {
            fn_80105418(c);
            const uint32_t vm_copy = c->r[3];
            ram_w32(node + 48u, vm_copy);
            memcpy(g_mem + (vm_copy & 0x01FFFFFFu), g_mem + (vmtx & 0x01FFFFFFu), 48u);
        }
        ram_w32(node + 52u, jobj);
        ram_w32(node + 56u, rmode);
        const uint32_t p_all = ram_r32(r13 + (uint32_t)-24508);
        ram_w32(p_all, node);
        ram_w32(r13 + (uint32_t)-24508, node + 68u);
        if (pass_mask & 0x100000u) {
            const uint32_t p_te = ram_r32(r13 + (uint32_t)-24504);
            ram_w32(p_te, node);
            ram_w32(r13 + (uint32_t)-24504, node + 60u);
            ram_w32(r13 + (uint32_t)-21700, ram_r32(r13 + (uint32_t)-21700) + 1u);
        }
        if (pass_mask & 0x80000u) {
            const uint32_t p_xlu = ram_r32(r13 + (uint32_t)-24500);
            ram_w32(p_xlu, node);
            ram_w32(r13 + (uint32_t)-24500, node + 64u);
            ram_w32(r13 + (uint32_t)-21692, ram_r32(r13 + (uint32_t)-21692) + 1u);
        }
    }

    c->r[1] += 64u;
}

extern "C" void hle_HSD_JObjDispSub(CPU* c) {
    do_hsd_jobj_disp_sub(c, c->r[3], c->r[4], c->r[5], c->r[6]);
}

static inline void do_hsd_jobj_disp_node(CPU* c, uint32_t jobj, uint32_t vmtx, uint32_t flags, uint32_t rmode) {
    if (jobj == 0u) return;
    const uint32_t jf = ram_r32(jobj + 20u);
    if ((jf & 0x4020u) == 0u) {
        do_hsd_jobj_disp_sub(c, jobj, vmtx, flags, rmode);
        return;
    }
    if ((jf & 0x20u) == 0u) return;
    const uint32_t r13 = c->r[13];
    if (ram_r32(r13 + (uint32_t)-21720) == 0u) return;
    for (uint32_t ptcl = ram_r32(jobj + 24u); ptcl != 0u; ptcl = ram_r32(ptcl)) {
        const uint32_t w = ram_r32(ptcl + 4u);
        if (w & 0x80000000u) {
            const uint32_t cb = ram_r32(r13 + (uint32_t)-21720);
            c->r[3] = 0u;
            c->r[4] = w & 0x3Fu;
            c->r[5] = (w >> 6) & 0xFFFFFFu;
            c->r[6] = jobj;
            call_indirect(c, cb);
        }
        ram_w32(ptcl + 4u, ram_r32(ptcl + 4u) & 0x7FFFFFFFu);
    }
}

extern "C" void hle_HSD_JObjDispNode(CPU* c) {
    do_hsd_jobj_disp_node(c, c->r[3], c->r[4], c->r[5], c->r[6]);
}

#ifdef __vita__
static inline void ensure_dctx(CPU* c) {
    if (__builtin_expect(g_dctx.valid, 1)) return;
    const uint32_t r13 = c->r[13];
    g_dctx.cur_frame  = gx_frames_submitted();
    g_dctx.gx         = gx_data_ptr(c);
    g_dctx.lmask_be   = raw32(r13 + (uint32_t)-21804);
    g_dctx.amask_be   = raw32(r13 + (uint32_t)-21792);
    g_dctx.amblobj_be = raw32(0x8031D288u);
    g_dctx.amblobj    = bswap32(g_dctx.amblobj_be);
    g_dctx.amb_col_be = (g_dctx.amblobj != 0u) ? raw32(g_dctx.amblobj + 16u) : 0u;
    g_dctx.amb_fl_be  = (g_dctx.amblobj != 0u) ? raw16(g_dctx.amblobj + 8u) : 0u;
    g_dctx.shadow_be  = raw32(r13 + (uint32_t)-21836);
    g_dctx.toon_be    = raw32(r13 + (uint32_t)-21840);
    g_dctx.spec_lmask_be = raw32(r13 + (uint32_t)-21800);
    g_dctx.nlights_be = raw32(r13 + (uint32_t)-21808);
    {
        const int32_t nl = (int32_t)bswap32(g_dctx.nlights_be);
        bool hs = false;
        uint32_t slh = 0x811C9DC5u ^ g_dctx.spec_lmask_be ^ g_dctx.nlights_be;
        uint32_t slh_meta = slh;
        for (int32_t li = 0; li < nl && li < 8; li++) {
            const uint32_t lo = ram_r32(0x8031D268u + (uint32_t)li * 4u);
            slh = (slh ^ lo) * 16777619u;
            slh_meta = (slh_meta ^ lo) * 16777619u;
            if (lo != 0u) {
                const uint8_t* const lp = g_mem + (lo & 0x01FFFFFFu);
                const uint32_t lspec = raw32_p(lp + 144u);
                if (lspec != 0u) hs = true;
                const uint32_t lf = (uint32_t)ram_r16(lo + 8u) & 0xFE7Fu;
                const uint32_t lc = raw32_p(lp + 16u);
                slh = (slh ^ lf) * 16777619u;
                slh = (slh ^ lc) * 16777619u;
                slh = (slh ^ lspec) * 16777619u;
                slh_meta = (slh_meta ^ lf) * 16777619u;
                slh_meta = (slh_meta ^ lc) * 16777619u;
                slh_meta = (slh_meta ^ lspec) * 16777619u;
                if (lspec != 0u) {
                    slh = (slh ^ raw32_p(lp + 60u)) * 16777619u;
                    slh = (slh ^ raw32_p(lp + 64u)) * 16777619u;
                    slh = (slh ^ raw32_p(lp + 68u)) * 16777619u;
                }
            }
        }
        g_dctx.has_spec_light = hs;
        g_dctx.spec_lobj_hash = slh;
        g_dctx.spec_lobj_meta_hash = slh_meta;
    }
    const uint32_t cobj = ram_r32(r13 + (uint32_t)-21780);
    const uint32_t ui_wrap = ram_r32(0x803504F4u);
    g_dctx.is_ui_cam = (cobj != 0u && ui_wrap >= 0x80000000u && ui_wrap + 0x64u <= 0x81800000u &&
                        cobj == ram_r32(ui_wrap + 0x60u));
    g_dctx.valid      = true;
}

static inline void stree_invalidate_shadows(CPU* c, uint32_t gx) {
    const uint32_t r13 = c->r[13];
    if (__builtin_expect(g_mobj_gx_stale, 0)) sync_gx_shadows_from_vita(gx);
    gp_dir_invalidate_all_shadows();
    g_pmtx_valid = false;
    g_pmtx_epoch++;
    g_env_xf_valid = false;
    g_active_pkt_hash = 0u;
    g_last_mobj_ptr = 0u;
    g_last_mobj_ent = nullptr;
    g_cur_tobj_cached_be = 0xFFFFFFFFu;
    g_tlut_valid = 0u;
    g_tlut_epoch++;
    g_tev_col_valid = 0u;
    g_tev_kon_valid = 0u;
    g_hsd_state_dirty = true;
    ram_w32(r13 + (uint32_t)-21756, 0u);
    ram_w32(r13 + (uint32_t)-21752, 0u);
    ram_w32(r13 + (uint32_t)-21900, 0xFFFFFFFFu);
    if (gx != 0u) {
        ram_w8(gx + 1267u, (uint8_t)(ram_r8(gx + 1267u) | 1u));
        ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 0x1Cu);
    }
    memset(g_mem + 0x0031D2C0u, 0, 16u);
}

static inline void stree_compute_billboard_mtx(const float vm[12], const float jm[12], uint16_t bb_flags,
                                               float k_eps, float out[12]) {
    alignas(16) float m[12];
    mtx_concat_f(vm, jm, m);
    const uint32_t bb = bb_flags & 0xE00u;
    const float col0[3] = { m[0], m[4], m[8] };
    const float col1[3] = { m[1], m[5], m[9] };
    const float col2[3] = { m[2], m[6], m[10] };
    const float pos[3]  = { m[3], m[7], m[11] };
    float sx = vec_mag(col0);
    float sy = vec_mag(col1);
    float sz = vec_mag(col2);
    float z[3];
    if (bb_flags & 0x2000u) {
        z[0] = 0.0f; z[1] = 0.0f; z[2] = 1.0f;
    } else {
        const float inv = -1.0f / (vec_mag(pos) + k_eps);
        z[0] = pos[0] * inv; z[1] = pos[1] * inv; z[2] = pos[2] * inv;
    }
    const float iy = 1.0f / (sy + k_eps);
    float y[3] = { col1[0] * iy, col1[1] * iy, col1[2] * iy };
    float x[3];
    vec_cross(y, z, x);
    const float xmag = vec_mag(x);
    if (bb == 0x200u) {
        if (xmag >= k_eps) {
            sx /= xmag;
            vec_cross(z, x, y);
            sy /= (vec_mag(y) + k_eps);
        } else {
            const float r = sqrtf(z[0] * z[0] + z[2] * z[2]);
            const float d = r + k_eps;
            const float s = -z[1] / d;
            y[0] = z[0] * s; y[1] = d; y[2] = z[2] * s;
            vec_cross(y, z, x);
            sx /= (vec_mag(x) + k_eps);
        }
        out[0] = x[0] * sx; out[1] = y[0] * sy; out[2] = z[0] * sz; out[3] = pos[0];
        out[4] = x[1] * sx; out[5] = y[1] * sy; out[6] = z[1] * sz; out[7] = pos[1];
        out[8] = x[2] * sx; out[9] = y[2] * sy; out[10] = z[2] * sz; out[11] = pos[2];
    } else { // 0x400u VBdMtx
        if (xmag < k_eps) { memcpy(out, m, 48u); return; }
        sx /= xmag;
        vec_cross(x, y, z);
        sz /= (vec_mag(z) + k_eps);
        out[0] = x[0] * sx; out[1] = col1[0]; out[2] = z[0] * sz; out[3] = pos[0];
        out[4] = x[1] * sx; out[5] = col1[1]; out[6] = z[1] * sz; out[7] = pos[1];
        out[8] = x[2] * sx; out[9] = col1[2]; out[10] = z[2] * sz; out[11] = pos[2];
    }
}

static inline uint32_t stree_hash_tevreg(uint32_t node) {
    uint32_t h = 2166136261u;
    int guard = 0;
    while (node >= 0x80000000u && node < 0x81800000u && guard++ < 16) {
        const uint8_t* p = g_mem + (node & 0x01FFFFFFu);
        h = (h ^ raw32_p(p + 12u)) * 16777619u;
        const uint32_t data = bswap32(raw32_p(p + 8u));
        if (data >= 0x80000000u && data + 12u < 0x81800000u) {
            const uint8_t* dp = g_mem + (data & 0x01FFFFFFu);
            h = (h ^ raw32_p(dp + 0u)) * 16777619u;
            h = (h ^ raw32_p(dp + 4u)) * 16777619u;
            h = (h ^ raw32_p(dp + 8u)) * 16777619u;
        }
        node = bswap32(raw32_p(p + 4u));
    }
    return h;
}

static bool stree_check_node_draw(uint32_t jobj, uint32_t cls_be, uint32_t jf, uint32_t dobj_be,
                                  uint32_t pass_mask, uint32_t flags, uint32_t rmode, uint8_t sort_mode,
                                  uint32_t cur_fr, std::vector<StaticMatCheck>& mats, uint32_t& out_pobj,
                                  uint8_t& out_spec_flags) {
    if (stree_is_dynmat(jobj, cur_fr)) { if (jp_on()) g_jp.st_rej_mat++; return false; }
    // Allow XLU (0x80000) ONLY when sort_mode==0 and the whole call is XLU-only (flags==2)
    if ((pass_mask & 0x80000u) != 0u && (sort_mode != 0u || flags != 2u)) { if (jp_on()) g_jp.st_rej_sort++; return false; }
    if (sort_mode != 0u && (pass_mask & 0x100000u) != 0u) { if (jp_on()) g_jp.st_rej_sort++; return false; }
    const uint32_t jcls = bswap32(cls_be);
    if (ram_r32(jcls + 68u) != 0x800FEE50u || ram_r32(jcls + 72u) != 0x800FF05Cu) {
        if (jp_on()) { g_jp.st_rej_flag++; g_jp.st_d_jcls++; }
        return false;
    }
    uint8_t node_spec = 0u;
    if ((rmode & 0x04000000u) == 0u && (jf & 0x10000u) != 0u && g_dctx.has_spec_light) {
        node_spec |= 2u;
    }
    uint32_t pass_bits = 0u;
    if (pass_mask & 0x40000u)  pass_bits |= 2u;
    if (pass_mask & 0x80000u)  pass_bits |= 4u;
    if (pass_mask & 0x100000u) pass_bits |= 8u;

    const size_t mats_base = mats.size();
    uint32_t node_pobj = 0u;
    for (uint32_t d = bswap32(dobj_be); d != 0u; d = ram_r32(d + 4u)) {
        const uint32_t df = ram_r32(d + 20u);
        if ((df & 1u) != 0u || (df & pass_bits) == 0u) continue;
        const uint32_t da = ram_r32(d + 16u);
        if (da != 0u && (ram_r32(da) & 0x40000000u) == 0u) { if (jp_on()) g_jp.st_rej_anim++; mats.resize(mats_base); return false; }
        if (ram_r32(ram_r32(d) + 60u) != 0x800E67B8u) { if (jp_on()) { g_jp.st_rej_flag++; g_jp.st_d_dcls++; } mats.resize(mats_base); return false; }
        const uint32_t mobj = ram_r32(d + 8u);
        if (mobj == 0u) { if (jp_on()) g_jp.st_rej_mat++; mats.resize(mats_base); return false; }
        const uint8_t* const mp = g_mem + (mobj & 0x01FFFFFFu);
        const uint32_t mcls = bswap32(raw32_p(mp + 0u));
        if (ram_r32(mcls + 72u) != 0x800EC224u) { if (jp_on()) g_jp.st_rej_mat++; mats.resize(mats_base); return false; }
        const uint32_t m_rmode_be = raw32_p(mp + 4u);
        const uint32_t m_rmode = bswap32(m_rmode_be);
        if ((m_rmode & 0x8u) != 0u && (g_dctx.has_spec_light || g_dctx.spec_lmask_be != 0u)) {
            node_spec |= 1u;
        }
        if ((m_rmode & 0x04000000u) != 0u && g_dctx.shadow_be != 0u) { if (jp_on()) { g_jp.st_rej_mat++; g_jp.st_d_shad++; } mats.resize(mats_base); return false; }
        if ((m_rmode & 0x1000u) != 0u && g_dctx.toon_be != 0u) { if (jp_on()) g_jp.st_rej_mat++; mats.resize(mats_base); return false; }
        const uint32_t pe_be = raw32_p(mp + 16u);
        const uint32_t pe = bswap32(pe_be);
        if (flags != 2u && pe != 0u && ram_r8(pe + 4u) != 0u) { if (jp_on()) g_jp.st_rej_sort++; mats.resize(mats_base); return false; }
        const uint32_t tev_be = raw32_p(mp + 24u);
        if (g_dctx.is_ui_cam && tev_be != 0u) { if (jp_on()) { g_jp.st_rej_mat++; g_jp.st_d_tev++; } mats.resize(mats_base); return false; }
        const uint32_t tevreg_be = raw32_p(mp + 28u);
        const uint32_t ma = raw32_p(mp + 20u);
        if (ma != 0u && (ram_r32(bswap32(ma)) & 0x40000000u) == 0u) { if (jp_on()) g_jp.st_rej_anim++; mats.resize(mats_base); return false; }
        const uint32_t mat = bswap32(raw32_p(mp + 12u));
        if (mat == 0u) { if (jp_on()) g_jp.st_rej_mat++; mats.resize(mats_base); return false; }

        const uint32_t tobj0_be = raw32_p(mp + 8u);
        StaticMatCheck mc{};
        mc.jobj = jobj; mc.mobj = mobj; mc.mat = mat;
        mc.rmode_be = m_rmode_be; mc.tobj0_be = tobj0_be;
        mc.pe_be = pe_be; mc.tev_be = tev_be; mc.tevreg_be = tevreg_be;
        mc.tevreg_hash = (tevreg_be != 0u) ? stree_hash_tevreg(bswap32(tevreg_be)) : 0u;
        uint32_t ti = bswap32(tobj0_be);
        uint8_t nt = 0u;
        while (ti != 0u) {
            if (nt >= 2u) { if (jp_on()) { g_jp.st_rej_mat++; g_jp.st_d_2tex++; } mats.resize(mats_base); return false; }
            const uint32_t ta = ram_r32(ti + 100u);
            if (ta != 0u && (ram_r32(ta) & 0x40000000u) == 0u) { if (jp_on()) g_jp.st_rej_anim++; mats.resize(mats_base); return false; }
            const uint32_t tflags_be = raw32(ti + 76u);
            const uint32_t tf = bswap32(tflags_be);
            if ((tf & 0xFu) == 1u || (tf & 0xFu) == 2u) { if (jp_on()) { g_jp.st_rej_mat++; g_jp.st_d_tmtx++; } mats.resize(mats_base); return false; }
            const uint32_t im_ptr_be = raw32(ti + 88u);
            const uint32_t im_ptr = bswap32(im_ptr_be);
            if (im_ptr == 0u) { if (jp_on()) g_jp.st_rej_mat++; mats.resize(mats_base); return false; }
            mc.tobj[nt]      = ti;
            mc.tflags_be[nt] = tflags_be;
            mc.im_ptr[nt]    = im_ptr;
            mc.im_ptr_be[nt] = im_ptr_be;
            mc.img_idx[nt]   = ram_r8(ti + 113u);
            mc.img_ptr_be[nt]= raw32(im_ptr);
            mc.im_wh_be[nt]  = raw32(im_ptr + 4u);
            mc.im_fmt_be[nt] = raw32(im_ptr + 8u);
            const int32_t fmt = (int32_t)bswap32(mc.im_fmt_be[nt]);
            if (fmt >= 8 && fmt <= 10) {
                const uint8_t tl_idx = ram_r8(ti + 112u);
                const uint32_t tl_obj_be = raw32(ti + 92u);
                const uint32_t tl_ptr = (tl_idx != 0xFFu)
                    ? ram_r32(ram_r32(ti + 108u) + ((uint32_t)tl_idx << 2))
                    : bswap32(tl_obj_be);
                if (tl_ptr == 0u) { if (jp_on()) g_jp.st_rej_mat++; mats.resize(mats_base); return false; }
                mc.tlut_idx[nt]     = tl_idx;
                mc.tlut_obj_be[nt]  = tl_obj_be;
                mc.tlut_ptr[nt]     = tl_ptr;
                mc.tlut_data_be[nt] = raw32(tl_ptr);
                mc.tlut_fmt_be[nt]  = raw32(tl_ptr + 4u) ^ raw32(tl_ptr + 12u);
            }
            nt++;
            ti = ram_r32(ti + 8u);
        }
        mc.n_tobj = nt;

        bool seen = false;
        for (const auto& ex : mats) { if (ex.mobj == mobj) { seen = true; break; } }
        if (!seen) {
            if (mats.size() >= 512u) { if (jp_on()) g_jp.st_d_lim++; mats.resize(mats_base); return false; }
            const uint8_t* const mp_mat = g_mem + (mat & 0x01FFFFFFu);
            for (int k = 0; k < 4; k++) mc.mat_be[k] = raw32_p(mp_mat + k * 4u);
            mc.mat_be_4 = raw32_p(mp_mat + 16u);
            mats.push_back(mc);
        }
        for (uint32_t p = ram_r32(d + 12u); p != 0u; p = ram_r32(p + 4u)) {
            const uint16_t pf = ram_r16(p + 12u);
            if (pf & 0x800u) continue;
            if ((pf & 0xC000u) == 0xC000u) continue;
            if ((pf & 0x3000u) != 0x0000u) { if (jp_on()) g_jp.st_rej_pobj++; mats.resize(mats_base); return false; }
            if (ram_r32(p + 20u) != 0u) { if (jp_on()) g_jp.st_rej_pobj++; mats.resize(mats_base); return false; }
            const uint32_t pa = ram_r32(p + 24u);
            if (pa != 0u && (ram_r32(pa) & 0x40000000u) == 0u) { if (jp_on()) g_jp.st_rej_anim++; mats.resize(mats_base); return false; }
            if (ram_r32(ram_r32(p) + 64u) != 0x800F8300u) { if (jp_on()) g_jp.st_rej_pobj++; mats.resize(mats_base); return false; }
            node_pobj++;
        }
    }
    out_pobj = node_pobj;
    out_spec_flags |= node_spec;
    return true;
}

static bool stree_check_instance_child(CPU* c, uint32_t jobj, uint32_t flags, uint32_t rmode, uint8_t sort_mode, uint32_t cur_fr,
                                       std::vector<StaticNodeCheck>& nodes, std::vector<StaticMatCheck>& mats,
                                       uint32_t& out_pobj, uint8_t& out_spec_flags, int depth = 0) {
    if (jobj == 0u || depth > 16) return false;
    const uint8_t* const jp = g_mem + (jobj & 0x01FFFFFFu);
    const uint32_t cls_be   = raw32_p(jp + 0u);
    const uint32_t next_be  = raw32_p(jp + 8u);
    const uint32_t child_be = raw32_p(jp + 16u);
    uint32_t jf_be          = raw32_p(jp + 20u);
    const uint32_t dobj_be  = raw32_p(jp + 24u);
    uint32_t jf = bswap32(jf_be);

    const uint32_t bb = jf & 0xE00u;
    uint32_t bad_jf = jf & 0x5027u; // no nested INSTANCE / SKELETON / PTCL / SPLINE inside instance template
    if (bb != 0u && bb != 0x200u && bb != 0x400u) bad_jf |= bb;
    if (bad_jf != 0u || raw32_p(jp + 128u) != 0u || stree_is_moving(jobj, cur_fr)) return false;
    const uint32_t jcls = bswap32(cls_be);
    if (jcls < 0x80000000u || jcls + 76u >= 0x81800000u || ram_r32(jcls + 64u) != 0x800F90BCu) return false;

    const uint32_t disp_mask = (flags << 18) & 0xFFFC0000u;
    const uint32_t pass_mask = jf & disp_mask;
    const bool drawn_here = ((jf & 0x10u) == 0u && pass_mask != 0u);

    // Deduplicate shared instance template nodes in `nodes` so 70 instances validate the template ONCE!
    bool seen = false;
    for (const auto& ex : nodes) { if (ex.jobj == jobj) { seen = true; break; } }
    if (!seen) {
        if (nodes.size() >= 1024u) return false;
        if (drawn_here && (jf & 0x800000u) == 0u && (jf & 0x40u) != 0u) {
            do_hsd_jobj_setup_matrix_fast(c, jobj);
            jf_be = raw32_p(jp + 20u);
            jf = bswap32(jf_be);
        }
        StaticNodeCheck nc;
        nc.jobj = jobj; nc.cls_be = cls_be; nc.next_be = next_be; nc.child_be = child_be;
        nc.jf_clean_be = jf_be & ~0x40000000u; nc.dobj_be = dobj_be;
        nc.srt_hash = quick_words_hash(jp + 28u, 10u);
        nc.m0_be = raw32_p(jp + 68u); nc.m3_be = raw32_p(jp + 80u);
        nc.m5_be = raw32_p(jp + 88u); nc.m7_be = raw32_p(jp + 96u); nc.m11_be = raw32_p(jp + 112u);
        nodes.push_back(nc);
    }
    if (drawn_here) {
        uint32_t np = 0u;
        if (!stree_check_node_draw(jobj, cls_be, jf, dobj_be, pass_mask, flags, rmode, sort_mode, cur_fr, mats, np, out_spec_flags)) return false;
        out_pobj += np;
    }
    const uint32_t hier_mask = (flags << 28) & 0xF0000000u;
    if ((jf & hier_mask) != 0u) {
        for (uint32_t ch = bswap32(child_be); ch != 0u; ch = ram_r32(ch + 8u)) {
            if (!stree_check_instance_child(c, ch, flags, rmode, sort_mode, cur_fr, nodes, mats, out_pobj, out_spec_flags, depth + 1)) return false;
        }
    }
    return true;
}

static bool stree_partition_walk(CPU* c, uint32_t jobj, uint32_t flags, uint32_t rmode, uint8_t sort_mode, uint32_t cur_fr,
                                 std::vector<StaticNodeCheck>& nodes,
                                 std::vector<StaticMatCheck>& mats,
                                 std::vector<uint32_t>& static_draw,
                                 std::vector<uint32_t>& dyn_single,
                                 std::vector<StaticDynSubtree>& dyn_subtrees,
                                 uint32_t& total_pobj,
                                 uint8_t& out_spec_flags) {
    if (jobj == 0u) return true;
    const uint8_t* const jp = g_mem + (jobj & 0x01FFFFFFu);
    const uint32_t cls_be   = raw32_p(jp + 0u);
    const uint32_t next_be  = raw32_p(jp + 8u);
    const uint32_t child_be = raw32_p(jp + 16u);
    uint32_t jf_be          = raw32_p(jp + 20u);
    const uint32_t dobj_be  = raw32_p(jp + 24u);
    uint32_t jf = bswap32(jf_be);

    // Handle static JOBJ_INSTANCE (0x1000) nodes directly! (Windmill Meadow has 70+ instanced trees/flowers/grass!)
    if (__builtin_expect((jf & 0x1000u) != 0u, 0)) {
        const uint32_t jcls = bswap32(cls_be);
        const bool ok_inst_cls = (jcls >= 0x80000000u && jcls + 76u < 0x81800000u && ram_r32(jcls + 64u) == 0x800F90BCu);
        if ((jf & 0x10u) != 0u) {
            if (!stree_is_moving(jobj, cur_fr) && raw32_p(jp + 128u) == 0u && nodes.size() < 1024u) {
                StaticNodeCheck nc{jobj, cls_be, next_be, child_be, jf_be & ~0x40000000u, dobj_be,
                                   quick_words_hash(jp + 28u, 10u), raw32_p(jp + 68u), raw32_p(jp + 80u),
                                   raw32_p(jp + 88u), raw32_p(jp + 96u), raw32_p(jp + 112u)};
                nodes.push_back(nc);
                return true;
            }
            dyn_subtrees.push_back({jobj, cls_be, next_be});
            return true;
        }
        const uint32_t inst_ch = bswap32(child_be);
        if (ok_inst_cls && inst_ch != 0u && raw32_p(jp + 128u) == 0u && !stree_is_moving(jobj, cur_fr) && nodes.size() < 1020u) {
            const size_t n0 = nodes.size(), m0 = mats.size();
            if ((jf & 0x800000u) == 0u && (jf & 0x40u) != 0u) {
                do_hsd_jobj_setup_matrix_fast(c, jobj);
                jf_be = raw32_p(jp + 20u);
                jf = bswap32(jf_be);
            }
            StaticNodeCheck nc{jobj, cls_be, next_be, child_be, jf_be & ~0x40000000u, dobj_be,
                               quick_words_hash(jp + 28u, 10u), raw32_p(jp + 68u), raw32_p(jp + 80u),
                               raw32_p(jp + 88u), raw32_p(jp + 96u), raw32_p(jp + 112u)};
            nodes.push_back(nc);
            uint32_t inst_pobj = 0u;
            uint8_t inst_spec = 0u;
            if (stree_check_instance_child(c, inst_ch, flags, rmode, sort_mode, cur_fr, nodes, mats, inst_pobj, inst_spec)) {
                if (inst_pobj > 0u) {
                    static_draw.push_back(jobj);
                    total_pobj += inst_pobj;
                    out_spec_flags |= inst_spec;
                }
                return true;
            }
            nodes.resize(n0);
            mats.resize(m0);
        }
        if (jp_on()) { g_jp.st_rej_flag++; g_jp.st_d_jf_or |= 0x1000u; }
        dyn_subtrees.push_back({jobj, cls_be, next_be});
        return true;
    }

    const uint32_t disp_mask = (flags << 18) & 0xFFFC0000u;
    const uint32_t pass_mask = jf & disp_mask;
    const bool drawn_here = ((jf & 0x10u) == 0u && pass_mask != 0u);

    // If this node's transform or traversal itself is dynamic (skeleton/particle/spline/rare H|R-billboard/RObj/known-moving),
    // keep the entire subtree dynamic! Standard BILLBOARD (0x200), VBILLBOARD (0x400), MTX_DIRTY (0x40), and constant/idle AObj
    // are supported directly via per-frame SRT + matrix validation (any actually-moving node auto-promotes to g_stree_mov in 1 frame!).
    const uint32_t bb = jf & 0xE00u;
    uint32_t bad_jf = jf & 0x4027u; // SKELETON(1|2|4) | PTCL(0x20) | SPLINE(0x4000)
    if (bb != 0u && bb != 0x200u && bb != 0x400u) bad_jf |= bb;
    const bool anim_xf = (raw32_p(jp + 128u) != 0u) || stree_is_moving(jobj, cur_fr);
    const uint32_t jcls = bswap32(cls_be);
    const bool valid_jcls = (jcls >= 0x80000000u && jcls + 76u < 0x81800000u && ram_r32(jcls + 64u) == 0x800F90BCu);
    if (bad_jf != 0u || anim_xf || !valid_jcls) {
        if (jp_on()) {
            if (bad_jf || !valid_jcls) { g_jp.st_rej_flag++; g_jp.st_d_jf_or |= bad_jf; }
            if (anim_xf) g_jp.st_rej_anim++;
        }
        dyn_subtrees.push_back({jobj, cls_be, next_be});
        return true;
    }

    if (nodes.size() >= 1024u) { if (jp_on()) g_jp.st_d_lim++; return false; }
    // Ensure matrix is up to date before snapshotting m0..m11 (only on actually drawn nodes, matching disp_sub)!
    if (drawn_here && (jf & 0x800000u) == 0u && (jf & 0x40u) != 0u) {
        do_hsd_jobj_setup_matrix_fast(c, jobj);
        jf_be = raw32_p(jp + 20u);
        jf = bswap32(jf_be);
    }
    StaticNodeCheck nc;
    nc.jobj        = jobj;
    nc.cls_be      = cls_be;
    nc.next_be     = next_be;
    nc.child_be    = child_be;
    nc.jf_clean_be = jf_be & ~0x40000000u;
    nc.dobj_be     = dobj_be;
    nc.srt_hash    = quick_words_hash(jp + 28u, 10u);
    nc.m0_be       = raw32_p(jp + 68u);
    nc.m3_be       = raw32_p(jp + 80u);
    nc.m5_be       = raw32_p(jp + 88u);
    nc.m7_be       = raw32_p(jp + 96u);
    nc.m11_be      = raw32_p(jp + 112u);
    nodes.push_back(nc);

    if (drawn_here) {
        uint32_t np = 0u;
        uint8_t nspec = 0u;
        if (stree_check_node_draw(jobj, cls_be, jf, dobj_be, pass_mask, flags, rmode, sort_mode, cur_fr, mats, np, nspec)) {
            if (np > 0u) {
                static_draw.push_back(jobj);
                total_pobj += np;
                out_spec_flags |= nspec;
            }
        } else {
            dyn_single.push_back(jobj);
        }
    }

    const uint32_t hier_mask = (flags << 28) & 0xF0000000u;
    if ((jf & hier_mask) != 0u) {
        for (uint32_t ch = bswap32(child_be); ch != 0u; ch = ram_r32(ch + 8u)) {
            if (!stree_partition_walk(c, ch, flags, rmode, sort_mode, cur_fr, nodes, mats, static_draw, dyn_single, dyn_subtrees, total_pobj, out_spec_flags)) {
                return false;
            }
        }
    }
    return true;
}

static void do_hsd_jobj_disp_all(CPU* c, uint32_t jobj, uint32_t vmtx, uint32_t flags, uint32_t rmode);

static bool dtree_try_run(CPU* c, uint32_t root_jobj, uint32_t vmtx, uint32_t flags, uint32_t rmode);
static inline void dtree_write_spec_patch(CPU* c, uint8_t* base, uint32_t gp_sz,
                                          const float vm[12], const DynSpecPatch& sp);

static bool stree_try_run(CPU* c, uint32_t root_jobj, uint32_t vmtx, uint32_t flags, uint32_t rmode) {
    if (__builtin_expect(g_stree_rec != nullptr || g_dtree_rec != nullptr ||
                         !g_dctx.valid || flags == 0u || root_jobj == 0u, 0)) {
        return false;
    }
    const uint32_t cur_fr = g_dctx.cur_frame;
    if (__builtin_expect(cur_fr < g_stree_last_frame, 0)) {
        for (uint32_t i = 0; i < kStaticTreeSlots; i++) g_stree[i].state = 0u;
        memset(g_stree_neg, 0, sizeof(StaticNegEntry) * kStaticNegSlots);
        memset(g_stree_mov, 0, sizeof(StaticMovEntry) * kStaticMovSlots);
        memset(g_stree_dynmat, 0, sizeof(StaticMovEntry) * kStaticMovSlots);
    }
    g_stree_last_frame = cur_fr;

    const uint64_t full_key = ((uint64_t)root_jobj << 32) | ((uint64_t)(flags & 0xFFu) << 24) |
                              ((uint64_t)(rmode >> 8) & 0xFFFFFFu);
    const uint32_t h32 = (uint32_t)(((full_key ^ (full_key >> 29)) * 0x9E3779B97F4A7C15ULL) >> 32);
    StaticNegEntry& neg = g_stree_neg[h32 & (kStaticNegSlots - 1u)];
    if (__builtin_expect(neg.key == full_key && (cur_fr - neg.frame) < 90u, 1)) {
        return false;
    }

    if (__builtin_expect(g_vita_direct_ok == 0u || g_gp_len != 0u, 0)) {
        if (!gp_dir_reserve(64u) || g_vita_direct_ok == 0u || g_gp_len != 0u) return false;
    }

    const uint32_t r13 = c->r[13];
    const uint8_t sort_mode = (ram_r32(r13 + (uint32_t)-21716) != 0u) ? 1u : 0u;
    const uint32_t eff_vmtx = (vmtx != 0u) ? vmtx : (ram_r32(r13 + (uint32_t)-21780) + 84u);
    StaticTreeEntry* const set = g_stree + (h32 & (kStaticTreeSets - 1u)) * kStaticTreeWays;
    uint32_t slot = 0xFFFFFFFFu;
    uint32_t lru = 0u;
    for (uint32_t w = 0u; w < kStaticTreeWays; w++) {
        if (set[w].state == 1u && set[w].full_key == full_key) { slot = w; break; }
        if (set[w].state == 0u) { lru = w; }
        else if (set[lru].state != 0u && set[w].last_use_fr < set[lru].last_use_fr) { lru = w; }
    }
    StaticTreeEntry& e = set[(slot != 0xFFFFFFFFu) ? slot : lru];
    const uint64_t st_t0 = jp_on() ? sceKernelGetProcessTimeWide() : 0u;

    if (slot != 0xFFFFFFFFu) {
        if (e.sort_mode != sort_mode ||
                   e.lmask_be != g_dctx.lmask_be || e.amask_be != g_dctx.amask_be ||
                   e.amblobj_be != g_dctx.amblobj_be || e.shadow_be != g_dctx.shadow_be || e.toon_be != g_dctx.toon_be ||
                   e.spec_lmask_be != g_dctx.spec_lmask_be || e.has_spec_light != (uint8_t)g_dctx.has_spec_light ||
                   ((e.has_spec_mat | e.has_jobj_spec) != 0u &&
                    (e.nlights_be != g_dctx.nlights_be ||
                     e.spec_lobj_meta_hash != g_dctx.spec_lobj_meta_hash)) ||
                   (g_dctx.amblobj != 0u && (e.amb_col_be != g_dctx.amb_col_be || e.amb_fl_be != g_dctx.amb_fl_be))) {
            if (jp_on()) g_jp.st_inv_hdr++;
        } else {
        bool valid = true;
        bool any_dirty = false;
        const uint32_t cur_par = ram_r32(root_jobj + 12u);
        if (cur_par != e.root_parent) {
            valid = false;
            if (jp_on()) g_jp.st_inv_par++;
        } else if (cur_par != 0u) {
            const uint8_t* const pp = g_mem + (cur_par & 0x01FFFFFFu);
            if ((raw32_p(pp + 20u) & 0x40000000u) != 0u ||
                raw32_p(pp + 68u) != e.par_m0_be || raw32_p(pp + 80u) != e.par_m3_be ||
                raw32_p(pp + 88u) != e.par_m5_be || raw32_p(pp + 96u) != e.par_m7_be ||
                raw32_p(pp + 112u) != e.par_m11_be) {
                valid = false;
                if (jp_on()) g_jp.st_inv_par++;
            }
        }
        if (valid) {
            for (const auto& nc : e.nodes) {
                const uint8_t* const jp = g_mem + (nc.jobj & 0x01FFFFFFu);
                const uint32_t jf_be = raw32_p(jp + 20u);
                if (raw32_p(jp + 0u) != nc.cls_be || raw32_p(jp + 8u) != nc.next_be ||
                    raw32_p(jp + 16u) != nc.child_be || (jf_be & ~0x40000000u) != nc.jf_clean_be ||
                    raw32_p(jp + 24u) != nc.dobj_be) {
                    stree_mark_moving(nc.jobj, cur_fr);
                    if (jp_on()) g_jp.st_inv_nf++;
                    valid = false;
                    continue;
                }
                if (__builtin_expect((jf_be & 0x40000000u) != 0u, 0)) {
                    any_dirty = true;
                    if (quick_words_hash(jp + 28u, 10u) != nc.srt_hash) {
                        stree_mark_moving(nc.jobj, cur_fr);
                        if (jp_on()) g_jp.st_inv_nm++;
                        valid = false;
                        continue; // Keep scanning to mark ALL moving nodes in 1 frame!
                    }
                }
                if (raw32_p(jp + 68u) != nc.m0_be || raw32_p(jp + 80u) != nc.m3_be ||
                    raw32_p(jp + 88u) != nc.m5_be || raw32_p(jp + 96u) != nc.m7_be ||
                    raw32_p(jp + 112u) != nc.m11_be) {
                    stree_mark_moving(nc.jobj, cur_fr);
                    if (jp_on()) g_jp.st_inv_nm++;
                    valid = false;
                    continue; // Keep scanning to mark ALL moving nodes in 1 frame!
                }
            }
        }
        if (valid) {
            for (const auto& ds : e.dyn_subtrees) {
                const uint8_t* const dp = g_mem + (ds.jobj & 0x01FFFFFFu);
                if (raw32_p(dp + 0u) != ds.cls_be || raw32_p(dp + 8u) != ds.next_be) {
                    if (jp_on()) g_jp.st_inv_ds++;
                    valid = false;
                    break;
                }
            }
        }
        if (valid) {
            const uint32_t phase = cur_fr & 3u;
            uint32_t mi = 0u;
            for (const auto& mc : e.mats) {
                const uint8_t* const mp = g_mem + (mc.mobj & 0x01FFFFFFu);
                const uint8_t* const mp_mat = g_mem + (mc.mat & 0x01FFFFFFu);
                bool mat_bad = false;
                if (raw32_p(mp + 4u) != mc.rmode_be || raw32_p(mp + 8u) != mc.tobj0_be ||
                    raw32_p(mp + 16u) != mc.pe_be || raw32_p(mp + 24u) != mc.tev_be ||
                    raw32_p(mp + 28u) != mc.tevreg_be) {
                    mat_bad = true;
                }
                if (!mat_bad && mc.tevreg_be != 0u && stree_hash_tevreg(bswap32(mc.tevreg_be)) != mc.tevreg_hash) {
                    mat_bad = true;
                }
                if (!mat_bad && raw32_p(mp_mat + 16u) != mc.mat_be_4) {
                    mat_bad = true;
                }
#ifdef __ARM_NEON
                if (!mat_bad) {
                    const uint32x4_t m_cur = vld1q_u32(reinterpret_cast<const uint32_t*>(mp_mat));
                    const uint32x4_t m_ref = vld1q_u32(mc.mat_be);
                    const uint32x4_t diff  = veorq_u32(m_cur, m_ref);
                    const uint32x2_t d2    = vorr_u32(vget_low_u32(diff), vget_high_u32(diff));
                    if ((vget_lane_u32(d2, 0) | vget_lane_u32(d2, 1)) != 0u) mat_bad = true;
                }
#else
                if (!mat_bad && (raw32_p(mp_mat + 0u) != mc.mat_be[0] || raw32_p(mp_mat + 4u) != mc.mat_be[1] ||
                    raw32_p(mp_mat + 8u) != mc.mat_be[2] || raw32_p(mp_mat + 12u) != mc.mat_be[3])) {
                    mat_bad = true;
                }
#endif
                if (!mat_bad && mc.n_tobj > 0u && (e.mats.size() <= 8u || g_dctx.is_ui_cam || (mi & 3u) == phase)) {
                    for (uint8_t t = 0u; t < mc.n_tobj; t++) {
                        const uint8_t* const tp = g_mem + (mc.tobj[t] & 0x01FFFFFFu);
                        const uint8_t* const ip = g_mem + (mc.im_ptr[t] & 0x01FFFFFFu);
                        if (raw32_p(tp + 76u) != mc.tflags_be[t] || raw32_p(tp + 88u) != mc.im_ptr_be[t] ||
                            tp[113u] != mc.img_idx[t] || raw32_p(ip) != mc.img_ptr_be[t] ||
                            raw32_p(ip + 4u) != mc.im_wh_be[t] || raw32_p(ip + 8u) != mc.im_fmt_be[t]) {
                            mat_bad = true;
                            break;
                        }
                        if (mc.tlut_ptr[t] != 0u) {
                            const uint8_t* const lp = g_mem + (mc.tlut_ptr[t] & 0x01FFFFFFu);
                            if (tp[112u] != mc.tlut_idx[t] || raw32_p(tp + 92u) != mc.tlut_obj_be[t] ||
                                raw32_p(lp) != mc.tlut_data_be[t] ||
                                (raw32_p(lp + 4u) ^ raw32_p(lp + 12u)) != mc.tlut_fmt_be[t]) {
                                mat_bad = true;
                                break;
                            }
                        }
                    }
                }
                if (mat_bad) {
                    stree_mark_dynmat(mc.jobj, cur_fr);
                    if (jp_on()) g_jp.st_inv_mat++;
                    valid = false;
                }
                mi++;
            }
        }
        if (__builtin_expect(valid, 1)) {
            // All SRTs and matrices verified identical — clear redundant MTX_DIRTY bits so dyn_subtrees don't rebuild ancestors!
            if (__builtin_expect(any_dirty, 0)) {
                for (const auto& nc : e.nodes) {
                    raw_w32(nc.jobj + 20u, nc.jf_clean_be);
                }
            }
            float32x4_t v0, v1, v2;
            load_vmtx_cached(eff_vmtx, v0, v1, v2);
            const bool vm_changed = (g_vmtx_s0 != e.vm_s0 || g_vmtx_s5 != e.vm_s5 || g_vmtx_s7 != e.vm_s7 || g_vmtx_s11 != e.vm_s11);
            if (__builtin_expect(e.has_jobj_spec != 0u && e.has_spec_mat != 0u && e.spec_patches.empty() && vm_changed, 0)) {
                valid = false;
            }
            alignas(16) float vm[12];
            const bool need_vm = valid && (vm_changed || !e.spec_patches.empty());
            if (need_vm) {
                vst1q_f32(vm + 0, v0); vst1q_f32(vm + 4, v1); vst1q_f32(vm + 8, v2);
            }
            if (valid && vm_changed) {
                uint8_t* const base = e.gp_bytes.data();
                const uint32_t gp_sz = (uint32_t)e.gp_bytes.size();
                const float k_eps = rd_f32(c->r[2] + (uint32_t)-28628);
                for (const auto& p : e.patches) {
                    if (__builtin_expect(p.pos_off + 48u > gp_sz, 0)) continue;
                    alignas(16) float out[12];
                    if (__builtin_expect(p.bb_flags == 0u, 1)) {
                        mtx_concat_f(vm, p.jm_le, out);
                    } else {
                        stree_compute_billboard_mtx(vm, p.jm_le, p.bb_flags, k_eps, out);
                    }
                    uint8_t* dp = base + p.pos_off;
                    vst1q_u8(dp + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 0))));
                    vst1q_u8(dp + 16, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 4))));
                    vst1q_u8(dp + 32, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 8))));
                    if (p.nrm_off != 0xFFFFFFFFu && p.nrm_off + 36u <= gp_sz) {
                        const float d00 = out[0] * out[0] + out[1] * out[1] + out[2] * out[2];
                        const float d11 = out[4] * out[4] + out[5] * out[5] + out[6] * out[6];
                        const float d22 = out[8] * out[8] + out[9] * out[9] + out[10] * out[10];
                        const float d01 = out[0] * out[4] + out[1] * out[5] + out[2] * out[6];
                        const float d02 = out[0] * out[8] + out[1] * out[9] + out[2] * out[10];
                        const float d12 = out[4] * out[8] + out[5] * out[9] + out[6] * out[10];
                        const float tol = 1e-4f * d00;
                        const bool is_unif = (d00 > 1e-6f && fabsf(d11 - d00) < tol && fabsf(d22 - d00) < tol &&
                                              fabsf(d01) < tol && fabsf(d02) < tol && fabsf(d12) < tol);
                        if (is_unif && fabsf(d00 - 1.0f) < 1e-4f) {
                            uint8_t* np = base + p.nrm_off;
                            memcpy(np + 0,  dp + 0,  12u);
                            memcpy(np + 12, dp + 16, 12u);
                            memcpy(np + 24, dp + 32, 12u);
                        } else {
                            alignas(16) float nrm[12];
                            if (is_unif) {
                                const float inv = 1.0f / d00;
                                nrm[0] = out[0] * inv; nrm[1] = out[1] * inv; nrm[2] = out[2] * inv; nrm[3] = 0.0f;
                                nrm[4] = out[4] * inv; nrm[5] = out[5] * inv; nrm[6] = out[6] * inv; nrm[7] = 0.0f;
                                nrm[8] = out[8] * inv; nrm[9] = out[9] * inv; nrm[10] = out[10] * inv; nrm[11] = 0.0f;
                            } else {
                                if (!mtx_inv_xpose_f(out, nrm)) memcpy(nrm, out, sizeof(nrm));
                            }
                            alignas(16) uint8_t nb[40];
                            vst1q_u8(nb + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(nrm + 0))));
                            vst1q_u8(nb + 12, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(nrm + 4))));
                            vst1q_u8(nb + 24, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(nrm + 8))));
                            memcpy(base + p.nrm_off, nb, 36u);
                        }
                    }
                }
                e.vm_s0 = g_vmtx_s0; e.vm_s5 = g_vmtx_s5; e.vm_s7 = g_vmtx_s7; e.vm_s11 = g_vmtx_s11;
            }
            if (valid && !e.spec_patches.empty()) {
                uint8_t* const base = e.gp_bytes.data();
                const uint32_t gp_sz = (uint32_t)e.gp_bytes.size();
                for (const auto& sp : e.spec_patches) {
                    dtree_write_spec_patch(c, base, gp_sz, vm, sp);
                }
            }
            if (valid && __builtin_expect(gp_dir_replay_bytes(e.gp_bytes.data(), (uint32_t)e.gp_bytes.size(),
                                                     e.chunk_ends.data(), (uint32_t)e.chunk_ends.size()), 1)) {
                stree_invalidate_shadows(c, g_dctx.gx);
                if (__builtin_expect((e.has_spec_mat | e.has_jobj_spec) != 0u, 0)) {
                    const int32_t nl = (int32_t)bswap32(g_dctx.nlights_be);
                    for (int32_t li = 0; li < nl && li < 8; li++) {
                        const uint32_t lo = ram_r32(0x8031D268u + (uint32_t)li * 4u);
                        if (lo != 0u) ram_w16(lo + 8u, (uint16_t)(ram_r16(lo + 8u) | 0x100u));
                    }
                    g_spec_epoch++;
                }
                e.last_use_fr = cur_fr;
                if (__builtin_expect(jp_on(), 0)) {
                    g_jp.t_stree += sceKernelGetProcessTimeWide() - st_t0;
                    g_jp.n_stree_hit++;
                    g_jp.n_stree_pobj += e.total_pobj;
                    g_jp.n_stree_bytes += (uint32_t)e.gp_bytes.size();
                }
                g_jp_slow_src = 2u;
                for (uint32_t dj : e.dyn_single_nodes) {
                    do_hsd_jobj_disp_node(c, dj, vmtx, flags, rmode);
                }
                for (const auto& ds : e.dyn_subtrees) {
                    if (!dtree_try_run(c, ds.jobj, vmtx, flags, rmode)) {
                        g_jp_slow_src = (flags & 2u) ? 5u : 4u;
                        do_hsd_jobj_disp_all(c, ds.jobj, vmtx, flags, rmode);
                    }
                }
                g_jp_slow_src = 0u;
                return true;
            }
        }
        }
        e.state = 0u;
    }

    // Partition the root scene graph into static opaque/cutout draw nodes + dynamic exceptions!
    const uint32_t root_par = ram_r32(root_jobj + 12u);
    if (root_par != 0u && (root_par < 0x80000000u || root_par + 128u >= 0x81800000u)) return false;
    if (root_par != 0u && (ram_r32(root_par + 20u) & 0x800000u) == 0u && (ram_r32(root_par + 20u) & 0x40u) != 0u) {
        const uint32_t pcls = ram_r32(root_par);
        if (pcls < 0x80000000u || pcls + 76u >= 0x81800000u || ram_r32(pcls + 64u) != 0x800F90BCu) return false;
        do_hsd_jobj_setup_matrix_fast(c, root_par);
    }
    std::vector<StaticNodeCheck>  nodes;
    std::vector<StaticMatCheck>   mats;
    std::vector<uint32_t>         static_draw;
    std::vector<uint32_t>         dyn_single;
    std::vector<StaticDynSubtree> dyn_subtrees;
    nodes.reserve(128);
    mats.reserve(64);
    static_draw.reserve(64);
    uint32_t total_pobj = 0u;
    uint8_t  spec_flags = 0u;
    const bool walk_ok = stree_partition_walk(c, root_jobj, flags, rmode, sort_mode, cur_fr, nodes, mats, static_draw, dyn_single, dyn_subtrees, total_pobj, spec_flags);
    // Allow >= 1 static PObj so even single-PObj static room/TV props cache cleanly
    if (!walk_ok || total_pobj < 1u) {
        if (jp_on() && total_pobj < 1u) g_jp.st_d_small++;
        neg.key = full_key; neg.frame = cur_fr;
        return false;
    }

    if (slot == 0xFFFFFFFFu && e.state == 1u && jp_on()) g_jp.st_inv_col++;
    // Record self-contained GP stream for all static opaque/cutout nodes in this tree!
    e.full_key = full_key;
    e.last_use_fr = cur_fr;
    e.key_jobj = root_jobj; e.key_flags = flags; e.key_rmode = rmode;
    e.root_parent = root_par;
    if (root_par != 0u) {
        const uint8_t* const pp = g_mem + (root_par & 0x01FFFFFFu);
        e.par_m0_be = raw32_p(pp + 68u); e.par_m3_be = raw32_p(pp + 80u);
        e.par_m5_be = raw32_p(pp + 88u); e.par_m7_be = raw32_p(pp + 96u); e.par_m11_be = raw32_p(pp + 112u);
    }
    e.sort_mode = sort_mode;
    e.lmask_be = g_dctx.lmask_be; e.amask_be = g_dctx.amask_be;
    e.amblobj_be = g_dctx.amblobj_be; e.amb_col_be = g_dctx.amb_col_be; e.amb_fl_be = g_dctx.amb_fl_be;
    e.shadow_be = g_dctx.shadow_be; e.toon_be = g_dctx.toon_be;
    e.spec_lmask_be = g_dctx.spec_lmask_be;
    e.nlights_be = g_dctx.nlights_be;
    e.spec_lobj_hash = g_dctx.spec_lobj_hash;
    e.spec_lobj_meta_hash = g_dctx.spec_lobj_meta_hash;
    e.has_spec_light = (uint8_t)g_dctx.has_spec_light;
    e.has_spec_mat = (spec_flags & 1u) ? 1u : 0u;
    e.has_jobj_spec = (spec_flags & 2u) ? 1u : 0u;
    e.total_pobj = total_pobj;
    e.patches.clear();
    e.spec_patches.clear();
    e.nodes             = std::move(nodes);
    e.mats              = std::move(mats);
    e.static_draw_nodes = std::move(static_draw);
    e.dyn_single_nodes  = std::move(dyn_single);
    e.dyn_subtrees      = std::move(dyn_subtrees);

    stree_invalidate_shadows(c, g_dctx.gx);
    if (spec_flags != 0u) {
        const int32_t nl = (int32_t)bswap32(g_dctx.nlights_be);
        for (int32_t li = 0; li < nl && li < 8; li++) {
            const uint32_t lo = ram_r32(0x8031D268u + (uint32_t)li * 4u);
            if (lo != 0u) ram_w16(lo + 8u, (uint16_t)(ram_r16(lo + 8u) | 0x100u));
        }
        g_spec_epoch++;
    }
    if (!gp_dir_record_begin(&e.gp_bytes, &e.chunk_ends)) {
        if (jp_on()) g_jp.st_rej_rec++;
        e.state = 0u; neg.key = full_key; neg.frame = cur_fr;
        return false;
    }
    g_stree_rec = &e;
    g_stree_spec_jobj = 0u;
    for (uint32_t sj : e.static_draw_nodes) {
        if (__builtin_expect((ram_r32(sj + 20u) & 0x1000u) != 0u, 0)) {
            do_hsd_jobj_disp_all(c, sj, vmtx, flags, rmode);
        } else {
            do_hsd_jobj_disp_node(c, sj, vmtx, flags, rmode);
        }
    }
    g_stree_spec_jobj = 0u;
    g_stree_rec = nullptr;
    const bool rec_ok = gp_dir_record_end();
    stree_invalidate_shadows(c, g_dctx.gx);
    if (rec_ok && e.gp_bytes.size() <= 393216u) {
        // Re-snapshot finalized matrices, SRT hashes, and TObj flags after recording
        // (recording rebuilds ancestors and clears TOBJ_MTX_DIRTY bit 31!)
        for (auto& nc : e.nodes) {
            const uint8_t* const jp = g_mem + (nc.jobj & 0x01FFFFFFu);
            nc.jf_clean_be = raw32_p(jp + 20u) & ~0x40000000u;
            nc.srt_hash    = quick_words_hash(jp + 28u, 10u);
            nc.m0_be       = raw32_p(jp + 68u);
            nc.m3_be       = raw32_p(jp + 80u);
            nc.m5_be       = raw32_p(jp + 88u);
            nc.m7_be       = raw32_p(jp + 96u);
            nc.m11_be      = raw32_p(jp + 112u);
        }
        for (auto& mc : e.mats) {
            for (uint8_t t = 0u; t < mc.n_tobj; t++) {
                mc.tflags_be[t] = raw32(mc.tobj[t] + 76u);
            }
        }
        float32x4_t v0, v1, v2;
        load_vmtx_cached(eff_vmtx, v0, v1, v2);
        e.vm_s0 = g_vmtx_s0; e.vm_s5 = g_vmtx_s5; e.vm_s7 = g_vmtx_s7; e.vm_s11 = g_vmtx_s11;
        e.state = 1u;
    } else {
        if (jp_on()) g_jp.st_rej_rec++;
        e.gp_bytes.clear(); e.chunk_ends.clear(); e.patches.clear(); e.spec_patches.clear();
        e.nodes.clear(); e.mats.clear();
        e.state = 0u; neg.key = full_key; neg.frame = cur_fr;
    }
    g_jp_slow_src = 2u;
    for (uint32_t dj : e.dyn_single_nodes) {
        do_hsd_jobj_disp_node(c, dj, vmtx, flags, rmode);
    }
    for (const auto& ds : e.dyn_subtrees) {
        if (!dtree_try_run(c, ds.jobj, vmtx, flags, rmode)) {
            g_jp_slow_src = (flags & 2u) ? 5u : 4u;
            do_hsd_jobj_disp_all(c, ds.jobj, vmtx, flags, rmode);
        }
    }
    g_jp_slow_src = 0u;
    if (e.state == 0u) {
        e.static_draw_nodes.clear(); e.dyn_single_nodes.clear(); e.dyn_subtrees.clear();
    }
    return true;
}

static inline void dtree_ensure_jobj_mtx_fast(CPU* c, uint32_t jobj) {
    const uint8_t* const jp = g_mem + (jobj & 0x01FFFFFFu);
    if (__builtin_expect((raw32_p(jp + 20u) & 0x40008000u) == 0x40000000u, 0)) {
        do_hsd_jobj_setup_matrix_fast(c, jobj);
    }
}

static inline void dtree_compute_nrm_be(const float out[12], const uint8_t* pos_be, uint8_t nrm_be[36]) {
    const float d00 = out[0] * out[0] + out[1] * out[1] + out[2] * out[2];
    const float d11 = out[4] * out[4] + out[5] * out[5] + out[6] * out[6];
    const float d22 = out[8] * out[8] + out[9] * out[9] + out[10] * out[10];
    const float d01 = out[0] * out[4] + out[1] * out[5] + out[2] * out[6];
    const float d02 = out[0] * out[8] + out[1] * out[9] + out[2] * out[10];
    const float d12 = out[4] * out[8] + out[5] * out[9] + out[6] * out[10];
    const float tol = 5e-3f * d00;
    const bool is_unif = (d00 > 1e-6f && fabsf(d11 - d00) < tol && fabsf(d22 - d00) < tol &&
                          fabsf(d01) < tol && fabsf(d02) < tol && fabsf(d12) < tol);
    if (__builtin_expect(is_unif && fabsf(d00 - 1.0f) < 2e-3f && pos_be != nullptr, 1)) {
        memcpy(nrm_be + 0,  pos_be + 0,  12u);
        memcpy(nrm_be + 12, pos_be + 16, 12u);
        memcpy(nrm_be + 24, pos_be + 32, 12u);
        return;
    }
    alignas(16) uint8_t nb[40];
    if (is_unif) {
        if (fabsf(d00 - 1.0f) >= 2e-3f) {
            const float inv = 1.0f / d00;
            vst1q_u8(nb + 0,  vrev32q_u8(vreinterpretq_u8_f32(vmulq_n_f32(vld1q_f32(out + 0), inv))));
            vst1q_u8(nb + 12, vrev32q_u8(vreinterpretq_u8_f32(vmulq_n_f32(vld1q_f32(out + 4), inv))));
            vst1q_u8(nb + 24, vrev32q_u8(vreinterpretq_u8_f32(vmulq_n_f32(vld1q_f32(out + 8), inv))));
        } else {
            vst1q_u8(nb + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 0))));
            vst1q_u8(nb + 12, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 4))));
            vst1q_u8(nb + 24, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 8))));
        }
    } else {
        alignas(16) float nrm[12];
        if (!mtx_inv_xpose_cofactor_f(out, nrm)) memcpy(nrm, out, sizeof(nrm));
        vst1q_u8(nb + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(nrm + 0))));
        vst1q_u8(nb + 12, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(nrm + 4))));
        vst1q_u8(nb + 24, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(nrm + 8))));
    }
    memcpy(nrm_be, nb, 36u);
}

static inline void dtree_write_tex_from_nrm_be(uint8_t* dst, const uint8_t nrm_be[36]) {
    memcpy(dst + 0,  nrm_be + 0,  12u);
    memset(dst + 12, 0, 4u);
    memcpy(dst + 16, nrm_be + 12, 12u);
    memset(dst + 28, 0, 4u);
    memcpy(dst + 32, nrm_be + 24, 12u);
    memset(dst + 44, 0, 4u);
}

static inline void dtree_write_mtx_patch(uint8_t* base, uint32_t gp_sz,
                                         uint32_t pos_off, uint32_t nrm_off, uint32_t tex_off,
                                         const float out[12]) {
    const uint8_t* pos_be = nullptr;
    if (__builtin_expect(pos_off != 0xFFFFFFFFu && pos_off + 48u <= gp_sz, 1)) {
        uint8_t* dp = base + pos_off;
        vst1q_u8(dp + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 0))));
        vst1q_u8(dp + 16, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 4))));
        vst1q_u8(dp + 32, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(out + 8))));
        pos_be = dp;
    }
    if (nrm_off != 0xFFFFFFFFu || tex_off != 0xFFFFFFFFu) {
        alignas(16) uint8_t nrm_be[36];
        dtree_compute_nrm_be(out, pos_be, nrm_be);
        if (nrm_off != 0xFFFFFFFFu && nrm_off + 36u <= gp_sz) {
            memcpy(base + nrm_off, nrm_be, 36u);
        }
        if (tex_off != 0xFFFFFFFFu && tex_off + 48u <= gp_sz) {
            dtree_write_tex_from_nrm_be(base + tex_off, nrm_be);
        }
    }
}

static inline void dtree_write_spec_patch(CPU* c, uint8_t* base, uint32_t gp_sz,
                                          const float vm[12], const DynSpecPatch& sp) {
    if (__builtin_expect(sp.dir_off < 12u || sp.dir_off + 12u > gp_sz, 0)) return;
    if (sp.jobj == 0u) {
        // Camera-default specular light (no JOBJ_SPECULAR): refresh pos + half-vec from live lo+148+40..63
        memcpy(base + sp.dir_off - 12u, phys_ptr(sp.lo + 148u + 40u), 24u);
        return;
    }
    memcpy(base + sp.dir_off - 12u, phys_ptr(sp.lo + 148u + 40u), 12u);
    dtree_ensure_jobj_mtx_fast(c, sp.jobj);
    const float jx = rd_f32(sp.jobj + 80u);
    const float jy = rd_f32(sp.jobj + 96u);
    const float jz = rd_f32(sp.jobj + 112u);
    const float px = vm[0] * jx + vm[1] * jy + vm[2] * jz + vm[3];
    const float py = vm[4] * jx + vm[5] * jy + vm[6] * jz + vm[7];
    const float pz = vm[8] * jx + vm[9] * jy + vm[10] * jz + vm[11];
    constexpr float kFltMin = 1.17549435e-38f;
    float ex, ey, ez;
    if (fabsf(px) <= kFltMin && fabsf(py) <= kFltMin && fabsf(pz) <= kFltMin) {
        ex = 0.0f; ey = 0.0f; ez = -1.0f;
    } else {
        const float inv = 1.0f / sqrtf(px * px + py * py + pz * pz);
        ex = px * inv; ey = py * inv; ez = pz * inv;
    }
    const uint16_t ltype = ram_r16(sp.lo + 8u) & 3u;
    const float lx = rd_f32(sp.lo + 60u);
    const float ly = rd_f32(sp.lo + 64u);
    const float lz = rd_f32(sp.lo + 68u);
    float hx = 0.0f, hy = 0.0f, hz = 1.0f;
    bool need_norm = true;
    if (ltype == 1u) {
        hx = lx + ex; hy = ly + ey; hz = lz + ez;
    } else if (ltype == 2u || ltype == 3u) {
        const float dx = px - lx, dy = py - ly, dz = pz - lz;
        if (fabsf(dx) <= kFltMin && fabsf(dy) <= kFltMin && fabsf(dz) <= kFltMin) {
            need_norm = false;
        } else {
            const float inv = 1.0f / sqrtf(dx * dx + dy * dy + dz * dz);
            hx = dx * inv + ex; hy = dy * inv + ey; hz = dz * inv + ez;
        }
    } else {
        need_norm = false;
    }
    if (need_norm) {
        if (fabsf(hx) <= kFltMin && fabsf(hy) <= kFltMin && fabsf(hz) <= kFltMin) {
            hx = 0.0f; hy = 0.0f; hz = 1.0f;
        } else {
            const float inv = 1.0f / sqrtf(hx * hx + hy * hy + hz * hz);
            hx *= inv; hy *= inv; hz *= inv;
        }
    }
    const float neg[4] = { -hx, -hy, -hz, 0.0f };
    alignas(16) uint8_t be[16];
    vst1q_u8(be, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(neg))));
    memcpy(base + sp.dir_off, be, 12u);
}

static bool dtree_check_node_draw(uint32_t jobj, uint32_t cls_be, uint32_t jf, uint32_t dobj_be,
                                  uint32_t pass_mask, uint32_t flags, uint32_t rmode, uint8_t sort_mode, uint32_t cur_fr,
                                  std::vector<DynDObjCheck>& dobjs, std::vector<DynMatCheck>& mats,
                                  uint32_t& out_pobj, uint8_t& out_spec_mat,
                                  uint64_t& out_draw_mask, uint64_t& out_fb_mask) {
    out_pobj = 0u;
    out_draw_mask = 0ULL;
    out_fb_mask = 0ULL;
    const bool is_xlu = ((pass_mask & 0x80000u) != 0u);
    if (is_xlu && (sort_mode != 0u || flags != 2u)) return false;
    if (sort_mode != 0u && (pass_mask & 0x100000u) != 0u) return false;

    const size_t dobjs_base = dobjs.size();
    const size_t mats_base = mats.size();
    const uint32_t jcls = bswap32(cls_be);
    if (ram_r32(jcls + 68u) != 0x800FEE50u || ram_r32(jcls + 72u) != 0x800FF05Cu) {
        if (jp_on()) g_jp.dt_fb_mask |= (1u << 0);
        if (is_xlu) return false;
        out_fb_mask = ~0ULL;
        return true;
    }
    const bool jobj_has_spec = ((rmode & 0x04000000u) == 0u && (jf & 0x10000u) != 0u && g_dctx.has_spec_light);

    uint32_t pass_bits = 0u;
    if (pass_mask & 0x40000u)  pass_bits |= 2u;
    if (pass_mask & 0x80000u)  pass_bits |= 4u;
    if (pass_mask & 0x100000u) pass_bits |= 8u;

    uint32_t node_pobj = 0u;
    uint8_t node_spec = jobj_has_spec ? 2u : 0u;
    uint64_t draw_mask = 0ULL;
    uint64_t fb_mask = 0ULL;

    uint32_t d_idx = 0u;
    for (uint32_t d = bswap32(dobj_be); d != 0u; d = ram_r32(d + 4u), d_idx++) {
        if (dobjs.size() >= 512u) { dobjs.resize(dobjs_base); mats.resize(mats_base); return false; }
        const uint8_t* const dp = g_mem + (d & 0x01FFFFFFu);
        const uint32_t next_be = raw32_p(dp + 4u);
        const uint32_t mobj_be = raw32_p(dp + 8u);
        const uint32_t pobj_be = raw32_p(dp + 12u);
        const uint32_t df_be   = raw32_p(dp + 20u);
        dobjs.push_back({ d, df_be, next_be, mobj_be, pobj_be });

        const uint32_t df = bswap32(df_be);
        if ((df & 1u) != 0u || (df & pass_bits) == 0u) continue;

        const size_t d_mats_base = mats.size();
        auto dobj_fb = [&](uint32_t reason_bit) -> bool {
            mats.resize(d_mats_base);
            if (jp_on()) g_jp.dt_fb_mask |= reason_bit;
            if (is_xlu) { dobjs.resize(dobjs_base); mats.resize(mats_base); return false; }
            if (d_idx < 64u) {
                fb_mask |= (1ULL << d_idx);
                return true;
            }
            // Rare >64 DObjs on one JObj: fall back entire node
            dobjs.resize(dobjs_base); mats.resize(mats_base);
            out_pobj = 0u; out_draw_mask = 0ULL; out_fb_mask = ~0ULL;
            return false;
        };

        if (d_idx >= 64u) {
            if (!dobj_fb(1u << 0)) return !is_xlu;
            continue;
        }
        if (dtree_is_dyndobj(d, cur_fr)) {
            if (!dobj_fb(1u << 1)) return false;
            continue;
        }
        if (ram_r32(ram_r32(d) + 60u) != 0x800E67B8u) { if (!dobj_fb(1u << 0)) return false; continue; }
        const uint32_t mobj = bswap32(mobj_be);
        if (mobj == 0u) { if (!dobj_fb(1u << 0)) return false; continue; }
        const uint8_t* const mp = g_mem + (mobj & 0x01FFFFFFu);
        const uint32_t mcls = bswap32(raw32_p(mp + 0u));
        if (ram_r32(mcls + 72u) != 0x800EC224u) { if (!dobj_fb(1u << 0)) return false; continue; }
        const uint32_t m_rmode_be = raw32_p(mp + 4u);
        const uint32_t m_rmode = bswap32(m_rmode_be);
        uint8_t d_spec = 0u;
        if ((m_rmode & 0x8u) != 0u && (g_dctx.has_spec_light || g_dctx.spec_lmask_be != 0u)) d_spec = 1u;
        if ((m_rmode & 0x04000000u) != 0u && g_dctx.shadow_be != 0u) { if (!dobj_fb(1u << 3)) return false; continue; }
        if ((m_rmode & 0x1000u) != 0u && g_dctx.toon_be != 0u) { if (!dobj_fb(1u << 4)) return false; continue; }
        const uint32_t pe_be = raw32_p(mp + 16u);
        const uint32_t pe = bswap32(pe_be);
        if (flags != 2u && pe != 0u && ram_r8(pe + 4u) != 0u) { if (!dobj_fb(1u << 5)) return false; continue; }
        const uint32_t tev_be = raw32_p(mp + 24u);
        if (g_dctx.is_ui_cam && tev_be != 0u) { if (!dobj_fb(1u << 0)) return false; continue; }
        const uint32_t tevreg_be = raw32_p(mp + 28u);
        const uint32_t mat = bswap32(raw32_p(mp + 12u));
        if (mat == 0u) { if (!dobj_fb(1u << 0)) return false; continue; }

        const uint32_t tobj0_be = raw32_p(mp + 8u);
        DynMatCheck mc{};
        mc.jobj = jobj; mc.dobj = d; mc.mobj = mobj; mc.mat = mat;
        mc.rmode_be = m_rmode_be; mc.tobj0_be = tobj0_be;
        mc.pe_be = pe_be; mc.tev_be = tev_be; mc.tevreg_be = tevreg_be;
        mc.tevreg_hash = (tevreg_be != 0u) ? stree_hash_tevreg(bswap32(tevreg_be)) : 0u;
        uint32_t ti = bswap32(tobj0_be);
        uint8_t nt = 0u;
        uint32_t t_fail = 0u;
        while (ti != 0u) {
            if (nt >= 2u) { t_fail = (1u << 6); break; }
            const uint32_t tflags_be = raw32(ti + 76u);
            const uint32_t tf = bswap32(tflags_be);
            const uint32_t coord = tf & 0xFu;
            if (coord >= 1u && coord <= 3u) { t_fail = (1u << 7); break; }
            const uint32_t im_ptr_be = raw32(ti + 88u);
            const uint32_t im_ptr = bswap32(im_ptr_be);
            if (im_ptr == 0u) { t_fail = (1u << 0); break; }
            mc.tobj[nt]      = ti;
            mc.tflags_be[nt] = tflags_be;
            mc.im_ptr[nt]    = im_ptr;
            mc.im_ptr_be[nt] = im_ptr_be;
            mc.img_idx[nt]   = ram_r8(ti + 113u);
            mc.img_ptr_be[nt]= raw32(im_ptr);
            mc.im_wh_be[nt]  = raw32(im_ptr + 4u);
            mc.im_fmt_be[nt] = raw32(im_ptr + 8u);
            mc.tx_be[nt]     = raw32(ti + 128u);
            mc.ty_be[nt]     = raw32(ti + 144u);
            const int32_t fmt = (int32_t)bswap32(mc.im_fmt_be[nt]);
            if (fmt >= 8 && fmt <= 10) {
                const uint8_t tl_idx = ram_r8(ti + 112u);
                const uint32_t tl_obj_be = raw32(ti + 92u);
                const uint32_t tl_ptr = (tl_idx != 0xFFu)
                    ? ram_r32(ram_r32(ti + 108u) + ((uint32_t)tl_idx << 2))
                    : bswap32(tl_obj_be);
                if (tl_ptr == 0u) { t_fail = (1u << 0); break; }
                mc.tlut_idx[nt]     = tl_idx;
                mc.tlut_obj_be[nt]  = tl_obj_be;
                mc.tlut_ptr[nt]     = tl_ptr;
                mc.tlut_data_be[nt] = raw32(tl_ptr);
                mc.tlut_fmt_be[nt]  = raw32(tl_ptr + 4u) ^ raw32(tl_ptr + 12u);
            }
            nt++;
            ti = ram_r32(ti + 8u);
        }
        if (t_fail != 0u) { if (!dobj_fb(t_fail)) return false; continue; }
        mc.n_tobj = nt;

        uint32_t d_pobj = 0u;
        uint32_t p_fail = 0u;
        for (uint32_t p = bswap32(pobj_be); p != 0u; p = ram_r32(p + 4u)) {
            const uint16_t pf = ram_r16(p + 12u);
            if (pf & 0x800u) continue;
            if ((pf & 0xC000u) == 0xC000u) continue;
            if (ram_r32(ram_r32(p) + 64u) != 0x800F8300u) { p_fail = (1u << 0); break; }
            const uint16_t ptype = pf & 0x3000u;
            if (ptype == 0x1000u) { p_fail = (1u << 8); break; }
            if (ptype != 0x0000u && ptype != 0x2000u) { p_fail = (1u << 9); break; }
            d_pobj++;
        }
        if (p_fail != 0u) { if (!dobj_fb(p_fail)) return false; continue; }

        if (d_pobj > 0u) {
            bool seen = false;
            for (const auto& ex : mats) { if (ex.mobj == mobj && ex.dobj == d) { seen = true; break; } }
            if (!seen) {
                if (mats.size() >= 256u) { dobjs.resize(dobjs_base); mats.resize(mats_base); return false; }
                const uint8_t* const mp_mat = g_mem + (mat & 0x01FFFFFFu);
                for (int k = 0; k < 4; k++) mc.mat_be[k] = raw32_p(mp_mat + k * 4u);
                mc.mat_be_4 = raw32_p(mp_mat + 16u);
                mats.push_back(mc);
            }
            draw_mask |= (1ULL << d_idx);
            node_pobj += d_pobj;
            node_spec |= d_spec;
        }
    }
    out_pobj = node_pobj;
    if (draw_mask != 0ULL) out_spec_mat |= node_spec;
    out_draw_mask = draw_mask;
    out_fb_mask = fb_mask;
    return true;
}

static bool dtree_walk(uint32_t jobj, uint32_t flags, uint32_t rmode, uint8_t sort_mode, uint32_t cur_fr,
                       std::vector<DynNodeCheck>& nodes, std::vector<DynDObjCheck>& dobjs,
                       std::vector<DynMatCheck>& mats, std::vector<DynNodeMask>& draw_nodes,
                       std::vector<DynNodeMask>& fallback_nodes, std::vector<uint32_t>& fallback_subtrees,
                       uint32_t& total_pobj, uint8_t& out_spec_mat, int depth = 0) {
    if (jobj == 0u || depth > 48 || nodes.size() >= 256u) return false;
    const uint8_t* const jp = g_mem + (jobj & 0x01FFFFFFu);
    const uint32_t cls_be   = raw32_p(jp + 0u);
    const uint32_t next_be  = raw32_p(jp + 8u);
    const uint32_t child_be = raw32_p(jp + 16u);
    const uint32_t jf_be    = raw32_p(jp + 20u);
    const uint32_t dobj_be  = raw32_p(jp + 24u);
    const uint32_t jf       = bswap32(jf_be);

    const uint32_t bb = jf & 0xE00u;
    const uint32_t jcls = bswap32(cls_be);
    const bool bad_sub = ((jf & 0x5020u) != 0u) || (bb != 0u && bb != 0x200u && bb != 0x400u) ||
                         (jcls < 0x80000000u || jcls + 76u >= 0x81800000u);
    if (bad_sub) {
        if (depth > 0 && (flags & 2u) == 0u) {
            nodes.push_back({ jobj, cls_be, next_be, child_be, jf_be & ~0x40000000u, dobj_be });
            fallback_subtrees.push_back(jobj);
            if (jp_on()) g_jp.dt_fb_mask |= (1u << 10);
            return true;
        }
        return false;
    }

    nodes.push_back({ jobj, cls_be, next_be, child_be, jf_be & ~0x40000000u, dobj_be });

    const uint32_t disp_mask = (flags << 18) & 0xFFFC0000u;
    const uint32_t pass_mask = jf & disp_mask;
    if ((jf & 0x10u) == 0u && pass_mask != 0u) {
        uint32_t np = 0u;
        uint64_t dmask = 0ULL, fmask = 0ULL;
        if (!dtree_check_node_draw(jobj, cls_be, jf, dobj_be, pass_mask, flags, rmode, sort_mode, cur_fr,
                                   dobjs, mats, np, out_spec_mat, dmask, fmask)) {
            return false;
        }
        if (dmask != 0ULL && np > 0u) {
            draw_nodes.push_back({ jobj, dmask });
            total_pobj += np;
        }
        if (fmask != 0ULL) {
            fallback_nodes.push_back({ jobj, fmask });
        }
    }

    const uint32_t hier_mask = (flags << 28) & 0xF0000000u;
    if ((jf & hier_mask) != 0u) {
        for (uint32_t ch = bswap32(child_be); ch != 0u; ch = ram_r32(ch + 8u)) {
            if (!dtree_walk(ch, flags, rmode, sort_mode, cur_fr, nodes, dobjs, mats, draw_nodes,
                            fallback_nodes, fallback_subtrees, total_pobj, out_spec_mat, depth + 1)) {
                return false;
            }
        }
    }
    return true;
}

static bool dtree_try_run(CPU* c, uint32_t root_jobj, uint32_t vmtx, uint32_t flags, uint32_t rmode) {
    if (__builtin_expect(g_stree_rec != nullptr || g_dtree_rec != nullptr ||
                         flags == 0u || root_jobj == 0u, 0)) {
        return false;
    }
    if (__builtin_expect(!g_dctx.valid, 0)) ensure_dctx(c);
    const uint32_t cur_fr = g_dctx.cur_frame;
    if (__builtin_expect(cur_fr < g_dtree_last_frame, 0)) {
        for (uint32_t i = 0; i < kDynTreeSlots; i++) g_dtree[i].state = 0u;
        memset(g_dtree_neg, 0, sizeof(StaticNegEntry) * kDynNegSlots);
        memset(g_dtree_dyndobj, 0, sizeof(StaticMovEntry) * kStaticMovSlots);
    }
    g_dtree_last_frame = cur_fr;

    const uint64_t full_key = ((uint64_t)root_jobj << 32) | ((uint64_t)(flags & 0xFFu) << 24) |
                              ((uint64_t)(rmode >> 8) & 0xFFFFFFu);
    const uint32_t h32 = (uint32_t)(((full_key ^ (full_key >> 29)) * 0x9E3779B97F4A7C15ULL) >> 32);
    if (__builtin_expect(dtree_neg_has(h32, full_key, cur_fr), 0)) {
        if (jp_on()) g_jp.dt_rej_neg++;
        return false;
    }

    if (__builtin_expect(g_vita_direct_ok == 0u || g_gp_len != 0u, 0)) {
        if (!gp_dir_reserve(64u) || g_vita_direct_ok == 0u || g_gp_len != 0u) return false;
    }

    const uint64_t dt_t0 = jp_on() ? sceKernelGetProcessTimeWide() : 0u;
    const uint32_t r13 = c->r[13];
    const uint8_t sort_mode = (ram_r32(r13 + (uint32_t)-21716) != 0u) ? 1u : 0u;
    const uint32_t eff_vmtx = (vmtx != 0u) ? vmtx : (ram_r32(r13 + (uint32_t)-21780) + 84u);

    DynamicTreeEntry* const set = g_dtree + (h32 & (kDynTreeSets - 1u)) * kDynTreeWays;
    uint32_t slot = 0xFFFFFFFFu;
    uint32_t lru = 0u;
    for (uint32_t w = 0u; w < kDynTreeWays; w++) {
        if (set[w].state == 1u && set[w].full_key == full_key) { slot = w; break; }
        if (set[w].state == 0u) { lru = w; }
        else if (set[lru].state != 0u && set[w].last_use_fr < set[lru].last_use_fr) { lru = w; }
    }
    DynamicTreeEntry& e = set[(slot != 0xFFFFFFFFu) ? slot : lru];

    bool mat_failed = false;
    uint32_t failed_mat_dobj = 0u;
    if (slot != 0xFFFFFFFFu) {
        bool valid = true;
        uint32_t hmask = 0u;
        if (e.sort_mode != sort_mode) hmask |= 1u;
        if (e.root_parent != ram_r32(root_jobj + 12u)) hmask |= 2u;
        if (e.lmask_be != g_dctx.lmask_be || e.amask_be != g_dctx.amask_be) hmask |= 4u;
        if (e.amblobj_be != g_dctx.amblobj_be || (g_dctx.amblobj != 0u && (e.amb_col_be != g_dctx.amb_col_be || e.amb_fl_be != g_dctx.amb_fl_be))) hmask |= 8u;
        if (e.shadow_be != g_dctx.shadow_be || e.toon_be != g_dctx.toon_be) hmask |= 16u;
        if (e.spec_lmask_be != g_dctx.spec_lmask_be || e.has_spec_light != (uint8_t)g_dctx.has_spec_light) hmask |= 32u;
        if ((e.has_spec_mat | e.has_jobj_spec) != 0u) {
            if (e.nlights_be != g_dctx.nlights_be || e.spec_lobj_meta_hash != g_dctx.spec_lobj_meta_hash) hmask |= 64u;
        }
        if (hmask != 0u) {
            valid = false;
            if (jp_on()) { g_jp.dt_inv_hdr++; g_jp.dt_inv_hdr_mask |= hmask; }
        }
        if (valid) {
            for (const auto& nc : e.nodes) {
                const uint8_t* const jp = g_mem + (nc.jobj & 0x01FFFFFFu);
                if (raw32_p(jp + 0u) != nc.cls_be || raw32_p(jp + 8u) != nc.next_be ||
                    raw32_p(jp + 16u) != nc.child_be || (raw32_p(jp + 20u) & ~0x40000000u) != nc.jf_clean_be ||
                    raw32_p(jp + 24u) != nc.dobj_be) {
                    valid = false;
                    if (jp_on()) g_jp.dt_inv_node++;
                    break;
                }
            }
        }
        if (valid) {
            for (const auto& dc : e.dobjs) {
                const uint8_t* const dp = g_mem + (dc.dobj & 0x01FFFFFFu);
                if (raw32_p(dp + 20u) != dc.df_be || raw32_p(dp + 4u) != dc.next_be ||
                    raw32_p(dp + 8u) != dc.mobj_be || raw32_p(dp + 12u) != dc.pobj_be) {
                    valid = false;
                    if (jp_on()) g_jp.dt_inv_dobj++;
                    break;
                }
            }
        }
        if (valid) {
            for (const auto& mc : e.mats) {
                const uint8_t* const mp = g_mem + (mc.mobj & 0x01FFFFFFu);
                const uint8_t* const mp_mat = g_mem + (mc.mat & 0x01FFFFFFu);
                if (raw32_p(mp + 4u) != mc.rmode_be || raw32_p(mp + 8u) != mc.tobj0_be ||
                    raw32_p(mp + 16u) != mc.pe_be || raw32_p(mp + 24u) != mc.tev_be ||
                    raw32_p(mp + 28u) != mc.tevreg_be || raw32_p(mp_mat + 16u) != mc.mat_be_4) {
                    valid = false; mat_failed = true; failed_mat_dobj = mc.dobj; break;
                }
                if (mc.tevreg_be != 0u && stree_hash_tevreg(bswap32(mc.tevreg_be)) != mc.tevreg_hash) {
                    valid = false; mat_failed = true; failed_mat_dobj = mc.dobj; break;
                }
#ifdef __ARM_NEON
                {
                    const uint32x4_t m_cur = vld1q_u32(reinterpret_cast<const uint32_t*>(mp_mat));
                    const uint32x4_t m_ref = vld1q_u32(mc.mat_be);
                    const uint32x4_t diff  = veorq_u32(m_cur, m_ref);
                    const uint32x2_t d2    = vorr_u32(vget_low_u32(diff), vget_high_u32(diff));
                    if ((vget_lane_u32(d2, 0) | vget_lane_u32(d2, 1)) != 0u) { valid = false; mat_failed = true; failed_mat_dobj = mc.dobj; break; }
                }
#else
                if (raw32_p(mp_mat + 0u) != mc.mat_be[0] || raw32_p(mp_mat + 4u) != mc.mat_be[1] ||
                    raw32_p(mp_mat + 8u) != mc.mat_be[2] || raw32_p(mp_mat + 12u) != mc.mat_be[3]) {
                    valid = false; mat_failed = true; failed_mat_dobj = mc.dobj; break;
                }
#endif
                for (uint8_t t = 0u; t < mc.n_tobj; t++) {
                    const uint8_t* const tp = g_mem + (mc.tobj[t] & 0x01FFFFFFu);
                    const uint8_t* const ip = g_mem + (mc.im_ptr[t] & 0x01FFFFFFu);
                    if (raw32_p(tp + 76u) != mc.tflags_be[t] || raw32_p(tp + 88u) != mc.im_ptr_be[t] ||
                        tp[113u] != mc.img_idx[t] || raw32_p(ip) != mc.img_ptr_be[t] ||
                        raw32_p(ip + 4u) != mc.im_wh_be[t] || raw32_p(ip + 8u) != mc.im_fmt_be[t] ||
                        raw32_p(tp + 128u) != mc.tx_be[t] || raw32_p(tp + 144u) != mc.ty_be[t]) {
                        valid = false; mat_failed = true; failed_mat_dobj = mc.dobj; break;
                    }
                    if (mc.tlut_ptr[t] != 0u) {
                        const uint8_t* const lp = g_mem + (mc.tlut_ptr[t] & 0x01FFFFFFu);
                        if (tp[112u] != mc.tlut_idx[t] || raw32_p(tp + 92u) != mc.tlut_obj_be[t] ||
                            raw32_p(lp) != mc.tlut_data_be[t] ||
                            (raw32_p(lp + 4u) ^ raw32_p(lp + 12u)) != mc.tlut_fmt_be[t]) {
                            valid = false; mat_failed = true; failed_mat_dobj = mc.dobj; break;
                        }
                    }
                }
                if (!valid) break;
            }
            if (mat_failed && jp_on()) g_jp.dt_inv_mat++;
        }
        if (valid) {
            for (const auto& b : e.bones) {
                if (b.need_ib && raw32(b.bj + 120u) != b.ib_addr_be) {
                    valid = false;
                    if (jp_on()) g_jp.dt_inv_bone++;
                    break;
                }
            }
        }
        if (__builtin_expect(valid, 1)) {
            alignas(16) float vm[12];
            {
                float32x4_t v0, v1, v2;
                load_vmtx_cached(eff_vmtx, v0, v1, v2);
                vst1q_f32(vm + 0, v0); vst1q_f32(vm + 4, v1); vst1q_f32(vm + 8, v2);
            }
            uint8_t* const base = e.gp_bytes.data();
            const uint32_t gp_sz = (uint32_t)e.gp_bytes.size();

            // Compute scale_m once per unique scale_jobj (usually 0!)
            alignas(16) float scale_m[16][12];
            const uint32_t n_sc = (uint32_t)e.scale_nodes.size();
            for (uint32_t si = 0u; si < n_sc; si++) {
                dtree_ensure_jobj_mtx_fast(c, e.scale_nodes[si]);
                do_hsd_mk_envelope_model_node_mtx(c, e.scale_nodes[si], scale_m[si]);
            }

            // Compute vm * (jm * ib) ONCE per unique bone in this character!
            alignas(16) static float   vm_bones[192][12];
            alignas(16) static uint8_t vm_bone_pos_be[192][48];
            alignas(16) static uint8_t vm_bone_nrm_be[192][36];
            uint8_t vm_bone_pos_ready[192];
            uint8_t vm_bone_nrm_ready[192];
            const uint32_t n_bones = (uint32_t)e.bones.size();
            if (n_bones > 0u) {
                memset(vm_bone_pos_ready, 0, n_bones);
                memset(vm_bone_nrm_ready, 0, n_bones);
            }
            for (uint32_t bi = 0u; bi < n_bones; bi++) {
                const DynBone& b = e.bones[bi];
                dtree_ensure_jobj_mtx_fast(c, b.bj);
                alignas(16) float jm[12];
                mtx_load_be(b.bj + 68u, jm);
                if (b.need_ib) {
                    alignas(16) float tmp[12];
                    mtx_concat_f(jm, b.ib_le, tmp);
                    mtx_concat_f(vm, tmp, vm_bones[bi]);
                } else {
                    mtx_concat_f(vm, jm, vm_bones[bi]);
                }
            }

            // Patch all envelope XF matrix slots directly into e.gp_bytes via linearity!
            const DynEnvWeight* const w_arr = e.env_weights.data();
            for (const auto& p : e.env_patches) {
                const DynEnvWeight* pw = w_arr + p.w_start;
                if (p.w_count == 1u && fabsf(pw[0].w - 1.0f) < 1e-4f) {
                    const uint16_t bi = pw[0].bone_idx;
                    if (p.scale_idx == 0xFFu) {
                        if (!vm_bone_pos_ready[bi]) {
                            const float* bm = vm_bones[bi];
                            uint8_t* dp = vm_bone_pos_be[bi];
                            vst1q_u8(dp + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(bm + 0))));
                            vst1q_u8(dp + 16, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(bm + 4))));
                            vst1q_u8(dp + 32, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(bm + 8))));
                            vm_bone_pos_ready[bi] = 1u;
                        }
                        if (__builtin_expect(p.pos_off != 0xFFFFFFFFu && p.pos_off + 48u <= gp_sz, 1)) {
                            memcpy(base + p.pos_off, vm_bone_pos_be[bi], 48u);
                        }
                        if (p.nrm_off != 0xFFFFFFFFu || p.tex_off != 0xFFFFFFFFu) {
                            if (!vm_bone_nrm_ready[bi]) {
                                dtree_compute_nrm_be(vm_bones[bi], vm_bone_pos_be[bi], vm_bone_nrm_be[bi]);
                                vm_bone_nrm_ready[bi] = 1u;
                            }
                            if (p.nrm_off != 0xFFFFFFFFu && p.nrm_off + 36u <= gp_sz) {
                                memcpy(base + p.nrm_off, vm_bone_nrm_be[bi], 36u);
                            }
                            if (p.tex_off != 0xFFFFFFFFu && p.tex_off + 48u <= gp_sz) {
                                dtree_write_tex_from_nrm_be(base + p.tex_off, vm_bone_nrm_be[bi]);
                            }
                        }
                    } else {
                        alignas(16) float out[12];
                        mtx_concat_f(vm_bones[bi], scale_m[p.scale_idx], out);
                        dtree_write_mtx_patch(base, gp_sz, p.pos_off, p.nrm_off, p.tex_off, out);
                    }
                } else {
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f);
                    for (uint16_t k = 0u; k < p.w_count; k++) {
                        const float* bm = vm_bones[pw[k].bone_idx];
                        const float w = pw[k].w;
                        a0 = vmlaq_n_f32(a0, vld1q_f32(bm + 0), w);
                        a1 = vmlaq_n_f32(a1, vld1q_f32(bm + 4), w);
                        a2 = vmlaq_n_f32(a2, vld1q_f32(bm + 8), w);
                    }
                    alignas(16) float acc[12];
                    vst1q_f32(acc + 0, a0); vst1q_f32(acc + 4, a1); vst1q_f32(acc + 8, a2);
                    if (p.scale_idx != 0xFFu) {
                        alignas(16) float out[12];
                        mtx_concat_f(acc, scale_m[p.scale_idx], out);
                        dtree_write_mtx_patch(base, gp_sz, p.pos_off, p.nrm_off, p.tex_off, out);
                    } else {
                        dtree_write_mtx_patch(base, gp_sz, p.pos_off, p.nrm_off, p.tex_off, acc);
                    }
                }
            }

            // Patch all rigid / single-bone XF matrix slots
            if (!e.rigid_patches.empty()) {
                const float k_eps = rd_f32(c->r[2] + (uint32_t)-28628);
                uint32_t last_rj = 0u;
                uint16_t last_bb = 0xFFFFu;
                alignas(16) float last_out[12];
                alignas(16) uint8_t last_pos_be[48];
                alignas(16) uint8_t last_nrm_be[36];
                bool last_nrm_ready = false;
                for (const auto& rp : e.rigid_patches) {
                    if (rp.jobj != last_rj || rp.bb_flags != last_bb) {
                        dtree_ensure_jobj_mtx_fast(c, rp.jobj);
                        alignas(16) float jm[12];
                        mtx_load_be(rp.jobj + 68u, jm);
                        if (__builtin_expect(rp.bb_flags == 0u, 1)) {
                            mtx_concat_f(vm, jm, last_out);
                        } else {
                            stree_compute_billboard_mtx(vm, jm, rp.bb_flags, k_eps, last_out);
                        }
                        vst1q_u8(last_pos_be + 0,  vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(last_out + 0))));
                        vst1q_u8(last_pos_be + 16, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(last_out + 4))));
                        vst1q_u8(last_pos_be + 32, vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(last_out + 8))));
                        last_nrm_ready = false;
                        last_rj = rp.jobj;
                        last_bb = rp.bb_flags;
                    }
                    if (__builtin_expect(rp.pos_off != 0xFFFFFFFFu && rp.pos_off + 48u <= gp_sz, 1)) {
                        memcpy(base + rp.pos_off, last_pos_be, 48u);
                    }
                    if (rp.nrm_off != 0xFFFFFFFFu || rp.tex_off != 0xFFFFFFFFu) {
                        if (!last_nrm_ready) {
                            dtree_compute_nrm_be(last_out, last_pos_be, last_nrm_be);
                            last_nrm_ready = true;
                        }
                        if (rp.nrm_off != 0xFFFFFFFFu && rp.nrm_off + 36u <= gp_sz) {
                            memcpy(base + rp.nrm_off, last_nrm_be, 36u);
                        }
                        if (rp.tex_off != 0xFFFFFFFFu && rp.tex_off + 48u <= gp_sz) {
                            dtree_write_tex_from_nrm_be(base + rp.tex_off, last_nrm_be);
                        }
                    }
                }
            }

            // Patch dynamic JOBJ_SPECULAR half-vectors directly into XF light loads
            for (const auto& sp : e.spec_patches) {
                dtree_write_spec_patch(c, base, gp_sz, vm, sp);
            }

            if (__builtin_expect(gp_dir_replay_bytes(base, gp_sz, e.chunk_ends.data(), (uint32_t)e.chunk_ends.size()), 1)) {
                stree_invalidate_shadows(c, g_dctx.gx);
                if (__builtin_expect((e.has_spec_mat | e.has_jobj_spec) != 0u, 0)) {
                    const int32_t nl = (int32_t)bswap32(g_dctx.nlights_be);
                    for (int32_t li = 0; li < nl && li < 8; li++) {
                        const uint32_t lo = ram_r32(0x8031D268u + (uint32_t)li * 4u);
                        if (lo != 0u) ram_w16(lo + 8u, (uint16_t)(ram_r16(lo + 8u) | 0x100u));
                    }
                    g_spec_epoch++;
                }
                if (cur_fr > e.last_rec_fr) e.mat_inv_streak = 0u;
                e.last_use_fr = cur_fr;
                if (__builtin_expect(jp_on(), 0)) {
                    g_jp.t_dtree_hit += sceKernelGetProcessTimeWide() - dt_t0;
                    g_jp.n_dtree_hit++;
                    g_jp.n_dtree_pobj += e.total_pobj;
                    g_jp.n_dtree_bytes += gp_sz;
                    g_jp.n_dtree_fb_nodes += (uint32_t)e.fallback_nodes.size();
                    g_jp.n_dtree_fb_subs += (uint32_t)e.fallback_subtrees.size();
                }
                const uint8_t prev_src = g_jp_slow_src;
                g_jp_slow_src = 3u;
                for (const auto& fn : e.fallback_nodes) {
                    g_dtree_dobj_mask = fn.dobj_mask;
                    do_hsd_jobj_disp_node(c, fn.jobj, vmtx, flags, rmode);
                }
                g_dtree_dobj_mask = ~0ULL;
                for (uint32_t fs : e.fallback_subtrees) {
                    do_hsd_jobj_disp_all(c, fs, vmtx, flags, rmode);
                }
                g_jp_slow_src = prev_src;
                return true;
            }
        }
        e.state = 0u;
        const bool is_xlu_pass = ((flags & 2u) != 0u);
        const uint32_t mat_win = is_xlu_pass ? 8u : 2u;
        if (mat_failed && cur_fr <= e.last_rec_fr + mat_win) {
            // Demote ONLY the offending dynamic-material DObj to per-DObj fallback (for opaque passes)
            // so all sibling DObjs on the same JObj and character stay cached!
            bool demoted_new = false;
            if (failed_mat_dobj != 0u && !is_xlu_pass && !dtree_is_dyndobj(failed_mat_dobj, cur_fr)) {
                dtree_mark_dyndobj(failed_mat_dobj, cur_fr);
                demoted_new = true;
            }
            const uint8_t lim = is_xlu_pass ? 2u : 4u;
            if (!demoted_new && ++e.mat_inv_streak >= lim) {
                e.mat_inv_streak = 0u;
                dtree_neg_put(h32, full_key, cur_fr);
                return false;
            }
        }
    } else {
        e.mat_inv_streak = 0u;
    }

    std::vector<DynNodeCheck> nodes;
    std::vector<DynDObjCheck> dobjs;
    std::vector<DynMatCheck>  mats;
    std::vector<DynNodeMask>  draw_nodes;
    std::vector<DynNodeMask>  fallback_nodes;
    std::vector<uint32_t>     fallback_subtrees;
    nodes.reserve(48);
    dobjs.reserve(32);
    mats.reserve(24);
    draw_nodes.reserve(24);
    uint32_t total_pobj = 0u;
    uint8_t  spec_mat = 0u;
    const bool walk_ok = dtree_walk(root_jobj, flags, rmode, sort_mode, cur_fr, nodes, dobjs, mats,
                                    draw_nodes, fallback_nodes, fallback_subtrees, total_pobj, spec_mat);
    if (!walk_ok || total_pobj < 1u) {
        if (jp_on()) {
            if (!walk_ok) g_jp.dt_rej_walk++;
            else g_jp.dt_rej_zero++;
        }
        dtree_neg_put(h32, full_key, cur_fr);
        return false;
    }

    e.full_key = full_key;
    e.root_parent = ram_r32(root_jobj + 12u);
    e.sort_mode = sort_mode;
    e.lmask_be = g_dctx.lmask_be; e.amask_be = g_dctx.amask_be;
    e.amblobj_be = g_dctx.amblobj_be; e.amb_col_be = g_dctx.amb_col_be; e.amb_fl_be = g_dctx.amb_fl_be;
    e.shadow_be = g_dctx.shadow_be; e.toon_be = g_dctx.toon_be;
    e.spec_lmask_be = g_dctx.spec_lmask_be;
    e.nlights_be = g_dctx.nlights_be;
    e.spec_lobj_hash = g_dctx.spec_lobj_hash;
    e.spec_lobj_meta_hash = g_dctx.spec_lobj_meta_hash;
    e.has_spec_light = (uint8_t)g_dctx.has_spec_light;
    e.has_spec_mat = (spec_mat & 1u) ? 1u : 0u;
    e.has_jobj_spec = (spec_mat & 2u) ? 1u : 0u;
    e.total_pobj = total_pobj;
    e.last_rec_fr = cur_fr;
    e.last_use_fr = cur_fr;
    e.nodes             = std::move(nodes);
    e.dobjs             = std::move(dobjs);
    e.mats              = std::move(mats);
    e.draw_nodes        = std::move(draw_nodes);
    e.fallback_nodes    = std::move(fallback_nodes);
    e.fallback_subtrees = std::move(fallback_subtrees);
    e.scale_nodes.clear();
    e.bones.clear();
    e.env_weights.clear();
    e.env_patches.clear();
    e.rigid_patches.clear();
    e.spec_patches.clear();

    stree_invalidate_shadows(c, g_dctx.gx);
    if ((spec_mat & 3u) != 0u) {
        const int32_t nl = (int32_t)bswap32(g_dctx.nlights_be);
        for (int32_t li = 0; li < nl && li < 8; li++) {
            const uint32_t lo = ram_r32(0x8031D268u + (uint32_t)li * 4u);
            if (lo != 0u) ram_w16(lo + 8u, (uint16_t)(ram_r16(lo + 8u) | 0x100u));
        }
        g_spec_epoch++;
    }
    if (!gp_dir_record_begin(&e.gp_bytes, &e.chunk_ends)) {
        if (jp_on()) g_jp.dt_rej_rec++;
        e.state = 0u; dtree_neg_put(h32, full_key, cur_fr);
        return false;
    }
    g_dtree_rec = &e;
    g_dtree_spec_jobj = 0u;
    for (const auto& dn : e.draw_nodes) {
        g_dtree_dobj_mask = dn.dobj_mask;
        do_hsd_jobj_disp_node(c, dn.jobj, vmtx, flags, rmode);
    }
    g_dtree_dobj_mask = ~0ULL;
    g_dtree_spec_jobj = 0u;
    g_dtree_rec = nullptr;
    const bool rec_ok = gp_dir_record_end();
    stree_invalidate_shadows(c, g_dctx.gx);
    if (rec_ok && e.gp_bytes.size() <= 262144u) {
        // Re-snapshot finalized node & TObj flags/texmtx after recording (clears TOBJ_MTX_DIRTY bit 31!)
        for (auto& nc : e.nodes) {
            nc.jf_clean_be = raw32(nc.jobj + 20u) & ~0x40000000u;
        }
        for (auto& mc : e.mats) {
            for (uint8_t t = 0u; t < mc.n_tobj; t++) {
                const uint8_t* const tp = g_mem + (mc.tobj[t] & 0x01FFFFFFu);
                mc.tflags_be[t] = raw32_p(tp + 76u);
                mc.tx_be[t]     = raw32_p(tp + 128u);
                mc.ty_be[t]     = raw32_p(tp + 144u);
            }
        }
        e.state = 1u;
        if (jp_on()) {
            g_jp.t_dtree_rec += sceKernelGetProcessTimeWide() - dt_t0;
            g_jp.n_dtree_rec++;
        }
    } else {
        if (jp_on()) g_jp.dt_rej_rec++;
        e.gp_bytes.clear(); e.chunk_ends.clear();
        e.nodes.clear(); e.dobjs.clear(); e.mats.clear();
        e.scale_nodes.clear(); e.bones.clear(); e.env_weights.clear();
        e.env_patches.clear(); e.rigid_patches.clear(); e.spec_patches.clear();
        e.state = 0u; dtree_neg_put(h32, full_key, cur_fr);
    }
    {
        const uint8_t prev_src = g_jp_slow_src;
        g_jp_slow_src = 3u;
        for (const auto& fn : e.fallback_nodes) {
            g_dtree_dobj_mask = fn.dobj_mask;
            do_hsd_jobj_disp_node(c, fn.jobj, vmtx, flags, rmode);
        }
        g_dtree_dobj_mask = ~0ULL;
        for (uint32_t fs : e.fallback_subtrees) {
            do_hsd_jobj_disp_all(c, fs, vmtx, flags, rmode);
        }
        g_jp_slow_src = prev_src;
    }
    if (e.state == 0u) {
        e.draw_nodes.clear(); e.fallback_nodes.clear(); e.fallback_subtrees.clear();
    }
    return true;
}
#endif

static void do_hsd_jobj_disp_all(CPU* c, uint32_t jobj, uint32_t vmtx, uint32_t flags, uint32_t rmode) {
    if (jobj == 0u) return;
    const uint32_t jf = ram_r32(jobj + 20u);
    if (__builtin_expect((jf & 0x1000u) != 0u, 0)) {
        if (jf & 0x10u) return;
        if ((jf & 0x800000u) == 0u && (jf & 0x40u) != 0u) {
            do_hsd_jobj_setup_matrix_fast(c, jobj);
        }
        const uint32_t child = ram_r32(jobj + 16u);
        if (child == 0u) return;
        const uint32_t cf = ram_r32(child + 20u);
        if ((cf & 0x800000u) == 0u && (cf & 0x40u) != 0u) {
            do_hsd_jobj_setup_matrix_fast(c, child);
        }
        c->r[1] -= 64u;
        const uint32_t inst_m = c->r[1] + 8u;
        c->r[3] = child + 68u;
        c->r[4] = inst_m;
        fn_800CBF34(c);
        c->r[3] = jobj + 68u;
        c->r[4] = inst_m;
        c->r[5] = inst_m;
        hle_PSMTXConcat(c);
#ifdef __vita__
        const bool prev_inst = g_stree_has_inst;
        alignas(16) float prev_inst_m[12];
        if (__builtin_expect(g_stree_rec != nullptr, 0)) {
            if (prev_inst) memcpy(prev_inst_m, g_stree_inst_world_le, 48u);
            mtx_load_be(inst_m, g_stree_inst_world_le);
            g_stree_has_inst = true;
        }
#endif
        uint32_t base_vm = vmtx;
        if (base_vm == 0u) {
            const uint32_t cobj = ram_r32(c->r[13] + (uint32_t)-21780);
            if (cobj != 0u) base_vm = cobj + 84u;
        }
        if (base_vm != 0u) {
            c->r[3] = base_vm;
            c->r[4] = inst_m;
            c->r[5] = inst_m;
            hle_PSMTXConcat(c);
        }
        do_hsd_jobj_disp_all(c, child, inst_m, flags, rmode);
#ifdef __vita__
        if (__builtin_expect(g_stree_rec != nullptr, 0)) {
            g_stree_has_inst = prev_inst;
            if (prev_inst) memcpy(g_stree_inst_world_le, prev_inst_m, 48u);
        }
#endif
        c->r[1] += 64u;
        return;
    }
    const uint32_t disp_mask = (flags << 18) & 0xFFFC0000u;
    if (jf & disp_mask) {
        do_hsd_jobj_disp_node(c, jobj, vmtx, flags, rmode);
    }
    const uint32_t hier_mask = (flags << 28) & 0xF0000000u;
    if ((ram_r32(jobj + 20u) & hier_mask) == 0u) return;
    for (uint32_t ch = ram_r32(jobj + 16u); ch != 0u; ch = ram_r32(ch + 8u)) {
        do_hsd_jobj_disp_all(c, ch, vmtx, flags, rmode);
    }
}

extern "C" void hle_HSD_JObjDispAll(CPU* c) {
#ifdef __vita__
    const uint32_t cur_f = gx_frames_submitted();
    if (__builtin_expect(!g_jp_active, 1)) {
        uint32_t req = g_jp_req_frames.load(std::memory_order_relaxed);
        if (__builtin_expect(req != 0u, 0)) {
            req = g_jp_req_frames.exchange(0u, std::memory_order_acq_rel);
            if (req != 0u) {
                memset(&g_jp, 0, sizeof(g_jp));
                for (uint32_t si = 0; si < kStaticTreeSlots; si++) g_stree[si].state = 0u;
                memset(g_stree_neg, 0, sizeof(StaticNegEntry) * kStaticNegSlots);
                for (uint32_t di = 0; di < kDynTreeSlots; di++) g_dtree[di].state = 0u;
                memset(g_dtree_neg, 0, sizeof(StaticNegEntry) * kDynNegSlots);
                memset(g_dtree_dyndobj, 0, sizeof(StaticMovEntry) * kStaticMovSlots);
                g_jp_start_frame = cur_f;
                g_jp_end_frame = cur_f + req;
                g_jp_active = true;
            }
        }
    } else if (__builtin_expect(cur_f >= g_jp_end_frame, 0)) {
        const uint32_t nf = (cur_f > g_jp_start_frame) ? (cur_f - g_jp_start_frame) : 1u;
        const double inv = 1.0 / (double)nf;
        fprintf(stderr,
                "=== [jobj-subprof] f%u..%u (%u frames) ===\n"
                "  total=%.2fms (calls=%.1f nodes=%.0f pobj=%.0f) stree=%.2fms dtree_hit=%.2fms dtree_rec=%.2fms\n"
                "  setup=%.2fms pmtx=%.2fms (skip=%.0f) mobj_hit=%.2fms (skip=%.0f rep=%.0f) mobj_miss=%.2fms (n=%.1f unc=%u ev=%u val=%u ovf=%u)\n"
                "  pobj_mtx=%.2fms pobj_vcd=%.2fms (arr_m=%.0f vcd_m=%.0f) pobj_dl=%.2fms (inline=%.0f) shape=%.2fms (n=%.1f)\n"
                "  stree=(hit=%.1f pobj=%.0f kb=%.1f rej=%u/%u/%u/%u/%u/%u inv=%u/%u/%u/%u/%u/%u/%u d=jf:%X,jc:%u,dc:%u,sp:%u,sh:%u,2t:%u,tm:%u,tv:%u,sm:%u,lm:%u)\n"
                "  dtree=(hit=%.1f pobj=%.0f kb=%.1f rec=%u inv=%u(m:%X)/%u/%u/%u/%u rej=%u/%u/%u/%u fb=%.1f/%.1f(m:%X))\n"
                "  slow_pobj=(ui=%.0f st_ds=%.0f dt_fb=%.0f dt_no=%.0f dt_nx=%.0f rec=%.0f oth=%.0f)\n",
                g_jp_start_frame, cur_f, nf,
                g_jp.t_total * 0.001 * inv, g_jp.n_calls * inv, g_jp.n_nodes * inv, g_jp.n_pobj * inv,
                g_jp.t_stree * 0.001 * inv, g_jp.t_dtree_hit * 0.001 * inv, g_jp.t_dtree_rec * 0.001 * inv,
                g_jp.t_setup * 0.001 * inv, g_jp.t_pmtx * 0.001 * inv, g_jp.n_pmtx_skip * inv,
                g_jp.t_mobj_hit * 0.001 * inv, g_jp.n_mobj_hit * inv, g_jp.n_mobj_replay * inv,
                g_jp.t_mobj_miss * 0.001 * inv, g_jp.n_mobj_miss * inv,
                g_jp.m_uncache, g_jp.m_evict, g_jp.m_val, g_jp.m_ovf,
                g_jp.t_pobj_mtx * 0.001 * inv, g_jp.t_pobj_vcd * 0.001 * inv,
                g_jp.n_arr_miss * inv, g_jp.n_vcd_miss * inv,
                g_jp.t_pobj_dl * 0.001 * inv, g_jp.n_dl_inline * inv,
                g_jp.t_shape * 0.001 * inv, g_jp.n_shape * inv,
                g_jp.n_stree_hit * inv, g_jp.n_stree_pobj * inv, (g_jp.n_stree_bytes * inv) / 1024.0,
                g_jp.st_rej_flag, g_jp.st_rej_anim, g_jp.st_rej_sort, g_jp.st_rej_mat, g_jp.st_rej_pobj, g_jp.st_rej_rec,
                g_jp.st_inv_hdr, g_jp.st_inv_col, g_jp.st_inv_par, g_jp.st_inv_nf, g_jp.st_inv_nm, g_jp.st_inv_ds, g_jp.st_inv_mat,
                g_jp.st_d_jf_or, g_jp.st_d_jcls, g_jp.st_d_dcls, g_jp.st_d_spec, g_jp.st_d_shad,
                g_jp.st_d_2tex, g_jp.st_d_tmtx, g_jp.st_d_tev, g_jp.st_d_small, g_jp.st_d_lim,
                g_jp.n_dtree_hit * inv, g_jp.n_dtree_pobj * inv, (g_jp.n_dtree_bytes * inv) / 1024.0,
                g_jp.n_dtree_rec, g_jp.dt_inv_hdr, g_jp.dt_inv_hdr_mask, g_jp.dt_inv_node, g_jp.dt_inv_dobj, g_jp.dt_inv_mat, g_jp.dt_inv_bone,
                g_jp.dt_rej_neg, g_jp.dt_rej_walk, g_jp.dt_rej_zero, g_jp.dt_rej_rec,
                g_jp.n_dtree_fb_nodes * inv, g_jp.n_dtree_fb_subs * inv, g_jp.dt_fb_mask,
                g_jp.slow_pobj[1] * inv, g_jp.slow_pobj[2] * inv, g_jp.slow_pobj[3] * inv,
                g_jp.slow_pobj[4] * inv, g_jp.slow_pobj[5] * inv, g_jp.slow_pobj[6] * inv, g_jp.slow_pobj[0] * inv);
        g_jp_active = false;
    }
    const bool jp_t = g_jp_active;
    const uint64_t jp_t0 = jp_t ? sceKernelGetProcessTimeWide() : 0u;
    const bool prev_in_disp = g_in_disp_all;
    g_in_disp_all = true;
    g_dctx.valid = false;
    ensure_dctx(c);
    g_disp_call_id++;
    if (g_disp_call_id == 0u) g_disp_call_id = 1u;
    const uint32_t a_jobj  = c->r[3];
    const uint32_t a_vmtx  = c->r[4];
    const uint32_t a_flags = c->r[5];
    const uint32_t a_rmode = c->r[6];
    if (prev_in_disp || (!stree_try_run(c, a_jobj, a_vmtx, a_flags, a_rmode) &&
                         !dtree_try_run(c, a_jobj, a_vmtx, a_flags, a_rmode))) {
        const uint8_t prev_src = g_jp_slow_src;
        if (prev_in_disp) g_jp_slow_src = 6u;
        else if (g_dctx.is_ui_cam) g_jp_slow_src = 1u;
        else g_jp_slow_src = (a_flags & 2u) ? 5u : 4u;
        do_hsd_jobj_disp_all(c, a_jobj, a_vmtx, a_flags, a_rmode);
        g_jp_slow_src = prev_src;
    }
    g_in_disp_all = prev_in_disp;
    g_dctx.valid = false;
    if (jp_t) { g_jp.t_total += sceKernelGetProcessTimeWide() - jp_t0; g_jp.n_calls++; }
#else
    do_hsd_jobj_disp_all(c, c->r[3], c->r[4], c->r[5], c->r[6]);
#endif
}

extern "C" void hle_HSD_MtxSRT(CPU* c) {
    do_hsd_mtx_srt(c, c->r[3], c->r[4], c->r[5], c->r[6], c->r[7]);
}

// ---------------------------------------------------------------------------
// HAL sysdolphin (HSD) Animation & Spline HLE
// ---------------------------------------------------------------------------

static inline void wr_f32(uint32_t addr, float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    ram_w32(addr, u);
}

static inline float spl_get_hermite(float inv, float t, float p0, float p1, float d0, float d1) {
    const float t2 = t * t;
    const float inv2 = inv * inv;
    const float t3_inv2 = t2 * t * inv2;
    const float t2_inv = t2 * inv;
    const float u3_2 = 2.0f * t3_inv2 * inv;
    const float u2_3 = 3.0f * t2 * inv2;
    const float c_d1 = t3_inv2 - t2_inv;
    const float c_d0 = t + (c_d1 - t2_inv);
    const float c_p1 = u2_3 - u3_2;
    const float c_p0 = 1.0f + (u3_2 - u2_3);
    return p1 * c_p1 + p0 * c_p0 + d0 * c_d0 + d1 * c_d1;
}

extern "C" void hle_splGetHelmite(CPU* c) {
    c->f[1].d = (double)spl_get_hermite((float)c->f[1].d, (float)c->f[2].d,
                                        (float)c->f[3].d, (float)c->f[4].d,
                                        (float)c->f[5].d, (float)c->f[6].d);
}

static inline float fobj_parse_float(uint32_t& ad, uint8_t frac) {
    const uint8_t* p = g_mem + (ad & 0x01FFFFFFu);
    if (frac == 0u) {
        const uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        ad += 4u;
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    const float denom = (float)(1u << (frac & 0x1Fu));
    float numer;
    switch (frac & 0xE0u) {
    case 0x20u: numer = (float)(int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8)); ad += 2u; break;
    case 0x40u: numer = (float)(uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8)); ad += 2u; break;
    case 0x60u: numer = (float)(int8_t)p[0]; ad += 1u; break;
    case 0x80u: numer = (float)p[0]; ad += 1u; break;
    default: return 0.0f;
    }
    return numer / denom;
}

static inline uint32_t fobj_parse_wait(uint32_t& ad) {
    uint32_t wait = 0u, shift = 0u;
    uint8_t d;
    do {
        d = g_mem[ad & 0x01FFFFFFu];
        ad++;
        wait |= (uint32_t)(d & 0x7Fu) << shift;
        shift += 7u;
    } while (d & 0x80u);
    return wait;
}

static inline uint32_t do_fobj_load_data(uint32_t fobj) {
    uint32_t ad = ram_r32(fobj + 4u);
    const uint32_t head = ram_r32(fobj + 8u);
    const uint32_t len  = ram_r32(fobj + 12u);
    if ((ad - head) >= len) return 6u;

    uint8_t op = ram_r8(fobj + 17u);
    ram_w8(fobj + 18u, op); // op_intrp = op
    uint16_t nb = ram_r16(fobj + 22u);
    if (nb == 0u) {
        const uint8_t d0 = g_mem[ad & 0x01FFFFFFu];
        ad++;
        op = d0 & 0xFu;
        ram_w8(fobj + 17u, op);
        uint32_t cnt = ((d0 >> 4) & 7u) + 1u;
        if (d0 & 0x80u) {
            uint32_t shift = 3u;
            uint8_t d;
            do {
                d = g_mem[ad & 0x01FFFFFFu];
                ad++;
                cnt += (uint32_t)(d & 0x7Fu) << shift;
                shift += 7u;
            } while (d & 0x80u);
        }
        nb = (uint16_t)cnt;
    }
    ram_w16(fobj + 22u, (uint16_t)(nb - 1u));

    uint8_t flags = ram_r8(fobj + 16u);
    const uint32_t st = flags & 0xFu;
    const uint32_t next_st = (st == 1u) ? 3u : 4u;
    const uint8_t op_intrp = ram_r8(fobj + 18u);

    switch (op) {
    case 1u: // CON
    case 2u: // LIN
        ram_w32(fobj + 32u, ram_r32(fobj + 36u)); // p0 = p1
        wr_f32(fobj + 36u, fobj_parse_float(ad, ram_r8(fobj + 20u)));
        ram_w32(fobj + 4u, ad);
        if (op_intrp != 5u) {
            ram_w32(fobj + 40u, ram_r32(fobj + 44u)); // d0 = d1
            ram_w32(fobj + 44u, 0u);                  // d1 = 0.0f
        }
        ram_w8(fobj + 16u, (uint8_t)((flags & 0xF0u) | next_st));
        return next_st;
    case 3u: // SPL0
        ram_w32(fobj + 32u, ram_r32(fobj + 36u));
        ram_w32(fobj + 40u, ram_r32(fobj + 44u));
        wr_f32(fobj + 36u, fobj_parse_float(ad, ram_r8(fobj + 20u)));
        ram_w32(fobj + 4u, ad);
        ram_w32(fobj + 44u, 0u);
        ram_w8(fobj + 16u, (uint8_t)((flags & 0xF0u) | next_st));
        return next_st;
    case 4u: // SPL
        ram_w32(fobj + 32u, ram_r32(fobj + 36u));
        wr_f32(fobj + 36u, fobj_parse_float(ad, ram_r8(fobj + 20u)));
        ram_w32(fobj + 40u, ram_r32(fobj + 44u));
        wr_f32(fobj + 44u, fobj_parse_float(ad, ram_r8(fobj + 21u)));
        ram_w32(fobj + 4u, ad);
        ram_w8(fobj + 16u, (uint8_t)((flags & 0xF0u) | next_st));
        return next_st;
    case 5u: // SLP
        ram_w32(fobj + 40u, ram_r32(fobj + 44u));
        wr_f32(fobj + 44u, fobj_parse_float(ad, ram_r8(fobj + 21u)));
        ram_w32(fobj + 4u, ad);
        return st;
    case 6u: // KEY
        if (flags & 0x40u) {
            ram_w8(fobj + 18u, op);
            flags = (uint8_t)((flags & ~0x40u) | 0x80u);
            ram_w32(fobj + 32u, ram_r32(fobj + 36u));
        }
        wr_f32(fobj + 36u, fobj_parse_float(ad, ram_r8(fobj + 20u)));
        ram_w32(fobj + 4u, ad);
        flags |= 0x40u;
        ram_w8(fobj + 16u, (uint8_t)((flags & 0xF0u) | next_st));
        return next_st;
    default:
        ram_w32(fobj + 4u, ad);
        return 0u;
    }
}

static const float* get_inv_u16_lut() {
    static float lut[512];
    static bool inited = false;
    if (__builtin_expect(!inited, 0)) {
        lut[0] = 0.0f;
        for (int i = 1; i < 512; i++) lut[i] = 1.0f / (float)i;
        inited = true;
    }
    return lut;
}

static inline float inv_u16_fast(uint16_t ft) {
    if (__builtin_expect(ft < 512u, 1)) return get_inv_u16_lut()[ft];
    return 1.0f / (float)ft;
}

static inline void do_fobj_update_anim(CPU* c, uint32_t fobj, uint32_t obj, uint32_t obj_update, bool* defer_jobj_dirty,
                                       float tm_in = -1.0f, uint16_t ft_in = 0xFFFFu) {
    if (obj_update == 0u) return;
    uint8_t* const fp = g_mem + (fobj & 0x01FFFFFFu);
    const uint8_t op = fp[18u];
    const uint8_t obj_type = fp[19u];
    if (__builtin_expect(op == 1u && obj_update == 0x800F9F94u && obj != 0u, 0)) {
        const float tm = (tm_in >= 0.0f) ? tm_in : rd_f32(fobj + 28u);
        const float ft = (ft_in != 0xFFFFu) ? (float)ft_in : (float)ram_r16(fobj + 26u);
        const uint32_t val_be = (tm >= ft) ? raw32_p(fp + 36u) : raw32_p(fp + 32u);
        uint8_t* const jp = g_mem + (obj & 0x01FFFFFFu);
        const uint32_t jf = bswap32(raw32_p(jp + 20u));
        uint32_t field_off = 0u;
        switch (obj_type) {
        case 1u: if ((jf & 0x220000u) == 0u) field_off = 0x1Cu; break;
        case 2u: if ((jf & 0x020000u) == 0u) field_off = 0x20u; break;
        case 3u: if ((jf & 0x020000u) == 0u) field_off = 0x24u; break;
        case 5u: field_off = 0x38u; break;
        case 6u: field_off = 0x3Cu; break;
        case 7u: field_off = 0x40u; break;
        case 8u: field_off = 0x2Cu; break;
        case 9u: field_off = 0x30u; break;
        case 10u: field_off = 0x34u; break;
        default: break;
        }
        if (field_off != 0u) {
            if (__builtin_expect(raw32_p(jp + field_off) == val_be, 1)) return;
            memcpy(jp + field_off, &val_be, 4u);
            if ((jf & 0x02000000u) == 0u && !((jf & 0x800000u) == 0u && (jf & 0x40u) != 0u)) {
                if (defer_jobj_dirty != nullptr) *defer_jobj_dirty = true;
                else do_hsd_jobj_set_mtx_dirty_sub(obj);
            }
            return;
        }
    }
    float val = 0.0f;
    switch (op) {
    case 6u: { // KEY
        const uint8_t fl = fp[16u];
        if ((fl & 0x80u) == 0u) return;
        val = rd_f32(fobj + 32u);
        fp[16u] = (uint8_t)(fl & 0x7Fu);
        break;
    }
    case 1u: { // CON
        const float tm = (tm_in >= 0.0f) ? tm_in : rd_f32(fobj + 28u);
        const float ft = (ft_in != 0xFFFFu) ? (float)ft_in : (float)ram_r16(fobj + 26u);
        val = (tm >= ft) ? rd_f32(fobj + 36u) : rd_f32(fobj + 32u);
        break;
    }
    case 2u: { // LIN
        const uint8_t fl = fp[16u];
        if (fl & 0x20u) {
            fp[16u] = (uint8_t)(fl & ~0x20u);
            const uint16_t ft = (ft_in != 0xFFFFu) ? ft_in : ram_r16(fobj + 26u);
            if (ft != 0u) {
                wr_f32(fobj + 40u, (rd_f32(fobj + 36u) - rd_f32(fobj + 32u)) * inv_u16_fast(ft));
            } else {
                ram_w32(fobj + 40u, 0u);
                ram_w32(fobj + 32u, ram_r32(fobj + 36u));
            }
        }
        const float tm = (tm_in >= 0.0f) ? tm_in : rd_f32(fobj + 28u);
        val = rd_f32(fobj + 40u) * tm + rd_f32(fobj + 32u);
        break;
    }
    case 3u: // SPL0
    case 4u: // SPL
    case 5u: { // SLP
        const uint16_t ft = (ft_in != 0xFFFFu) ? ft_in : ram_r16(fobj + 26u);
        if (ft != 0u) {
            const float tm = (tm_in >= 0.0f) ? tm_in : rd_f32(fobj + 28u);
            val = spl_get_hermite(inv_u16_fast(ft), tm,
                                  rd_f32(fobj + 32u), rd_f32(fobj + 36u),
                                  rd_f32(fobj + 40u), rd_f32(fobj + 44u));
        } else {
            val = rd_f32(fobj + 36u);
        }
        break;
    }
    default:
        break;
    }
    if (__builtin_expect(obj_update == 0x800F9F94u && obj != 0u, 1)) {
        const uint32_t jf = ram_r32(obj + 20u);
        uint32_t field_off = 0u;
        switch (obj_type) {
        case 1u: if ((jf & 0x220000u) == 0u) field_off = 0x1Cu; break;
        case 2u: if ((jf & 0x020000u) == 0u) field_off = 0x20u; break;
        case 3u: if ((jf & 0x020000u) == 0u) field_off = 0x24u; break;
        case 5u: field_off = 0x38u; break;
        case 6u: field_off = 0x3Cu; break;
        case 7u: field_off = 0x40u; break;
        case 8u: field_off = 0x2Cu; break;
        case 9u: field_off = 0x30u; break;
        case 10u: field_off = 0x34u; break;
        default: break;
        }
        if (field_off != 0u) {
            uint32_t new_u;
            memcpy(&new_u, &val, 4);
            if (__builtin_expect(ram_r32(obj + field_off) == new_u, 0)) {
                return;
            }
            ram_w32(obj + field_off, new_u);
            if ((jf & 0x02000000u) == 0u && !((jf & 0x800000u) == 0u && (jf & 0x40u) != 0u)) {
                if (defer_jobj_dirty != nullptr) {
                    *defer_jobj_dirty = true;
                } else {
                    do_hsd_jobj_set_mtx_dirty_sub(obj);
                }
            }
            return;
        }
    } else if (obj_update == 0x800F611Cu && obj != 0u) { // PObjUpdateFunc (shape/blendshape morphs)
        if ((ram_r16(obj + 12u) & 0x3000u) == 0x1000u) {
            const uint32_t sp = ram_r32(obj + 20u);
            if ((ram_r16(sp) & 2u) == 0u) {
                wr_f32(sp + 28u, val);
            } else {
                wr_f32(ram_r32(sp + 28u) + ((uint32_t)obj_type << 2) - 8u, val);
            }
        }
        return;
    } else if (obj_update == 0x800EB114u && obj != 0u) { // MObjUpdateFunc
        auto clamp01 = [](float x) -> float { return x <= 0.0f ? 0.0f : (x >= 1.0f ? 1.0f : x); };
        auto clamp_u8 = [&](float x) -> uint8_t { return (uint8_t)(int32_t)(clamp01(x) * 255.0f); };
        switch (obj_type) {
        case 0u: return;
        case 1u: case 2u: case 3u: {
            const uint32_t mat = ram_r32(obj + 12u);
            if (mat != 0u) ram_w8(mat + (uint32_t)(obj_type - 1u), clamp_u8(val));
            return;
        }
        case 4u: case 5u: case 6u: {
            const uint32_t mat = ram_r32(obj + 12u);
            if (mat != 0u) ram_w8(mat + (uint32_t)obj_type, clamp_u8(val));
            return;
        }
        case 7u: case 8u: case 9u: {
            const uint32_t mat = ram_r32(obj + 12u);
            if (mat != 0u) ram_w8(mat + (uint32_t)(obj_type + 1u), clamp_u8(val));
            return;
        }
        case 10u: {
            const uint32_t mat = ram_r32(obj + 12u);
            if (mat != 0u) wr_f32(mat + 12u, clamp01(1.0f - val));
            return;
        }
        case 11u: case 12u: case 13u: {
            const uint32_t pe = ram_r32(obj + 16u);
            if (pe != 0u) ram_w8(pe + (uint32_t)(obj_type - 10u), clamp_u8(val));
            return;
        }
        default: return;
        }
    } else if (obj_update == 0x800E6BC4u && obj != 0u) { // TObjUpdateFunc
        auto clamp01 = [](float x) -> float { return x <= 0.0f ? 0.0f : (x >= 1.0f ? 1.0f : x); };
        auto clamp_u8 = [&](float x) -> uint8_t { return (uint8_t)(int32_t)(clamp01(x) * 255.0f); };
        switch (obj_type) {
        case 0u: return;
        case 1u: {
            const uint32_t imlist = ram_r32(obj + 104u);
            if (imlist != 0u) {
                const uint32_t img = ram_r32(imlist + ((uint32_t)(int32_t)val << 2));
                if (img != 0u) ram_w32(obj + 88u, img);
                return;
            }
            break; // fall back to assert path if null
        }
        case 2u: case 3u: case 4u: case 5u: case 6u: case 7u: case 8u: {
            static constexpr uint8_t kTObjOff[7] = { 52u, 56u, 40u, 44u, 24u, 28u, 32u };
            const uint32_t off = kTObjOff[obj_type - 2u];
            uint32_t new_u;
            memcpy(&new_u, &val, 4);
            if (ram_r32(obj + off) != new_u) {
                ram_w32(obj + off, new_u);
                ram_w32(obj + 76u, ram_r32(obj + 76u) | 0x80000000u);
            }
            return;
        }
        case 9u: case 24u: wr_f32(obj + 80u, clamp01(val)); return;
        case 10u: if (ram_r32(obj + 108u) != 0u) ram_w8(obj + 112u, (uint8_t)(int32_t)val); return;
        case 11u: { const uint32_t lod = ram_r32(obj + 96u); if (lod != 0u) wr_f32(lod + 4u, val); return; }
        default:
            if (obj_type >= 12u && obj_type <= 23u) {
                const uint32_t tev = ram_r32(obj + 168u);
                if (tev != 0u) ram_w8(tev + 16u + (uint32_t)(obj_type - 12u), clamp_u8(val));
                return;
            }
            return;
        }
    }
    if (defer_jobj_dirty != nullptr && *defer_jobj_dirty) {
        *defer_jobj_dirty = false;
        do_hsd_jobj_set_mtx_dirty_sub(obj);
    }
    c->r[1] -= 16u;
    const uint32_t data_addr = c->r[1] + 8u;
    wr_f32(data_addr, val);
    c->r[3] = obj;
    c->r[4] = obj_type;
    c->r[5] = data_addr;
    call_indirect(c, obj_update);
    c->r[1] += 16u;
}

static inline void do_hsd_fobj_interpret_anim(CPU* c, uint32_t fobj, uint32_t obj, uint32_t obj_update, float rate,
                                              bool* defer_jobj_dirty = nullptr) {
    if (fobj == 0u) return;
    const uint8_t* const fp = g_mem + (fobj & 0x01FFFFFFu);
    uint8_t fl_byte = fp[16u];
    uint32_t state = fl_byte & 0xFu;
    if (state == 0u) return;
    float tm = rd_f32(fobj + 28u) + rate;
    wr_f32(fobj + 28u, tm);
    if (tm < 0.0f) return;

    // Hot path (~90%+ of calls): FOBJ_WAIT (5) with cur_t < ft — stays in state 5 with zero flag writes!
    if (__builtin_expect(state == 5u, 1)) {
        const uint16_t ft_u16 = ram_r16(fobj + 26u);
        const float ft = (float)ft_u16;
        if (__builtin_expect(tm < ft, 1)) {
            do_fobj_update_anim(c, fobj, obj, obj_update, defer_jobj_dirty, tm, ft_u16);
            return;
        }
        wr_f32(fobj + 28u, tm - ft);
        ram_w8(fobj + 16u, (uint8_t)((fl_byte & 0xF0u) | 3u));
        state = 3u;
        float dtime = ft;
        for (;;) {
            switch (state) {
            case 4u: {
                const float ft2 = (float)ram_r16(fobj + 26u);
                const float cur_t = rd_f32(fobj + 28u);
                if (ft2 <= cur_t) {
                    dtime = ft2;
                    wr_f32(fobj + 28u, cur_t - ft2);
                    state = 3u;
                    ram_w8(fobj + 16u, (uint8_t)((ram_r8(fobj + 16u) & 0xF0u) | 3u));
                    continue;
                }
                do_fobj_update_anim(c, fobj, obj, obj_update, defer_jobj_dirty);
                ram_w8(fobj + 16u, (uint8_t)((ram_r8(fobj + 16u) & 0xF0u) | 5u));
                return;
            }
            case 3u: {
                if (ram_r8(fobj + 16u) & 0x80u) {
                    do_fobj_update_anim(c, fobj, obj, obj_update, defer_jobj_dirty);
                }
                uint32_t ad = ram_r32(fobj + 4u);
                if ((ad - ram_r32(fobj + 8u)) >= ram_r32(fobj + 12u)) {
                    state = 6u;
                } else {
                    const uint32_t wait = fobj_parse_wait(ad);
                    ram_w32(fobj + 4u, ad);
                    ram_w16(fobj + 26u, (uint16_t)wait);
                    ram_w8(fobj + 16u, (uint8_t)(((ram_r8(fobj + 16u) | 0x20u) & 0xF0u) | 2u));
                    state = 2u;
                }
                continue;
            }
            case 1u:
            case 2u:
                state = do_fobj_load_data(fobj);
                continue;
            case 6u: {
                wr_f32(fobj + 28u, rd_f32(fobj + 28u) + dtime);
                uint8_t fl = ram_r8(fobj + 16u);
                if (fl & 0x40u) {
                    ram_w8(fobj + 18u, ram_r8(fobj + 17u));
                    ram_w8(fobj + 16u, (uint8_t)((fl & ~0x40u) | 0x80u));
                    ram_w32(fobj + 32u, ram_r32(fobj + 36u));
                }
                do_fobj_update_anim(c, fobj, obj, obj_update, defer_jobj_dirty);
                return;
            }
            default:
                return;
            }
        }
    }

    float dtime = 0.0f;
    for (;;) {
        switch (state) {
        case 4u: { // FOBJ_UPDATE
            const float ft = (float)ram_r16(fobj + 26u);
            const float cur_t = rd_f32(fobj + 28u);
            if (ft <= cur_t) {
                dtime = ft;
                wr_f32(fobj + 28u, cur_t - ft);
                state = 3u;
                ram_w8(fobj + 16u, (uint8_t)((ram_r8(fobj + 16u) & 0xF0u) | 3u));
                continue;
            }
            do_fobj_update_anim(c, fobj, obj, obj_update, defer_jobj_dirty);
            ram_w8(fobj + 16u, (uint8_t)((ram_r8(fobj + 16u) & 0xF0u) | 5u));
            return;
        }
        case 3u: { // FOBJ_LOAD_WAIT
            if (ram_r8(fobj + 16u) & 0x80u) {
                do_fobj_update_anim(c, fobj, obj, obj_update, defer_jobj_dirty);
            }
            uint32_t ad = ram_r32(fobj + 4u);
            if ((ad - ram_r32(fobj + 8u)) >= ram_r32(fobj + 12u)) {
                state = 6u;
            } else {
                const uint32_t wait = fobj_parse_wait(ad);
                ram_w32(fobj + 4u, ad);
                ram_w16(fobj + 26u, (uint16_t)wait);
                ram_w8(fobj + 16u, (uint8_t)(((ram_r8(fobj + 16u) | 0x20u) & 0xF0u) | 2u));
                state = 2u;
            }
            continue;
        }
        case 1u: // FOBJ_LOAD_DATA0
        case 2u: // FOBJ_LOAD_DATA
            state = do_fobj_load_data(fobj);
            continue;
        case 6u: { // FOBJ_STOP
            wr_f32(fobj + 28u, rd_f32(fobj + 28u) + dtime);
            uint8_t fl = ram_r8(fobj + 16u);
            if (fl & 0x40u) {
                ram_w8(fobj + 18u, ram_r8(fobj + 17u));
                ram_w8(fobj + 16u, (uint8_t)((fl & ~0x40u) | 0x80u));
                ram_w32(fobj + 32u, ram_r32(fobj + 36u));
            }
            do_fobj_update_anim(c, fobj, obj, obj_update, defer_jobj_dirty);
            return;
        }
        default:
            return;
        }
    }
}

extern "C" void hle_HSD_FObjInterpretAnim(CPU* c) {
    do_hsd_fobj_interpret_anim(c, c->r[3], c->r[4], c->r[5], (float)c->f[1].d, nullptr);
}

static inline void do_hsd_fobj_interpret_anim_all(CPU* c, uint32_t fobj, uint32_t obj, uint32_t obj_update, float rate) {
    bool jobj_dirty = false;
    bool* dp = (obj_update == 0x800F9F94u && obj != 0u) ? &jobj_dirty : nullptr;
    for (; fobj != 0u; fobj = ram_r32(fobj)) {
        do_hsd_fobj_interpret_anim(c, fobj, obj, obj_update, rate, dp);
    }
    if (jobj_dirty) {
        do_hsd_jobj_set_mtx_dirty_sub(obj);
    }
}

extern "C" void hle_HSD_FObjInterpretAnimAll(CPU* c) {
    do_hsd_fobj_interpret_anim_all(c, c->r[3], c->r[4], c->r[5], (float)c->f[1].d);
}

static inline void do_hsd_aobj_interpret_anim(CPU* c, uint32_t aobj, uint32_t obj, uint32_t obj_update) {
    if (aobj == 0u) return;
    uint32_t flags = ram_r32(aobj);
    if (flags & 0x40000000u) return;

    float rate;
    float curr_frame = rd_f32(aobj + 4u);
    if (__builtin_expect((flags & 0x08000000u) != 0u, 0)) {
        flags &= ~0x08000000u;
        ram_w32(aobj, flags);
        rate = 0.0f;
    } else {
        rate = rd_f32(aobj + 16u);
        curr_frame += rate;
        wr_f32(aobj + 4u, curr_frame);
    }

    const float end_frame = rd_f32(aobj + 12u);
    const uint32_t fobj = ram_r32(aobj + 20u);
    if (__builtin_expect((flags & 0x20000000u) != 0u && end_frame <= curr_frame, 0)) {
        const float rewind_frame = rd_f32(aobj + 8u);
        if (rewind_frame < end_frame) {
            c->r[3] = fobj;
            c->r[4] = obj;
            c->r[5] = obj_update;
            c->f[1].d = (double)rate;
            fn_800F4448(c);
            curr_frame = (float)((double)rewind_frame + std::fmod((double)(curr_frame - rewind_frame), (double)(end_frame - rewind_frame)));
            wr_f32(aobj + 4u, curr_frame);
            c->r[3] = fobj;
            c->f[1].d = (double)curr_frame;
            fn_800F43A4(c);
        } else {
            curr_frame = end_frame;
            wr_f32(aobj + 4u, end_frame);
        }
        rate = 0.0f;
        flags = ram_r32(aobj) | 0x04000000u;
        ram_w32(aobj, flags);
    } else if (__builtin_expect((flags & 0x04000000u) != 0u, 0)) {
        flags &= ~0x04000000u;
        ram_w32(aobj, flags);
    }

    if (fobj != 0u) {
        do_hsd_fobj_interpret_anim_all(c, fobj, obj, (flags & 0x10000000u) ? 0u : obj_update, rate);
    }

    if (__builtin_expect((flags & 0x20000000u) == 0u && end_frame <= curr_frame, 0)) {
        c->r[3] = ram_r32(aobj + 20u);
        c->r[4] = obj;
        c->r[5] = obj_update;
        c->f[1].d = (double)rd_f32(aobj + 16u);
        fn_800F4448(c);
        flags = ram_r32(aobj) | 0x40000000u;
        ram_w32(aobj, flags);
    }

    const uint32_t r13 = c->r[13];
    if (__builtin_expect((flags & 0x40000000u) != 0u, 0)) {
        const uint32_t a = r13 + (uint32_t)-21824;
        ram_w32(a, ram_r32(a) + 1u);
    } else {
        const uint32_t a = r13 + (uint32_t)-21828;
        ram_w32(a, ram_r32(a) + 1u);
    }
}

extern "C" void hle_HSD_AObjInterpretAnim(CPU* c) {
    do_hsd_aobj_interpret_anim(c, c->r[3], c->r[4], c->r[5]);
}

static inline void do_hsd_tobj_anim_all(CPU* c, uint32_t tobj) {
    for (; tobj != 0u; tobj = ram_r32(tobj + 8u)) {
        const uint32_t aobj = ram_r32(tobj + 100u);
        if (aobj != 0u) {
            do_hsd_aobj_interpret_anim(c, aobj, tobj, ram_r32(ram_r32(tobj) + 72u));
        }
    }
}

extern "C" void hle_HSD_TObjAnimAll(CPU* c) {
    do_hsd_tobj_anim_all(c, c->r[3]);
}

static inline void do_hsd_pobj_anim_all(CPU* c, uint32_t pobj) {
    for (; pobj != 0u; pobj = ram_r32(pobj + 4u)) {
        const uint32_t aobj = ram_r32(pobj + 24u);
        if (aobj != 0u) {
            do_hsd_aobj_interpret_anim(c, aobj, pobj, ram_r32(ram_r32(pobj) + 72u));
        }
    }
}

extern "C" void hle_HSD_PObjAnimAll(CPU* c) {
    do_hsd_pobj_anim_all(c, c->r[3]);
}

static inline void do_hsd_mobj_anim(CPU* c, uint32_t mobj) {
    if (mobj == 0u) return;
    const uint32_t aobj = ram_r32(mobj + 20u);
    if (aobj != 0u) {
        do_hsd_aobj_interpret_anim(c, aobj, mobj, ram_r32(ram_r32(mobj) + 76u));
    }
    const uint32_t tobj = ram_r32(mobj + 8u);
    if (tobj != 0u) do_hsd_tobj_anim_all(c, tobj);
}

extern "C" void hle_HSD_MObjAnim(CPU* c) {
    do_hsd_mobj_anim(c, c->r[3]);
}

static inline bool do_hsd_dobj_anim_all_track(CPU* c, uint32_t d) {
    bool any = false;
    for (; d != 0u; d = ram_r32(d + 4u)) {
        const uint8_t* const dp = g_mem + (d & 0x01FFFFFFu);
        const uint32_t aobj_be = raw32_p(dp + 16u);
        if (__builtin_expect(aobj_be != 0u, 0)) {
            const uint32_t aobj = bswap32(aobj_be);
            if ((ram_r32(aobj) & 0x40000000u) == 0u) {
                any = true;
                do_hsd_aobj_interpret_anim(c, aobj, d, ram_r32(bswap32(raw32_p(dp)) + 68u));
            }
        }
        const uint32_t pobj_be = raw32_p(dp + 12u);
        if (pobj_be != 0u) {
            for (uint32_t pobj = bswap32(pobj_be); pobj != 0u; pobj = ram_r32(pobj + 4u)) {
                const uint8_t* const pp = g_mem + (pobj & 0x01FFFFFFu);
                const uint32_t pa_be = raw32_p(pp + 24u);
                if (__builtin_expect(pa_be != 0u, 0)) {
                    const uint32_t pa = bswap32(pa_be);
                    if ((ram_r32(pa) & 0x40000000u) == 0u) {
                        any = true;
                        do_hsd_aobj_interpret_anim(c, pa, pobj, ram_r32(bswap32(raw32_p(pp)) + 72u));
                    }
                }
            }
        }
        const uint32_t mobj_be = raw32_p(dp + 8u);
        if (mobj_be != 0u) {
            const uint32_t mobj = bswap32(mobj_be);
            const uint8_t* const mp = g_mem + (mobj & 0x01FFFFFFu);
            const uint32_t ma_be = raw32_p(mp + 20u);
            if (__builtin_expect(ma_be != 0u, 0)) {
                const uint32_t ma = bswap32(ma_be);
                if ((ram_r32(ma) & 0x40000000u) == 0u) {
                    any = true;
                    do_hsd_aobj_interpret_anim(c, ma, mobj, ram_r32(bswap32(raw32_p(mp)) + 76u));
                }
            }
            const uint32_t tobj0_be = raw32_p(mp + 8u);
            if (tobj0_be != 0u) {
                for (uint32_t tobj = bswap32(tobj0_be); tobj != 0u; tobj = ram_r32(tobj + 8u)) {
                    const uint8_t* const tp = g_mem + (tobj & 0x01FFFFFFu);
                    const uint32_t ta_be = raw32_p(tp + 100u);
                    if (__builtin_expect(ta_be != 0u, 0)) {
                        const uint32_t ta = bswap32(ta_be);
                        if ((ram_r32(ta) & 0x40000000u) == 0u) {
                            any = true;
                            do_hsd_aobj_interpret_anim(c, ta, tobj, ram_r32(bswap32(raw32_p(tp)) + 72u));
                        }
                    }
                }
            }
        }
    }
    return any;
}

static inline void do_hsd_dobj_anim_all(CPU* c, uint32_t d) {
    (void)do_hsd_dobj_anim_all_track(c, d);
}

extern "C" void hle_HSD_DObjAnimAll(CPU* c) {
    do_hsd_dobj_anim_all(c, c->r[3]);
}

static inline uint32_t do_hsd_jobj_anim_fast(CPU* c, uint32_t jobj, uint32_t pf, uint32_t cur_frame, bool* out_static = nullptr) {
    uint8_t* const jp = g_mem + (jobj & 0x01FFFFFFu);
    uint32_t f = bswap32(raw32_p(jp + 20u));
    const uint32_t robj_be = raw32_p(jp + 128u);
    if (!((f & 0x800000u) == 0u && (f & 0x40u) != 0u)) {
        if (f & 0x800000u) {
            if ((f & 0x1000000u) == 0u && (pf & 0x800000u) == 0u && (pf & 0x40u) != 0u) {
                f |= 0x40u;
                ram_w32(jobj + 20u, f);
            }
        } else {
            if ((pf & 0x40u) != 0u || (f & 0x600000u) != 0u || robj_be != 0u) {
                f |= 0x40u;
                ram_w32(jobj + 20u, f);
            }
        }
    }
    bool is_static = ((f & 0x600040u) == 0u) && (robj_be == 0u);
    const uint32_t aobj_be = raw32_p(jp + 124u);
    if (__builtin_expect(aobj_be != 0u, 0)) {
        const uint32_t aobj = bswap32(aobj_be);
        if ((ram_r32(aobj) & 0x40000000u) == 0u) {
            is_static = false;
            do_hsd_aobj_interpret_anim(c, aobj, jobj, ram_r32(bswap32(raw32_p(jp)) + 80u));
            f = bswap32(raw32_p(jp + 20u));
        }
    }
    if (__builtin_expect(robj_be != 0u, 0)) {
        is_static = false;
        c->r[3] = bswap32(robj_be);
        fn_80105CE0(c);
        f = bswap32(raw32_p(jp + 20u));
    }
    if ((f & 0x4020u) == 0u) {
        const uint32_t dobj_be = raw32_p(jp + 24u);
        if (dobj_be != 0u) {
            (void)cur_frame;
            if (do_hsd_dobj_anim_all_track(c, bswap32(dobj_be))) is_static = false;
        }
    }
    if (out_static) *out_static = is_static;
    return f;
}

extern "C" void hle_HSD_JObjAnim(CPU* c) {
    const uint32_t jobj = c->r[3];
    if (jobj == 0u) return;
    const uint32_t parent = ram_r32(jobj + 12u);
    const uint32_t pf = (parent != 0u) ? ram_r32(parent + 20u) : 0u;
    (void)do_hsd_jobj_anim_fast(c, jobj, pf, gx_frames_submitted());
}

static bool do_jobj_anim_all_rec(CPU* c, uint32_t jobj, uint32_t pf, uint32_t cur_frame, uint32_t& visited) {
#ifdef __vita__
    JAnimStaticEntry& se = g_janim_static[((jobj >> 5) * 2654435761u) >> 22];
    if (__builtin_expect((pf & 0x40u) == 0u && se.jobj == jobj &&
                         (cur_frame - se.last_val_frame) < 16u &&
                         ((((jobj >> 5) + cur_frame) & 15u) != 0u), 1)) {
        const uint32_t ra = ram_r32(jobj + 124u);
        if (ram_r32(jobj + 20u) == se.root_f &&
            ra == se.root_aobj && (ra == 0u || (ram_r32(ra) & 0x40000000u) != 0u) &&
            ram_r32(jobj + 128u) == 0u &&
            ram_r32(jobj + 16u) == se.root_child &&
            ram_r32(jobj + 24u) == se.root_dobj) {
            return true;
        }
    }
#endif
    const uint32_t v0 = visited;
    visited++;
    bool self_static = false;
    const uint32_t f = do_hsd_jobj_anim_fast(c, jobj, pf, cur_frame, &self_static);
    bool tree_static = self_static;
    if ((f & 0x1000u) == 0u) {
        for (uint32_t ch = ram_r32(jobj + 16u); ch != 0u; ch = ram_r32(ch + 8u)) {
            if (!do_jobj_anim_all_rec(c, ch, f, cur_frame, visited)) tree_static = false;
        }
    }
#ifdef __vita__
    const uint32_t sub_vis = visited - v0;
    const uint32_t dobj0 = ram_r32(jobj + 24u);
    if (tree_static && sub_vis >= 2u) {
        se.jobj = jobj;
        se.root_f = f;
        se.root_child = ram_r32(jobj + 16u);
        se.root_dobj = dobj0;
        se.root_aobj = ram_r32(jobj + 124u);
        se.last_val_frame = cur_frame;
    } else if (se.jobj == jobj) {
        se.jobj = 0u;
    }
#else
    (void)v0;
#endif
    return tree_static;
}

extern "C" void hle_JObjAnimAll(CPU* c) {
    const uint32_t jobj = c->r[3];
    if (jobj == 0u) return;
    const uint32_t parent = ram_r32(jobj + 12u);
    const uint32_t pf = (parent != 0u) ? ram_r32(parent + 20u) : 0u;
    const uint32_t cur_frame = gx_frames_submitted();
    uint32_t visited = 0u;
    (void)do_jobj_anim_all_rec(c, jobj, pf, cur_frame, visited);
}

#ifdef __vita__
static constexpr float kVitaWideAspect = 960.0f / 544.0f;
static constexpr float kVitaWideWx = (4.0f / 3.0f) / (960.0f / 544.0f);
std::atomic<float> g_vita_cursor_aspect{4.0f / 3.0f};

static inline bool is_main_3d_widescreen_cobj(uint32_t cobj) {
    if (cobj < 0x80000000u || cobj + 84u > 0x81800000u) return false;
    if (ram_r8(cobj + 80u) != 1u) return false; // perspective only
    const uint32_t ui_wrap = ram_r32(0x803504F4u);
    if (ui_wrap >= 0x80000000u && ui_wrap + 0x64u <= 0x81800000u) {
        if (cobj == ram_r32(ui_wrap + 0x60u)) return false; // keep 2D/UI/menu camera 4:3
    }
    const float vp_w = rd_f32(cobj + 16u) - rd_f32(cobj + 12u);
    // Require initialized full-screen viewport (>=580) so off-screen 448x336 TV EFB cameras
    // (or uninitialized vp_w==0 cameras during HSD_CObjSetPerspective) are never upgraded to 16:9.
    if (vp_w < 580.0f) return false;
    return true;
}
#endif

extern "C" void hle_HSD_CObjSetPerspective(CPU* c) {
    const uint32_t cobj = c->r[3];
    if (cobj == 0u) return;
    ram_w8(cobj + 80u, 1u);
    float fov = (float)c->f[1].d;
    float aspect = (float)c->f[2].d;
#ifdef __vita__
    if (is_main_3d_widescreen_cobj(cobj) && aspect >= 1.25f && aspect <= 1.40f) {
        aspect = kVitaWideAspect;
    }
#endif
    uint32_t uf, ua;
    memcpy(&uf, &fov, 4u);
    memcpy(&ua, &aspect, 4u);
    ram_w32(cobj + 64u, uf);
    ram_w32(cobj + 68u, ua);
}

extern "C" void hle_method_getAspect(CPU* c) {
    const uint32_t cobj = c->r[3];
    if (cobj == 0u || ram_r8(cobj + 80u) != 1u) {
        c->f[1].d = (double)rd_f32(c->r[2] + (uint32_t)-28888);
        return;
    }
    float aspect = rd_f32(cobj + 68u);
#ifdef __vita__
    if (is_main_3d_widescreen_cobj(cobj)) {
        if (aspect >= 1.25f && aspect <= 1.40f) {
            aspect = kVitaWideAspect;
            uint32_t ua;
            memcpy(&ua, &aspect, 4u);
            ram_w32(cobj + 68u, ua);
        }
    }
    // Only update touch cursor aspect from the actual cursor clamp/update callers
    // (fn_8001E6F0 @ 0x8001E76C and fn_8001EB5C @ 0x8001EBBC) so 4:3 HUD/UI draws
    // never overwrite the 16:9 3D scene cursor aspect mid-frame.
    if (c->lr == 0x8001E76Cu || c->lr == 0x8001EBBCu) {
        g_vita_cursor_aspect.store(aspect, std::memory_order_relaxed);
        // In fn_8001E6F0, the camera-pan border f30 = 3*aspect*(1 - mx*my/3) scales
        // multiplicatively with aspect, which puts default mx=1.25 right on the 4:3 edge (3.915)
        // in 16:9 rooms! Scale mx by kVitaWideWx in 16:9 so the pan margin keeps the same
        // physical screen-edge inset and the cursor freely crosses past the 4:3 border.
        if (c->lr == 0x8001E76Cu) {
            const uint32_t cur = ram_r32(0x803504F8u);
            if (cur >= 0x80000000u && cur + 0x44u <= 0x81800000u && c->r[30] == cur) {
                const float mx = rd_f32(cur + 32u);
                const float scaled_default = 1.25f * kVitaWideWx;
                if (aspect > 1.55f) {
                    if (mx >= 1.20f && mx <= 1.30f) {
                        uint32_t umx;
                        memcpy(&umx, &scaled_default, 4u);
                        ram_w32(cur + 32u, umx);
                    }
                } else if (fabsf(mx - scaled_default) < 0.01f) {
                    const float def_mx = 1.25f;
                    uint32_t umx;
                    memcpy(&umx, &def_mx, 4u);
                    ram_w32(cur + 32u, umx);
                }
            }
        }
    }
#endif
    c->f[1].d = (double)aspect;
}

// Native C++ HLE for Smeargle Paint (Nurie) 3x3 Sobel outline generator (fn_8000A424).
// Bit-exact match to the original PPC loop (RGB565 4x4 tiled src -> I4 8x8 tiled dst),
// cutting Smeargle Paint's "Starting Smeargle Paint" load stall from ~3.5 s to ~15 ms.
extern "C" void hle_fn_8000A424(CPU* c) {
    const int32_t src_w = (int32_t)c->r[4];
    const int32_t src_h = (int32_t)c->r[5];
    const int32_t dst_w = (int32_t)c->r[6];
    const int32_t dst_h = (int32_t)c->r[7];
    const uint32_t src_addr = c->r[8];
    const uint32_t dst_addr = c->r[9];
    if (src_w <= 0 || src_h <= 0 || dst_w <= 2 || dst_h <= 2 ||
        (src_addr & 0xFE000000u) != 0x80000000u ||
        (dst_addr & 0xFE000000u) != 0x80000000u) {
        return;
    }

    int32_t kx[9], ky[9];
    for (int i = 0; i < 9; i++) {
        kx[i] = (int32_t)ram_r32(0x8015E9B0u + (uint32_t)i * 4u);
        ky[i] = (int32_t)ram_r32(0x8015E9D4u + (uint32_t)i * 4u);
    }
    const uint32_t scale_ea = c->r[2] + (uint32_t)-32512;
    const uint64_t scale_u = ((uint64_t)ram_r32(scale_ea) << 32) | (uint64_t)ram_r32(scale_ea + 4u);
    double scale_d = 0.0;
    memcpy(&scale_d, &scale_u, 8);
    const float scale = (float)scale_d;

    const uint8_t* src_base = g_mem + (src_addr & 0x01FFFFFFu);
    uint8_t* dst_base = g_mem + (dst_addr & 0x01FFFFFFu);
    const int32_t src_row_stride = (src_w >> 2) << 5;
    const int32_t dst_row_stride = ((dst_w << 5) >> 3);

    auto set_i4 = [&](int32_t x, int32_t y, uint8_t val) {
        const uint32_t off = (uint32_t)(((y >> 3) * dst_row_stride) + ((x >> 3) << 5) +
                                        ((y & 7) << 2) + ((x & 7) >> 1));
        uint8_t& b = dst_base[off];
        if ((x & 1) == 0) b = (uint8_t)((b & 0x0Fu) | (val << 4));
        else              b = (uint8_t)((b & 0xF0u) | (val & 0x0Fu));
    };

    // Pre-decode src RGB565 4x4 tiles into flat R,G,B 7-bit arrays for linear cache-friendly Sobel
    std::vector<uint8_t> sr_buf((size_t)src_w * (size_t)src_h * 3u);
    for (int32_t sy = 0; sy < src_h; sy++) {
        const int32_t y_base = (sy >> 2) * src_row_stride + ((sy & 3) << 3);
        uint8_t* row = sr_buf.data() + (size_t)sy * (size_t)src_w * 3u;
        for (int32_t sx = 0; sx < src_w; sx++) {
            const uint32_t off = (uint32_t)(y_base + ((sx >> 2) << 5) + ((sx & 3) << 1));
            const uint32_t v = ((uint32_t)src_base[off] << 8) | (uint32_t)src_base[off + 1u];
            // Exact bit extraction matching fn_80009578 + ROTL(...,31)&0x7F in fn_8000A424
            row[sx * 3 + 0] = (uint8_t)(((v >> 8) & 0xF8u) >> 1);
            row[sx * 3 + 1] = (uint8_t)(((v >> 3) & 0xFCu) >> 1);
            row[sx * 3 + 2] = (uint8_t)(((v >> 3) & 0xFFu) >> 1);
        }
    }

    // Precompute x->sx and y->sy lookup tables (avoids 5.5M integer divisions)
    std::vector<int32_t> sx_lut((size_t)dst_w);
    for (int32_t x = 0; x < dst_w; x++) sx_lut[x] = (x * src_w) / dst_w;
    std::vector<int32_t> sy_lut((size_t)dst_h);
    for (int32_t y = 0; y < dst_h; y++) sy_lut[y] = (y * src_h) / dst_h;

    for (int32_t y = 1; y < dst_h - 1; y++) {
        const bool y_edge = (y == 1 || y == dst_h - 2);
        const uint8_t* row0 = sr_buf.data() + (size_t)sy_lut[y - 1] * (size_t)src_w * 3u;
        const uint8_t* row1 = sr_buf.data() + (size_t)sy_lut[y    ] * (size_t)src_w * 3u;
        const uint8_t* row2 = sr_buf.data() + (size_t)sy_lut[y + 1] * (size_t)src_w * 3u;
        for (int32_t x = 1; x < dst_w - 1; x++) {
            if (y_edge || x == 1 || x == dst_w - 2) {
                for (int32_t dy = -1; dy <= 1; dy++) {
                    for (int32_t dx = -1; dx <= 1; dx++) {
                        set_i4(x + dx, y + dy, 0u);
                    }
                }
                continue;
            }
            const int32_t sx0 = sx_lut[x - 1] * 3;
            const int32_t sx1 = sx_lut[x    ] * 3;
            const int32_t sx2 = sx_lut[x + 1] * 3;
            const uint8_t* p[9] = {
                row0 + sx0, row0 + sx1, row0 + sx2,
                row1 + sx0, row1 + sx1, row1 + sx2,
                row2 + sx0, row2 + sx1, row2 + sx2
            };
            int32_t gxr = 0, gxg = 0, gxb = 0;
            int32_t gyr = 0, gyg = 0, gyb = 0;
            for (int k = 0; k < 9; k++) {
                const int32_t wx = kx[k], wy = ky[k];
                const int32_t r = p[k][0], g = p[k][1], b = p[k][2];
                gxr += r * wx; gxg += g * wx; gxb += b * wx;
                gyr += r * wy; gyg += g * wy; gyb += b * wy;
            }
            const int32_t mr2 = gxr * gxr + gyr * gyr;
            const int32_t mg2 = gxg * gxg + gyg * gyg;
            const int32_t mb2 = gxb * gxb + gyb * gyb;
            const int32_t sr = (mr2 > 0) ? (int32_t)(sqrtf((float)mr2) * scale) : 0;
            const int32_t sg = (mg2 > 0) ? (int32_t)(sqrtf((float)mg2) * scale) : 0;
            const int32_t sb = (mb2 > 0) ? (int32_t)(sqrtf((float)mb2) * scale) : 0;
            set_i4(x, y, ((sr + sg + sb) < 10) ? 0xFu : 0x0u);
        }
    }
}

extern "C" void hle_Scr_GetGlobalFloat(CPU* c);

// Native C++ HLE for Nice Card lenticular scanline interleave (fn_800A4388).
// Replaces 9,408 blocks x 16 byte-swapped LD16/ST16 + IRQ_CHECKs per frame on Core 0
// (including a redundant self-copy where dst == src0) with block memcpy (<0.15 ms/frame).
extern "C" void hle_fn_800A4388(CPU* c) {
    const uint32_t t0 = ram_r32(c->r[13] + (uint32_t)-23564);
    const uint32_t t1 = ram_r32(c->r[13] + (uint32_t)-23560);
    const uint32_t dst_ea = (t0 >= 0x80000000u && t0 + 52u <= 0x81800000u) ? ram_r32(t0 + 48u) : 0u;
    const uint32_t src_ea = (t1 >= 0x80000000u && t1 + 52u <= 0x81800000u) ? ram_r32(t1 + 48u) : 0u;

    const uint32_t saved_r3 = c->r[3];
    const uint32_t saved_lr = c->lr;
    c->r[3] = 0xD4Au;
    hle_Scr_GetGlobalFloat(c);
    const float g0 = (float)c->f[1].d;
    c->r[3] = 0xD49u;
    hle_Scr_GetGlobalFloat(c);
    const float g1 = (float)c->f[1].d;
    c->r[3] = saved_r3;
    c->lr = saved_lr;

    const float prod = (g0 - 1.0f) * g1;
    const float frac = (float)((double)prod - floor((double)prod));
    const int32_t n = ((int32_t)(4.0f * frac)) << 2;
    const int32_t r8 = 16 - n;

    constexpr uint32_t kBlocks = 9408u;
    constexpr uint32_t kBytes = kBlocks * 32u;
    if (r8 < 16 && dst_ea >= 0x80000000u && src_ea >= 0x80000000u &&
        (dst_ea & 0x01FFFFFFu) + kBytes <= RAM_SIZE &&
        (src_ea & 0x01FFFFFFu) + kBytes <= RAM_SIZE) {
        const uint32_t start_px = (r8 > 0) ? (uint32_t)r8 : 0u;
        const uint32_t off = start_px * 2u;
        const uint32_t len = (16u - start_px) * 2u;
        uint8_t* dst = g_mem + (dst_ea & 0x01FFFFFFu) + off;
        const uint8_t* src = g_mem + (src_ea & 0x01FFFFFFu) + off;
        for (uint32_t b = 0u; b < kBlocks; b++, dst += 32u, src += 32u) {
            memcpy(dst, src, len);
        }
    }
    const uint32_t cnt_ea = c->r[13] + (uint32_t)-23040;
    ram_w16(cnt_ea, (uint16_t)(ram_r16(cnt_ea) + 1u));
}

static bool g_hvqm_is_30fps = false;
extern "C" void fn_800D1B20(CPU* c); // VIWaitForRetrace

// Run fullscreen HVQM4 anime/movies at native 30 FPS (g_main+16 != 0 OR zoomed-in fullscreen TV
// movie where tv+572 == 3), while letting zoomed-out Bedroom TV playback (tv+572 != 3) run the
// room at 60 FPS with hle_fn_800A95CC stepping the TV movie by 1 VI field/frame (= exact 1.0x speed).
extern "C" void hle_fn_80036D88(CPU* c) {
    // When DoNurieFlag > 2 (Smeargle Paint / Nurie transition), fn_800359C4 intentionally skips
    // GXCopyDisp and fn_80036DFC skips fn_80100F64 (VIWaitForRetrace). If fn_80036D88 returns 0,
    // r27 stays 0 until a virtual-clock VI retrace fires (405,405 back-edges), causing fn_80036DFC
    // to spin fn_800359C4 tens of thousands of times with zero flush_batch() calls -> black screen
    // and std::bad_alloc OOM in gx::draw_impl. Returning 1 guarantees r27 >= 1 so fn_80035358
    // immediately enters fn_80012ADC (Nurie); if DoNurieFlag stays > 2 across consecutive calls
    // (e.g. waiting on a fade), pace with VIWaitForRetrace so it never spins unboundedly.
    static uint32_t s_nurie_consec = 0u;
    if ((int32_t)ram_r32(c->r[13] + (uint32_t)-23636) > 2) {
        if (s_nurie_consec++ > 0u) {
            const uint32_t saved_lr = c->lr;
            fn_800D1B20(c);
            c->lr = saved_lr;
        }
        c->r[3] = 1u;
        return;
    }
    s_nurie_consec = 0u;

    const uint32_t g_main = ram_r32(c->r[13] + (uint32_t)-23672);
    if (g_main >= 0x80000000u && g_main + 636u <= 0x81800000u) {
        if (ram_r32(g_main + 16u) != 0u) {
            g_hvqm_is_30fps = true;
            c->r[3] = 1u;
            return;
        }
        const uint32_t saved_lr = c->lr;
        c->r[3] = ram_r32(g_main + 632u);
        c->r[4] = 0u;
        fn_800A7338(c);
        c->lr = saved_lr;
        const uint32_t tv = c->r[3];
        if (tv >= 0x80000000u && tv + 576u <= 0x81800000u) {
            const uint32_t tv_stage = ram_r32(tv + 468u);
            if (tv_stage >= 0x80000000u && tv_stage + 20u <= 0x81800000u &&
                ram_r32(tv_stage + 16u) != 0u && ram_r32(tv + 572u) == 3u) {
                g_hvqm_is_30fps = true;
                c->r[3] = 1u;
                return;
            }
        }
    }
    g_hvqm_is_30fps = false;
    c->r[3] = 0u;
}

extern "C" void hle_fn_800A95CC(CPU* c) {
    // fn_800359C4 passes r6=2 (2 VI fields/frame, assuming 30 FPS) to fn_80022B54 -> fn_800A95CC.
    // When bedroom runs at 60 FPS (g_hvqm_is_30fps == false), 1 frame == 1 VI field, so clamp 2 -> 1
    // to keep zoomed-out TV HVQM4 playback locked at exact 1.000x speed with zero dupes or A/V drift.
    if (!g_hvqm_is_30fps && c->r[4] == 2u) {
        c->r[4] = 1u;
    }
    orig_fn_800A95CC(c);
}

extern "C" void hle_GXSetProjection(CPU* c) {
    const uint32_t mtx  = c->r[3];
    const uint32_t type = c->r[4];
    const uint32_t gx   = gx_data_ptr(c);
    ram_w32(gx + 1056u, type);

    const uint8_t* mp = g_mem + (mtx & 0x01FFFFFFu);
    uint32_t be[7];
    memcpy(&be[0], mp + 0u,  4u);
    memcpy(&be[2], mp + 20u, 4u);
    memcpy(&be[4], mp + 40u, 4u);
    memcpy(&be[5], mp + 44u, 4u);
    if (type == 1u) {
        memcpy(&be[1], mp + 12u, 4u);
        memcpy(&be[3], mp + 28u, 4u);
    } else {
        memcpy(&be[1], mp + 8u,  4u);
        memcpy(&be[3], mp + 24u, 4u);
    }
    memcpy(g_mem + ((gx + 1060u) & 0x01FFFFFFu), be, 24u);

    uint32_t xf_type = type;
#ifdef __vita__
    const uint32_t cur_cobj = ram_r32(c->r[13] + (uint32_t)-21780);
    const uint32_t ui_wrap  = ram_r32(0x803504F4u);
    if (cur_cobj != 0u && ui_wrap >= 0x80000000u && ui_wrap + 0x64u <= 0x81800000u &&
        cur_cobj == ram_r32(ui_wrap + 0x60u)) {
        xf_type |= 2u;
    } else if (type == 0u && is_main_3d_widescreen_cobj(cur_cobj)) {
        // Check the ACTUAL incoming matrix aspect (f2/f0) rather than only cur_cobj->aspect,
        // because secondary passes on the same CObj (e.g. TV cel-outline) may submit a fresh 4:3 matrix
        // after cur_cobj->aspect was already updated to 16:9!
        uint32_t u0 = bswap32(be[0]), u1 = bswap32(be[1]), u2 = bswap32(be[2]);
        float f0, f1, f2;
        memcpy(&f0, &u0, 4u); memcpy(&f1, &u1, 4u); memcpy(&f2, &u2, 4u);
        const float mat_aspect = (fabsf(f0) > 1e-4f) ? fabsf(f2 / f0) : 0.0f;
        if (mat_aspect >= 1.25f && mat_aspect <= 1.40f) {
            float aspect = kVitaWideAspect;
            uint32_t ua;
            memcpy(&ua, &aspect, 4u);
            ram_w32(cur_cobj + 68u, ua);
            f0 *= kVitaWideWx; f1 *= kVitaWideWx;
            memcpy(&u0, &f0, 4u); memcpy(&u1, &f1, 4u);
            be[0] = bswap32(u0); be[1] = bswap32(u1);
            memcpy(g_mem + ((gx + 1060u) & 0x01FFFFFFu), be, 8u);
            xf_type |= 4u;
        } else if (mat_aspect > 1.55f) {
            xf_type |= 4u; // already native 16:9 perspective (render_vitagxm uses wx = 1.0)
        }
    }
#endif
    be[6] = bswap32(xf_type);
    gp_emit_xf_block(0x1020u, 7u, be);
    ram_w16(gx + 2u, 1u);
}

// ===========================================================================
// High-impact game/UI Core 0 HLEs (profiled from vita_43_prof.log)
// ===========================================================================

// Tree-walk iterator (8.3% of Core 0 combined across fn_8001C18C & method_getPosYShouldBe)
static inline uint32_t step_fn_8007AF20(uint32_t r3) {
    const uint32_t k80_be = bswap32(0x80u);
    for (;;) {
        const uint8_t* const p = g_mem + (r3 & 0x01FFFFFFu);
        uint32_t r4 = bswap32(raw32_p(p + 28u));
        r3 = bswap32(raw32_p(p + 20u));
        while (r4 != 0u) {
            uint8_t* const p4 = g_mem + (r4 & 0x01FFFFFFu);
            const uint32_t r3_be = bswap32(r3);
            memcpy(p4 + 20u, &r3_be, 4u);
            r3 = r4;
            r4 = bswap32(raw32_p(p4 + 24u));
        }
        if (r3 == 0u) return 0u;
        if ((raw32_p(g_mem + (r3 & 0x01FFFFFFu) + 8u) & k80_be) == 0u) return r3;
    }
}

extern "C" void hle_fn_8007AF20(CPU* c) {
    uint32_t r3 = step_fn_8007AF20(c->r[3]);
    const uint32_t lr = c->lr;
    if (__builtin_expect(lr == 0x8001C630u, 0)) {
        // Fast-skip nodes rejected by fn_8001C18C's side-effect-free filter (L_8001C2C4..L_8001C33C)
        const uint32_t k400_be    = bswap32(0x400u);
        const uint32_t k200000_be = bswap32(0x200000u);
        const uint32_t gmask_be   = raw32(c->r[13] + (uint32_t)-30256) & bswap32(0x00800000u);
        const uint32_t r6         = ram_r32(c->r[27]);
        const uint8_t* const p6   = g_mem + (r6 & 0x01FFFFFFu);
        const uint32_t r6_36_be   = raw32_p(p6 + 36u);
        const uint32_t r6_460_be  = raw32_p(p6 + 460u);
        const uint32_t r6_464_be  = raw32_p(p6 + 464u);
        while (r3 != 0u) {
            const uint8_t* const np = g_mem + (r3 & 0x01FFFFFFu);
            const uint32_t fl_be = raw32_p(np + 8u);
            if ((fl_be & k400_be) != 0u &&
                (fl_be & k200000_be) == 0u &&
                (raw32_p(np + 12u) & gmask_be) != 0u &&
                raw32_p(np + 36u) == r6_36_be &&
                r3 != r6) {
                const uint32_t id_be = raw32_p(np);
                if (id_be != r6_460_be && id_be != r6_464_be) break;
            }
            r3 = step_fn_8007AF20(r3);
        }
    } else if (__builtin_expect(lr == 0x800A8C74u, 0)) {
        // Fast-skip nodes rejected by method_getPosYShouldBe's side-effect-free filter (L_800A8AD0..L_800A8B14)
        const uint32_t k400_be    = bswap32(0x400u);
        const uint32_t k200000_be = bswap32(0x200000u);
        const uint32_t gmask_be   = raw32(c->r[13] + (uint32_t)-30256) & bswap32(0x08000000u);
        const uint32_t r28_be     = bswap32(c->r[28]);
        const uint32_t skip_self  = c->r[30];
        while (r3 != 0u) {
            const uint8_t* const np = g_mem + (r3 & 0x01FFFFFFu);
            const uint32_t fl_be = raw32_p(np + 8u);
            if ((fl_be & k400_be) != 0u &&
                (fl_be & k200000_be) == 0u &&
                (raw32_p(np + 12u) & gmask_be) != 0u &&
                raw32_p(np + 36u) == r28_be &&
                r3 != skip_self &&
                raw32_p(np + 104u) != 0u) {
                break;
            }
            r3 = step_fn_8007AF20(r3);
        }
    }
    c->r[3] = r3;
}

// Copy SRT + quat flag from game transform struct to HSD_JObj, marking dirty ONCE (1.4% of Core 0)
extern "C" void hle_fn_8007198C(CPU* c) {
    const uint32_t src  = c->r[3];
    const uint32_t jobj = c->r[4];
    if (__builtin_expect(src == 0u || jobj == 0u, 0)) return;
    const uint8_t* sp = g_mem + (src & 0x01FFFFFFu);
    uint8_t* dp = g_mem + (jobj & 0x01FFFFFFu);
    const uint32_t jf = bswap32(raw32_p(dp + 20u));
    const uint32_t want_q = (bswap32(raw32_p(sp + 40u)) & 0x10000u) ? 0x20000u : 0u;
    if (__builtin_expect((jf & 0x20000u) == want_q &&
                         memcmp(dp + 44u, sp + 0u,  12u) == 0 &&
                         memcmp(dp + 28u, sp + 12u, 16u) == 0 &&
                         memcmp(dp + 56u, sp + 28u, 12u) == 0, 0)) {
        return;
    }
    memcpy(dp + 44u, sp + 0u,  12u); // translate
    memcpy(dp + 28u, sp + 12u, 16u); // rotate (quat/euler)
    memcpy(dp + 56u, sp + 28u, 12u); // scale
    if ((jf & 0x02000000u) == 0u && !((jf & 0x800000u) == 0u && (jf & 0x40u) != 0u)) {
        do_hsd_jobj_set_mtx_dirty_sub(jobj);
    }
    uint32_t f2 = bswap32(raw32_p(dp + 20u));
    if (want_q) f2 |= 0x20000u;
    else        f2 &= ~0x20000u;
    ram_w32(jobj + 20u, f2);
}

static inline void do_font_load_sheet(CPU* c, uint32_t gx, uint32_t font_obj, uint32_t img_ptr,
                                      uint32_t texmap_id, uint32_t texmtx_id) {
    uint16_t w, h, fmt;
    if (ram_r8(font_obj + 8u) != 0u) {
        const uint32_t hdr = ram_r32(c->r[13] + (uint32_t)-23744);
        w = ram_r16(hdr + 30u);
        h = ram_r16(hdr + 32u);
        fmt = ram_r16(hdr + 24u);
    } else {
        const uint32_t hdr = ram_r32(font_obj + 24u);
        w = ram_r16(hdr + 26u);
        h = ram_r16(hdr + 28u);
        fmt = ram_r16(hdr + 20u);
    }
    c->r[1] -= 48u;
    const uint32_t tobj = c->r[1] + 8u;
    do_gx_init_tex_obj(tobj, img_ptr, w, h, fmt, 0u, 0u, 0u);
    do_gx_init_tex_obj_lod(tobj, 1u, 1u, 0.0f, 0.0f, 0.0f, 0u, 0u, 0u);
    do_gx_load_tex_obj_direct(c, gx, tobj, texmap_id);
    c->r[1] += 48u;

    const float inv_w = (w != 0u) ? (1.0f / (float)w) : 0.0f;
    const float inv_h = (h != 0u) ? (1.0f / (float)h) : 0.0f;
    uint32_t u0 = 0u, u5 = 0u;
    memcpy(&u0, &inv_w, 4);
    memcpy(&u5, &inv_h, 4);
    const uint32_t be[8] = { bswap32(u0), 0u, 0u, 0u, 0u, bswap32(u5), 0u, 0u };
    const uint32_t addr = (texmtx_id >= 64u) ? ((texmtx_id - 64u) * 4u + 0x500u) : (texmtx_id * 4u);
    gp_emit_xf_block(addr, 8u, be);
}

extern "C" void hle_fn_80015934(CPU* c) {
#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t gx = gx_data_ptr(c);
#ifdef __vita__
    if (__builtin_expect(g_mobj_gx_stale, 0)) sync_gx_shadows_from_vita(gx);
#endif
    do_font_load_sheet(c, gx, c->r[3], c->r[4], c->r[5], c->r[6]);
}

extern "C" void fn_80015C88(CPU* c);

static inline uint32_t font_get_cell_w(CPU* c, uint32_t font) {
    uint32_t p = ram_r32(font + 24u);
    if (p != 0u) return ram_r16(p + 12u);
    p = ram_r32(c->r[13] + (uint32_t)-23744);
    return p ? ram_r16(p + 16u) : 0u;
}
static inline uint32_t font_get_cell_h(CPU* c, uint32_t font) {
    uint32_t p = ram_r32(font + 24u);
    if (p != 0u) return ram_r16(p + 14u);
    p = ram_r32(c->r[13] + (uint32_t)-23744);
    return p ? ram_r16(p + 18u) : 0u;
}
static inline uint32_t font_get_leading(CPU* c, uint32_t font) {
    uint32_t p = ram_r32(font + 16u);
    if (p != 0u) return ram_r16(p + 16u);
    p = ram_r32(c->r[13] + (uint32_t)-23744);
    return p ? ram_r16(p + 14u) : 0u;
}

static inline void emit_be16_to(uint8_t*& p, int16_t v) {
    const uint16_t u = (uint16_t)v;
    p[0] = (uint8_t)(u >> 8);
    p[1] = (uint8_t)u;
    p += 2;
}

static inline void emit_font_prim_begin_and_write(CPU* c, uint32_t gx, uint32_t nverts,
                                                  const uint8_t* vdata, uint32_t vbytes) {
    if (__builtin_expect(ram_r32(gx + 1268u) != 0u, 0)) {
        do_gx_set_dirty_state(c, gx);
    }
    if (__builtin_expect(ram_r32(gx) == 0u, 0)) {
#ifdef __vita__
        ram_w16(gx + 2u, 1u);
#else
        hle___GXSendFlushPrim(c);
#endif
    }
    const uint8_t hdr[3] = { 0x80u, (uint8_t)(nverts >> 8), (uint8_t)nverts };
#ifdef __vita__
    const uint32_t total = 3u + vbytes;
    bool ok = (g_vita_dir_ptr != nullptr && g_gp_len == 0u && g_vita_dir_ptr + total <= g_vita_dir_end);
    if (__builtin_expect(!ok, 0)) {
        ok = gp_dir_reserve(total) && g_vita_dir_ptr != nullptr && g_gp_len == 0u &&
             g_vita_dir_ptr + total <= g_vita_dir_end;
    }
    if (__builtin_expect(ok, 1)) {
        uint8_t* dst = g_vita_dir_ptr;
        dst[0] = hdr[0]; dst[1] = hdr[1]; dst[2] = hdr[2];
        memcpy(dst + 3u, vdata, vbytes);
        g_vita_dir_ptr = dst + total;
        return;
    }
#endif
    gp_emit_bytes(hdr, 3u);
    gp_emit_bytes(vdata, vbytes);
}

// Text box / 2D font renderer (15.4% = ~2.9 ms/frame on Name Entry!)
#ifdef __vita__
static uint32_t g_font_pipe_epoch = 0u;
static uint8_t* g_font_pipe_dir_ptr = nullptr;
static uint32_t g_font_pipe_sheet = 0u;
static uint32_t g_font_pipe_font = 0u;
static uint32_t g_font_pipe_xf_type = ~0u;
static bool     g_font_pipe_ortho_set = false;
#endif

extern "C" void hle_fn_800A1984(CPU* c) {
    const uint32_t obj = c->r[3];
    const int32_t min_prio = (int32_t)c->r[4];
    const int32_t max_prio = (int32_t)c->r[5];
    const uint8_t set_ortho = (uint8_t)(c->r[6] & 0xFFu);
    const float x_off = (float)c->f[1].d;
    const float y_off = (float)c->f[2].d;
    const float z_off = (float)c->f[3].d;

    if (ram_r8(obj + 16u) == 0u) return;
    const uint32_t str_obj = ram_r32(obj + 80u);
    if (ram_r32(str_obj) == 0u) return;
    const int32_t prio = (int32_t)ram_r32(obj + 128u);
    if (prio < min_prio || prio > max_prio) return;
    if ((ram_r32(obj + 116u) & 0x100u) != 0u && (int32_t)ram_r32(c->r[13] + (uint32_t)-23636) > 2) return;
    if ((int32_t)ram_r32(obj + 88u) == 0) {
        ram_w32(obj + 88u, 0xFFFFFFFFu);
        ram_w8(obj + 16u, 0u);
        return;
    }

#ifdef __vita__
    mobj_cache_invalidate();
#endif
    const uint32_t gx = gx_data_ptr(c);
#ifdef __vita__
    if (__builtin_expect(g_mobj_gx_stale, 0)) sync_gx_shadows_from_vita(gx);
    const bool pipe_cont = (g_vita_dir_ptr != nullptr && g_gp_len == 0u &&
                            ram_r32(gx + 1268u) == 0u &&
                            g_font_pipe_dir_ptr == g_vita_dir_ptr &&
                            g_font_pipe_epoch == g_vita_shadow_epoch);
#else
    const bool pipe_cont = false;
#endif

    if (set_ortho != 0u) {
        uint32_t xf_type = 1u;
#ifdef __vita__
        const uint32_t cur_cobj = ram_r32(c->r[13] + (uint32_t)-21780);
        const uint32_t ui_wrap  = ram_r32(0x803504F4u);
        if (cur_cobj != 0u && ui_wrap >= 0x80000000u && ui_wrap + 0x64u <= 0x81800000u) {
            if (cur_cobj == ram_r32(ui_wrap + 0x60u)) xf_type |= 2u;
        }
        const bool skip_ortho = (pipe_cont && g_font_pipe_ortho_set && g_font_pipe_xf_type == xf_type);
#else
        const bool skip_ortho = false;
#endif
        if (!skip_ortho) {
            // MTXOrtho(-224, 224, -320, 320, 0, -100) + GXSetProjection(..., GX_ORTHOGRAPHIC)
            static const float kOrtho6[6] = { 2.0f / 640.0f, 0.0f, -2.0f / 448.0f, 0.0f, 0.01f, -1.0f };
            uint32_t be[7];
            for (int i = 0; i < 6; i++) {
                uint32_t u;
                memcpy(&u, &kOrtho6[i], 4);
                be[i] = bswap32(u);
            }
            ram_w32(gx + 1056u, 1u);
            memcpy(g_mem + ((gx + 1060u) & 0x01FFFFFFu), be, 24u);
            be[6] = bswap32(xf_type);
            gp_emit_xf_block(0x1020u, 7u, be);
            ram_w16(gx + 2u, 1u);

            // Identity PosMtx0 + GXSetCurrentMtx(0)
            static const uint32_t kIdBe[12] = {
                0x0000803Fu, 0u, 0u, 0u,
                0u, 0x0000803Fu, 0u, 0u,
                0u, 0u, 0x0000803Fu, 0u
            };
            gp_emit_xf_block(0u, 12u, kIdBe);
            do_gx_set_current_mtx(c, gx, 0u);
#ifdef __vita__
            g_font_pipe_ortho_set = true;
            g_font_pipe_xf_type = xf_type;
#endif
        }
    } else {
#ifdef __vita__
        // Caller provided a custom projection/PosMtx; never skip restoring ortho on the next set_ortho==1 call.
        g_font_pipe_ortho_set = false;
#endif
    }

    const int32_t bg_mode = (int32_t)ram_r32(obj + 20u);
    do_gx_set_num_chans(gx, 0u);
    do_gx_set_chan_ctrl(gx, 4, 0u, 0u, 0u, 0u, 0u, 2u);
    do_gx_set_chan_ctrl(gx, 5, 0u, 0u, 0u, 0u, 0u, 2u);
    do_gx_set_zmode(gx, 1u, 7u, 0u);
    do_gx_set_blend_mode(gx, 1u, 4u, 5u, 0u);

    const uint32_t font = ram_r32(obj);
    const float sx_scale = rd_f32(obj + 72u);
    const float sy_scale = rd_f32(obj + 76u);
    const int32_t cell_w = (int32_t)font_get_cell_w(c, font);
    const int32_t cell_h = (int32_t)font_get_cell_h(c, font);

    const int16_t w16  = (int16_t)(int32_t)(16.0f * (sx_scale * (float)cell_w));
    const int16_t hw16 = (int16_t)(w16 / 2);
    const int16_t h16  = (int16_t)(int32_t)(16.0f * (sy_scale * (float)cell_h));

    int16_t skew = 0;
    const uint32_t style_fl = ram_r32(obj + 112u);
    if (style_fl & 2u) skew = (int16_t)(hw16 / 2);
    if (style_fl & 4u) skew = (int16_t)((-hw16) / 2);

    const uint32_t align = ram_r32(obj + 116u);
    int16_t base_x;
    if (align & 0x10u) {
        base_x = (int16_t)(int32_t)(16.0f * ((x_off + rd_f32(obj + 64u)) - 0.5f * ((float)(int32_t)ram_r32(obj + 44u) * sx_scale)));
    } else if (align & 0x20u) {
        base_x = (int16_t)(int32_t)(16.0f * ((x_off + rd_f32(obj + 64u)) - ((float)(int32_t)ram_r32(obj + 44u) * sx_scale)));
    } else {
        base_x = (int16_t)(int32_t)(16.0f * (x_off + rd_f32(obj + 64u)));
    }
    const int16_t base_y = (int16_t)(int32_t)(16.0f * (y_off + rd_f32(obj + 68u)));
    const int16_t base_z = (int16_t)(int32_t)(16.0f * z_off);

    if (bg_mode != 0) {
        // Background box quad
        ram_w32(gx + 516u, (ram_r32(gx + 516u) & 0xFFFFFFF0u) | 1u);
        gp_emit_xf1(0x103Fu, 1u);
        ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 4u);
        do_gx_set_tex_coord_gen2(c, gx, 0u, 1, 4, 60u, 0u, 125u);
        ram_w32(gx + 516u, (ram_r32(gx + 516u) & 0xFFFFC3FFu) | (0u << 10));
        ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 4u);
        do_gx_set_tev_order(gx, 0u, 0xFFu, 0xFFu, 0xFFu);
        do_gx_set_tev_color_op(gx, 0u, 0u, 0u, 0u, 1u, 0u);
        do_gx_set_tev_color_in(gx, 0u, 2u, 15u, 15u, 15u);
        do_gx_set_tev_alpha_op(gx, 0u, 0u, 0u, 0u, 1u, 0u);
        do_gx_set_tev_alpha_in(gx, 0u, 1u, 7u, 7u, 7u);
        do_gx_clear_vtx_desc(gx);
        do_gx_set_vtx_desc(gx, 9u, 1u);
        do_gx_set_vtx_attr_fmt(gx, 0u, 9u, 1u, 3u, 4u);

        int16_t bx0 = 0, by0 = 0, bx1 = 0, by1 = 0;
        if (bg_mode == 3) {
            bx0 = (int16_t)(int32_t)(16.0f * ((float)(int32_t)ram_r32(obj + 32u) * sx_scale) + (float)base_x);
            bx1 = (int16_t)(int32_t)(16.0f * ((float)(int32_t)ram_r32(obj + 36u) * sx_scale) + (float)base_x);
            by0 = (int16_t)(int32_t)(16.0f * ((float)(int32_t)ram_r32(obj + 24u) * sy_scale) + (float)base_y);
            by1 = (int16_t)(int32_t)(16.0f * ((float)(int32_t)ram_r32(obj + 28u) * sy_scale) + (float)base_y);
        } else if (bg_mode == 1) {
            const int32_t pad = (int32_t)ram_r32(obj + 52u);
            bx0 = (int16_t)(int32_t)((float)base_x - 16.0f * ((float)pad * sx_scale));
            bx1 = (int16_t)(int32_t)((float)base_x + 16.0f * ((float)((int32_t)ram_r32(obj + 44u) + pad * 2) * sx_scale));
            by0 = (int16_t)(int32_t)((float)base_y - 16.0f * ((float)pad * sy_scale));
            const int32_t lead = (int32_t)font_get_leading(c, font);
            const int32_t tot_h = cell_h + ((int32_t)ram_r32(obj + 48u) - 1) * (lead + (int32_t)ram_r32(obj + 120u)) + pad * 2;
            by1 = (int16_t)(int32_t)((float)by0 + 16.0f * ((float)tot_h * sy_scale));
        } else if (bg_mode == 2) {
            const int32_t pad = (int32_t)ram_r32(obj + 52u);
            bx0 = (int16_t)(int32_t)((float)base_x - 16.0f * ((float)pad * sx_scale));
            bx1 = (int16_t)(int32_t)((float)(base_x + (int32_t)w16 * (int32_t)ram_r32(obj + 56u)) + 16.0f * ((float)(pad * 2) * sx_scale));
            by0 = (int16_t)(int32_t)((float)base_y - 16.0f * ((float)pad * sy_scale));
            const int32_t lead = (int32_t)font_get_leading(c, font);
            const int32_t tot_h = cell_h + ((int32_t)ram_r32(obj + 60u) - 1) * (lead + (int32_t)ram_r32(obj + 120u)) + pad * 2;
            by1 = (int16_t)(int32_t)((float)by0 + 16.0f * ((float)tot_h * sy_scale));
        }
        const uint8_t* bgc = g_mem + ((obj + 12u) & 0x01FFFFFFu);
        do_gx_set_tev_color(gx, 1u, bgc[0], bgc[1], bgc[2], bgc[3]);
        uint8_t qbuf[24];
        uint8_t* qp = qbuf;
        emit_be16_to(qp, bx0); emit_be16_to(qp, by0); emit_be16_to(qp, base_z);
        emit_be16_to(qp, bx1); emit_be16_to(qp, by0); emit_be16_to(qp, base_z);
        emit_be16_to(qp, bx1); emit_be16_to(qp, by1); emit_be16_to(qp, base_z);
        emit_be16_to(qp, bx0); emit_be16_to(qp, by1); emit_be16_to(qp, base_z);
        emit_font_prim_begin_and_write(c, gx, 4u, qbuf, 24u);
    }

    const int32_t max_chars = (int32_t)((rd_f32(obj + 96u) * (float)(int32_t)ram_r32(obj + 100u)) / 60.0f);
    int32_t chars_drawn = 0;

    // Configure textured glyph GX pipeline (always update GX RAM/shadows so VCD/VAT can never desync!)
    do_gx_set_num_chans(gx, 0u);
    do_gx_set_chan_ctrl(gx, 4, 0u, 0u, 0u, 0u, 0u, 2u);
    do_gx_set_chan_ctrl(gx, 5, 0u, 0u, 0u, 0u, 0u, 2u);
    ram_w32(gx + 516u, (ram_r32(gx + 516u) & 0xFFFFC3FFu) | (0u << 10));
    ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 4u);
    do_gx_set_tev_order(gx, 0u, 0u, 0u, 0xFFu);
    do_gx_set_tev_color_op(gx, 0u, 0u, 0u, 0u, 1u, 0u);
    do_gx_set_tev_color_in(gx, 0u, 2u, 15u, 15u, 15u);
    do_gx_set_tev_alpha_op(gx, 0u, 0u, 0u, 0u, 1u, 0u);
    do_gx_set_tev_alpha_in(gx, 0u, 4u, 7u, 7u, 7u);
    do_gx_clear_vtx_desc(gx);
    do_gx_set_vtx_desc(gx, 9u, 1u);
    do_gx_set_vtx_desc(gx, 13u, 1u);
    do_gx_set_vtx_attr_fmt(gx, 0u, 9u, 1u, 3u, 4u);
    do_gx_set_vtx_attr_fmt(gx, 0u, 13u, 1u, 3u, 1u);
    ram_w32(gx + 516u, (ram_r32(gx + 516u) & 0xFFFFFFF0u) | 1u);
    gp_emit_xf1(0x103Fu, 1u);
    ram_w32(gx + 1268u, ram_r32(gx + 1268u) | 4u);
    do_gx_set_tex_coord_gen2(c, gx, 0u, 1, 4, 30u, 0u, 125u);

#ifdef __vita__
    uint32_t cur_sheet = (pipe_cont && g_font_pipe_font == font) ? g_font_pipe_sheet : 0u;
#else
    uint32_t cur_sheet = 0u;
#endif
    int32_t line_idx = 0;
    int16_t line_x = 0;
    int32_t y_off_i = 0;

    if (align & 0x10u) {
        const int32_t diff = (int32_t)ram_r32(obj + 44u) - (int32_t)ram_r32(ram_r32(obj + 40u));
        line_x = (int16_t)(diff / 2);
    } else if (align & 0x20u) {
        line_x = (int16_t)((int32_t)ram_r32(obj + 44u) - (int32_t)ram_r32(ram_r32(obj + 40u)));
    }
    if (align & 0x40u) {
        const int32_t lead = (int32_t)font_get_leading(c, font);
        const int32_t tot_h = cell_h + ((int32_t)ram_r32(obj + 48u) - 1) * (lead + (int32_t)ram_r32(obj + 120u));
        y_off_i = (int32_t)(0.5f * (16.0f * (sy_scale * (float)(-tot_h))));
    } else if (align & 0x80u) {
        const int32_t lead = (int32_t)font_get_leading(c, font);
        const int32_t tot_h = cell_h + ((int32_t)ram_r32(obj + 48u) - 1) * (lead + (int32_t)ram_r32(obj + 120u));
        y_off_i = (int32_t)(16.0f * (sy_scale * (float)(-tot_h)));
    }

    uint8_t fg_col[4], out_col[4];
    memcpy(fg_col,  g_mem + ((obj + 4u) & 0x01FFFFFFu), 4);
    memcpy(out_col, g_mem + ((obj + 8u) & 0x01FFFFFFu), 4);

    uint32_t sp_str = ram_r32(str_obj + 12u);
    const uint32_t outline_fl = ram_r32(obj + 104u);
    const int32_t outline_d = (int32_t)ram_r32(obj + 108u);
    const int32_t char_gap = (int32_t)ram_r32(obj + 124u);
    const float reveal_t = rd_f32(obj + 96u);
    const int32_t line_cnt = (int32_t)ram_r32(obj + 48u);
    const int32_t line_gap = (int32_t)ram_r32(obj + 120u);

    // Batch outline & foreground quads across consecutive glyphs with matching sheet & colors!
    uint8_t out_batch[1600], fg_batch[640];
    uint32_t out_verts = 0u, fg_verts = 0u;
    uint8_t* out_p = out_batch;
    uint8_t* fg_p  = fg_batch;
    uint8_t bat_out_col[4], bat_fg_col[4];
    memcpy(bat_out_col, out_col, 4);
    memcpy(bat_fg_col, fg_col, 4);

    auto flush_batches = [&]() {
        if (out_verts > 0u) {
            do_gx_set_tev_color(gx, 1u, bat_out_col[0], bat_out_col[1], bat_out_col[2], bat_out_col[3]);
            emit_font_prim_begin_and_write(c, gx, out_verts, out_batch, out_verts * 10u);
            out_verts = 0u;
            out_p = out_batch;
        }
        if (fg_verts > 0u) {
            do_gx_set_tev_color(gx, 1u, bat_fg_col[0], bat_fg_col[1], bat_fg_col[2], bat_fg_col[3]);
            emit_font_prim_begin_and_write(c, gx, fg_verts, fg_batch, fg_verts * 10u);
            fg_verts = 0u;
            fg_p = fg_batch;
        }
    };

    // Reserve 32 bytes on guest stack once for fn_80015C88 out-params (sheet, gx, gy, adv)
    c->r[1] -= 32u;
    const uint32_t out_sheet = c->r[1] + 24u;
    const uint32_t out_gx    = c->r[1] + 20u;
    const uint32_t out_gy    = c->r[1] + 16u;
    const uint32_t out_adv   = c->r[1] + 12u;

    for (;;) {
        const int8_t ch = (int8_t)ram_r8(sp_str);
        if (ch == 0) break;
        if (ch == 10) { // '\n'
            line_idx++;
            if (line_idx < line_cnt) {
                if (align & 0x10u) {
                    const int32_t diff = (int32_t)ram_r32(obj + 44u) - (int32_t)ram_r32(ram_r32(obj + 40u) + (uint32_t)line_idx * 4u);
                    line_x = (int16_t)(diff / 2);
                } else if (align & 0x20u) {
                    line_x = (int16_t)((int32_t)ram_r32(obj + 44u) - (int32_t)ram_r32(ram_r32(obj + 40u) + (uint32_t)line_idx * 4u));
                } else {
                    line_x = 0;
                }
            }
            const int32_t lead = (int32_t)font_get_leading(c, font);
            y_off_i = (int32_t)(16.0f * (sy_scale * (float)(lead + line_gap)) + (float)(int16_t)y_off_i);
            sp_str++;
            continue;
        }
        if (ch == 94) { // '^'
            const int8_t c1 = (int8_t)ram_r8(sp_str + 1u);
            sp_str += 2u;
            if (c1 == 94) {
                memcpy(fg_col, g_mem + ((obj + 4u) & 0x01FFFFFFu), 4);
            } else if (c1 >= 48 && c1 <= 55) {
                const uint32_t ca = 0x801CB330u + (uint32_t)(c1 - 40) * 4u;
                memcpy(fg_col, g_mem + (ca & 0x01FFFFFFu), 4);
            } else if ((ram_r8(0x802B0898u + (uint32_t)(uint8_t)c1) & 0x80u) != 0u) {
                const uint32_t idx = ram_r32(0x801DA508u + (uint32_t)(int32_t)c1 * 4u - 260u);
                const uint32_t ca = 0x801CB330u + idx * 4u;
                memcpy(fg_col, g_mem + (ca & 0x01FFFFFFu), 4);
            } else {
                sp_str--;
            }
            continue;
        }
        if (ch == 27) { // ESC
            const int8_t c1 = (int8_t)ram_r8(sp_str + 1u);
            sp_str += 2u;
            if (c1 == 91 || c1 == 93) { // '[' or ']'
                const int32_t d0 = (int32_t)(int8_t)ram_r8(sp_str) - 48;
                const int32_t d1 = (int32_t)(int8_t)ram_r8(sp_str + 1u) - 48;
                const int32_t ci = (d0 << 3) + d1;
                if (ci < 57) {
                    uint8_t* dst_col = (c1 == 91) ? fg_col : out_col;
                    if (ci == 0) {
                        memcpy(dst_col, g_mem + (((c1 == 91) ? (obj + 4u) : (obj + 8u)) & 0x01FFFFFFu), 4);
                    } else {
                        const uint32_t ca = 0x801CB330u + (uint32_t)ci * 4u;
                        memcpy(dst_col, g_mem + (ca & 0x01FFFFFFu), 4);
                    }
                }
                sp_str += 2u;
            }
            continue;
        }

        chars_drawn++;
        if (0.0f < reveal_t && max_chars < chars_drawn) break;

        c->r[3] = font;
        c->r[4] = sp_str;
        c->r[5] = out_sheet;
        c->r[6] = out_gx;
        c->r[7] = out_gy;
        c->r[8] = out_adv;
#ifdef __vita__
        {
            // Memoize fn_80015C88's table-font path (font[8] == 0): a pure lookup of
            // (font header, glyph byte) -> (sheet, gx, gy, advance) that otherwise runs
            // ~200 lines of recompiled PPC per glyph (Name Entry draws ~150 glyphs/frame).
            struct GlyphMemo { uint32_t font, hdr, hdr_w0, ch; uint32_t v[4]; };
            static GlyphMemo s_glyph_memo[512];
            const uint8_t ch_b = ram_r8(sp_str);
            const bool tbl_font = (ch_b < 0x80u) && (ram_r8(font + 8u) == 0u);
            const uint32_t hdr = tbl_font ? ram_r32(font + 24u) : 0u;
            const uint32_t hdr_w0 = (hdr != 0u) ? raw32(hdr) : 0u;
            GlyphMemo& gm = s_glyph_memo[((font >> 4) ^ (ch_b * 0x9Du)) & 511u];
            if (tbl_font && hdr != 0u && gm.font == font && gm.hdr == hdr && gm.hdr_w0 == hdr_w0 && gm.ch == ch_b) {
                ram_w32(out_sheet, gm.v[0]);
                ram_w32(out_gx, gm.v[1]);
                ram_w32(out_gy, gm.v[2]);
                ram_w32(out_adv, gm.v[3]);
                c->r[3] = sp_str + 1u;
            } else {
                const uint32_t prev[4] = { ram_r32(out_sheet), ram_r32(out_gx), ram_r32(out_gy), ram_r32(out_adv) };
                const uint32_t kSent = 0xDEADBEEFu;
                if (tbl_font) {
                    ram_w32(out_sheet, kSent); ram_w32(out_gx, kSent);
                    ram_w32(out_gy, kSent); ram_w32(out_adv, kSent);
                }
                fn_80015C88(c);
                if (tbl_font) {
                    const uint32_t nv[4] = { ram_r32(out_sheet), ram_r32(out_gx), ram_r32(out_gy), ram_r32(out_adv) };
                    bool all = (c->r[3] == sp_str + 1u) && hdr != 0u;
                    const uint32_t outs[4] = { out_sheet, out_gx, out_gy, out_adv };
                    for (int k = 0; k < 4; k++) {
                        if (nv[k] == kSent) { ram_w32(outs[k], prev[k]); all = false; }
                    }
                    if (all) {
                        gm.font = font; gm.hdr = hdr; gm.hdr_w0 = hdr_w0; gm.ch = ch_b;
                        memcpy(gm.v, nv, sizeof(gm.v));
                    }
                }
            }
        }
#else
        fn_80015C88(c);
#endif
        sp_str = c->r[3];

        const uint32_t sheet = ram_r32(out_sheet);
        if (sheet != cur_sheet) {
            flush_batches();
            do_font_load_sheet(c, gx, font, sheet, 0u, 30u);
            cur_sheet = sheet;
        }
        if (memcmp(bat_fg_col, fg_col, 4) != 0 || memcmp(bat_out_col, out_col, 4) != 0) {
            flush_batches();
            memcpy(bat_fg_col, fg_col, 4);
            memcpy(bat_out_col, out_col, 4);
        }

        const int32_t gx_c = (int32_t)ram_r32(out_gx);
        const int32_t gy_c = (int32_t)ram_r32(out_gy);
        const int32_t adv  = (int32_t)ram_r32(out_adv);

        const int16_t x0_b = (int16_t)(int32_t)(16.0f * ((float)line_x * sx_scale) + (float)base_x);
        const int16_t x1_b = (int16_t)(int32_t)(16.0f * ((float)adv * sx_scale) + (float)x0_b);
        line_x = (int16_t)((int32_t)line_x + char_gap + adv);

        const int16_t y0 = (int16_t)(base_y + (int16_t)y_off_i);
        const int16_t y1 = (int16_t)(y0 + h16);
        const int16_t x0_t = (int16_t)(x0_b + skew);
        const int16_t x1_t = (int16_t)(x1_b + skew);

        const int16_t s0 = (int16_t)(gx_c << 1);
        const int16_t s1 = (int16_t)((gx_c + adv) << 1);
        int16_t t0 = (int16_t)((gy_c << 1) - 1);
        if (t0 < 0) t0 = 0;
        const int16_t t1 = (int16_t)(((gy_c + cell_h) << 1) - 1);

        if (outline_fl & 2u) {
            if (outline_d > 0) {
                if ((out_verts + 32u) * 10u > sizeof(out_batch)) flush_batches();
                for (int32_t oy = -outline_d; oy <= outline_d; oy += outline_d) {
                    const int16_t dy16 = (int16_t)(oy << 4);
                    const int16_t py0 = (int16_t)(y0 + dy16);
                    const int16_t py1 = (int16_t)(y1 + dy16);
                    for (int32_t ox = -outline_d; ox <= outline_d; ox += outline_d) {
                        if (ox == 0 && oy == 0) continue;
                        const int16_t dx16 = (int16_t)(ox << 4);
                        emit_be16_to(out_p, (int16_t)(x0_t + dx16)); emit_be16_to(out_p, py0); emit_be16_to(out_p, base_z); emit_be16_to(out_p, s0); emit_be16_to(out_p, t0);
                        emit_be16_to(out_p, (int16_t)(x1_t + dx16)); emit_be16_to(out_p, py0); emit_be16_to(out_p, base_z); emit_be16_to(out_p, s1); emit_be16_to(out_p, t0);
                        emit_be16_to(out_p, (int16_t)(x1_b + dx16)); emit_be16_to(out_p, py1); emit_be16_to(out_p, base_z); emit_be16_to(out_p, s1); emit_be16_to(out_p, t1);
                        emit_be16_to(out_p, (int16_t)(x0_b + dx16)); emit_be16_to(out_p, py1); emit_be16_to(out_p, base_z); emit_be16_to(out_p, s0); emit_be16_to(out_p, t1);
                    }
                }
                out_verts += 32u;
            }
        } else if (outline_fl & 1u) {
            if (outline_d > 0) {
                const uint32_t nv = (uint32_t)(outline_d * 4);
                if (nv * 10u <= sizeof(out_batch)) {
                    if ((out_verts + nv) * 10u > sizeof(out_batch)) flush_batches();
                    int16_t sx0t = x0_t, sx1t = x1_t, sx0b = x0_b, sx1b = x1_b, sy0 = y0, sy1 = y1;
                    for (int32_t k = 0; k < outline_d; k++) {
                        emit_be16_to(out_p, sx0t); emit_be16_to(out_p, sy0); emit_be16_to(out_p, base_z); emit_be16_to(out_p, s0); emit_be16_to(out_p, t0);
                        emit_be16_to(out_p, sx1t); emit_be16_to(out_p, sy0); emit_be16_to(out_p, base_z); emit_be16_to(out_p, s1); emit_be16_to(out_p, t0);
                        emit_be16_to(out_p, sx1b); emit_be16_to(out_p, sy1); emit_be16_to(out_p, base_z); emit_be16_to(out_p, s1); emit_be16_to(out_p, t1);
                        emit_be16_to(out_p, sx0b); emit_be16_to(out_p, sy1); emit_be16_to(out_p, base_z); emit_be16_to(out_p, s0); emit_be16_to(out_p, t1);
                        sx0t = (int16_t)(sx0t + 16); sx1t = (int16_t)(sx1t + 16);
                        sx0b = (int16_t)(sx0b + 16); sx1b = (int16_t)(sx1b + 16);
                        sy0  = (int16_t)(sy0  + 16); sy1  = (int16_t)(sy1  + 16);
                    }
                    out_verts += nv;
                } else {
                    flush_batches();
                    do_gx_set_tev_color(gx, 1u, out_col[0], out_col[1], out_col[2], out_col[3]);
                    std::vector<uint8_t> vdyn(nv * 10u);
                    uint8_t* vp = vdyn.data();
                    int16_t sx0t = x0_t, sx1t = x1_t, sx0b = x0_b, sx1b = x1_b, sy0 = y0, sy1 = y1;
                    for (int32_t k = 0; k < outline_d; k++) {
                        emit_be16_to(vp, sx0t); emit_be16_to(vp, sy0); emit_be16_to(vp, base_z); emit_be16_to(vp, s0); emit_be16_to(vp, t0);
                        emit_be16_to(vp, sx1t); emit_be16_to(vp, sy0); emit_be16_to(vp, base_z); emit_be16_to(vp, s1); emit_be16_to(vp, t0);
                        emit_be16_to(vp, sx1b); emit_be16_to(vp, sy1); emit_be16_to(vp, base_z); emit_be16_to(vp, s1); emit_be16_to(vp, t1);
                        emit_be16_to(vp, sx0b); emit_be16_to(vp, sy1); emit_be16_to(vp, base_z); emit_be16_to(vp, s0); emit_be16_to(vp, t1);
                        sx0t = (int16_t)(sx0t + 16); sx1t = (int16_t)(sx1t + 16);
                        sx0b = (int16_t)(sx0b + 16); sx1b = (int16_t)(sx1b + 16);
                        sy0  = (int16_t)(sy0  + 16); sy1  = (int16_t)(sy1  + 16);
                    }
                    emit_font_prim_begin_and_write(c, gx, nv, vdyn.data(), nv * 10u);
                }
            }
        }

        // Main glyph quad
        if ((fg_verts + 4u) * 10u > sizeof(fg_batch)) flush_batches();
        emit_be16_to(fg_p, x0_t); emit_be16_to(fg_p, y0); emit_be16_to(fg_p, base_z); emit_be16_to(fg_p, s0); emit_be16_to(fg_p, t0);
        emit_be16_to(fg_p, x1_t); emit_be16_to(fg_p, y0); emit_be16_to(fg_p, base_z); emit_be16_to(fg_p, s1); emit_be16_to(fg_p, t0);
        emit_be16_to(fg_p, x1_b); emit_be16_to(fg_p, y1); emit_be16_to(fg_p, base_z); emit_be16_to(fg_p, s1); emit_be16_to(fg_p, t1);
        emit_be16_to(fg_p, x0_b); emit_be16_to(fg_p, y1); emit_be16_to(fg_p, base_z); emit_be16_to(fg_p, s0); emit_be16_to(fg_p, t1);
        fg_verts += 4u;
    }
    flush_batches();

    c->r[1] += 32u;

#ifdef __vita__
    if (chars_drawn > 0 && g_vita_dir_ptr != nullptr && g_gp_len == 0u && ram_r32(gx + 1268u) == 0u) {
        g_font_pipe_epoch = g_vita_shadow_epoch;
        g_font_pipe_dir_ptr = g_vita_dir_ptr;
        g_font_pipe_sheet = cur_sheet;
        g_font_pipe_font = font;
    } else {
        g_font_pipe_dir_ptr = nullptr;
    }
#endif

    c->r[3] = 0x7Eu;
    hle_HSD_StateInvalidate(c);
    if (chars_drawn <= max_chars) {
        ram_w32(obj + 96u, 0xBF800000u); // -1.0f
    }
}
