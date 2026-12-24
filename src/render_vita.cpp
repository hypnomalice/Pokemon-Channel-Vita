// Native PS Vita vitaGL (SceGxm) renderer backend for gcn-recomp's gx::Batch pipeline.
// Uses a 640x528 EFB FBO (with EFB-to-texture blits for the in-game TV screen) and a
// per-TEV-key native Cg fragment shader generator for exact GameCube HSD rendering.
#include "runtime.h"
#include "gx/render.h"
#include <vitaGL.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace gx {

static constexpr int EFB_W = 640;
static constexpr int EFB_H = 528;
static constexpr int EFB_TEX_W = 960;
static constexpr int EFB_TEX_H = 544;

static std::atomic<uint32_t> g_present_count{0};
uint32_t present_count() { return g_present_count.load(std::memory_order_relaxed); }

static const char* kVitaVertCg = R"(
void main(
    float3 a_pos,
    float4 a_col0,
    float4 a_col1,
    float3 a_tex0,
    float3 a_tex1,
    float3 a_tex2,
    float3 a_tex3,
    uniform float4x4 u_proj,
    uniform float4 u_vp_a,
    uniform float4 u_vp_b,
    out float4 o_pos  : POSITION,
    out float4 o_col0 : COLOR0,
    out float4 o_col1 : COLOR1,
    out float2 o_uv0  : TEXCOORD0,
    out float2 o_uv1  : TEXCOORD1,
    out float2 o_uv2  : TEXCOORD2,
    out float2 o_uv3  : TEXCOORD3
) {
    float4 clip = mul(float4(a_pos, 1.0f), u_proj);
    float4 p;
    p.x = u_vp_a.x * clip.w + u_vp_a.y * clip.x;
    p.y = u_vp_a.z * clip.w + u_vp_a.w * clip.y;
    p.z = u_vp_b.x * clip.w + u_vp_b.y * clip.z;
    p.w = clip.w;
    o_pos  = float4(p.x, -p.y, p.z, p.w);
    o_col0 = a_col0;
    o_col1 = a_col1;
    o_uv0  = (a_tex0.z != 0.0f) ? (a_tex0.xy / a_tex0.z) : a_tex0.xy;
    o_uv1  = (a_tex1.z != 0.0f) ? (a_tex1.xy / a_tex1.z) : a_tex1.xy;
    o_uv2  = (a_tex2.z != 0.0f) ? (a_tex2.xy / a_tex2.z) : a_tex2.xy;
    o_uv3  = (a_tex3.z != 0.0f) ? (a_tex3.xy / a_tex3.z) : a_tex3.xy;
}
)";

static const char* kVitaGpuXfVertCg = R"(
float3 safe_norm(float3 v) {
    float d = dot(v, v);
    return (d > 1e-12f) ? (v * rsqrt(d)) : float3(0.0f, 0.0f, 1.0f);
}

float eval_light_factor(float attn_mode, float diff_mode, float3 vpos, float3 vnrm,
                        float4 lp, float4 ld, float4 lcos, float4 ldist) {
    float3 ldir;
    float a = 1.0f;
    if (attn_mode > 0.5f && attn_mode < 1.5f) {
        ldir = safe_norm(lp.xyz - vpos);
        float nd = dot(vnrm, ldir);
        float h = (nd >= 0.0f) ? max(0.0f, dot(vnrm, ld.xyz)) : 0.0f;
        float num = max(0.0f, lcos.x + lcos.y * h + lcos.z * h * h);
        float den = ldist.x + ldist.y * h + ldist.z * h * h;
        a = (abs(den) > 1e-12f) ? (num / den) : 0.0f;
    } else if (attn_mode > 2.5f) {
        float3 dv = lp.xyz - vpos;
        float dist2 = dot(dv, dv);
        float inv_d = (dist2 > 1e-12f) ? rsqrt(dist2) : 0.0f;
        float dist = dist2 * inv_d;
        ldir = (dist2 > 1e-12f) ? (dv * inv_d) : dv;
        float c = max(0.0f, dot(ldir, ld.xyz));
        float num = max(0.0f, lcos.x + lcos.y * c + lcos.z * c * c);
        float den = ldist.x + ldist.y * dist + ldist.z * dist2;
        a = (abs(den) > 1e-12f) ? (num / den) : 0.0f;
    } else {
        ldir = (lp.w > 0.5f) ? lp.xyz : safe_norm(lp.xyz - vpos);
    }
    float df = 1.0f;
    if (diff_mode > 0.5f && diff_mode < 1.5f) df = dot(ldir, vnrm);
    else if (diff_mode > 1.5f) df = max(0.0f, dot(ldir, vnrm));
    return a * df;
}

float2 eval_texgen(float4 tg, float4 m0, float4 m1, float4 m2,
                   float3 apos, float3 anrm, float2 u0, float2 u1, float2 u2, float2 u3) {
    if (tg.x < -0.5f) return float2(0.0f, 0.0f);
    float2 uv_src = u0;
    if (tg.x > 5.5f && tg.x < 6.5f) uv_src = u1;
    else if (tg.x > 6.5f && tg.x < 7.5f) uv_src = u2;
    else if (tg.x > 7.5f) uv_src = u3;
    if (tg.w > 0.5f) return uv_src;
    float4 src = float4(uv_src.x, uv_src.y, 1.0f, 1.0f);
    if (tg.x < 0.5f) src = float4(apos.x, apos.y, (tg.y > 0.5f) ? 1.0f : apos.z, 1.0f);
    else if (tg.x < 1.5f) src = float4(anrm.x, anrm.y, (tg.y > 0.5f) ? 1.0f : anrm.z, 1.0f);
    float s = dot(m0, src);
    float t = dot(m1, src);
    if (tg.z > 0.5f) {
        float q = dot(m2, src);
        if (abs(q) > 1e-8f) { s /= q; t /= q; }
    }
    return float2(s, t);
}

void main(
    float3 a_pos,
    float3 a_nrm,
    float4 a_col0,
    float4 a_col1,
    float2 a_uv0,
    float2 a_uv1,
    float2 a_uv2,
    float2 a_uv3,
    uniform float4x4 u_proj,
    uniform float4 u_vp_a,
    uniform float4 u_vp_b,
    uniform float4 u_pm[3],
    uniform float4 u_nm[3],
    uniform float4 u_mat[2],
    uniform float4 u_amb[2],
    uniform float4 u_cf[2],
    uniform float4 u_af[2],
    uniform float4 u_lattn,
    uniform float4 u_lp[4],
    uniform float4 u_lc[4],
    uniform float4 u_ld[4],
    uniform float4 u_lcos[4],
    uniform float4 u_ldist[4],
    uniform float4 u_lm[4],
    uniform float4 u_tg[4],
    uniform float4 u_tm[12],
    out float4 o_pos  : POSITION,
    out float4 o_col0 : COLOR0,
    out float4 o_col1 : COLOR1,
    out float2 o_uv0  : TEXCOORD0,
    out float2 o_uv1  : TEXCOORD1,
    out float2 o_uv2  : TEXCOORD2,
    out float2 o_uv3  : TEXCOORD3
) {
    float4 p4 = float4(a_pos, 1.0f);
    float3 vpos = float3(dot(u_pm[0], p4), dot(u_pm[1], p4), dot(u_pm[2], p4));
    float4 clip = mul(float4(vpos, 1.0f), u_proj);
    float4 p;
    p.x = u_vp_a.x * clip.w + u_vp_a.y * clip.x;
    p.y = u_vp_a.z * clip.w + u_vp_a.w * clip.y;
    p.z = u_vp_b.x * clip.w + u_vp_b.y * clip.z;
    p.w = clip.w;
    o_pos = float4(p.x, -p.y, p.z, p.w);

    float3 vnrm = float3(0.0f, 0.0f, 1.0f);
    if (u_nm[0].w > 0.5f) {
        vnrm = safe_norm(float3(dot(u_nm[0].xyz, a_nrm), dot(u_nm[1].xyz, a_nrm), dot(u_nm[2].xyz, a_nrm)));
    }

    float numcol = u_nm[1].w;
    float nlights = u_nm[2].w;

    // Channel 0
    if (numcol > 0.5f) {
        float4 mat0 = (u_cf[0].x > 0.5f) ? a_col0 : u_mat[0];
        float4 amb0 = (u_cf[0].y > 0.5f) ? a_col0 : u_amb[0];
        float3 rgb0 = mat0.rgb;
        if (u_cf[0].z > 0.5f) {
            float3 acc = amb0.rgb;
            if (nlights > 0.5f && u_lm[0].x > 0.5f) acc += eval_light_factor(u_lattn.x, u_cf[0].w, vpos, vnrm, u_lp[0], u_ld[0], u_lcos[0], u_ldist[0]) * u_lc[0].rgb;
            if (nlights > 1.5f && u_lm[1].x > 0.5f) acc += eval_light_factor(u_lattn.x, u_cf[0].w, vpos, vnrm, u_lp[1], u_ld[1], u_lcos[1], u_ldist[1]) * u_lc[1].rgb;
            if (nlights > 2.5f && u_lm[2].x > 0.5f) acc += eval_light_factor(u_lattn.x, u_cf[0].w, vpos, vnrm, u_lp[2], u_ld[2], u_lcos[2], u_ldist[2]) * u_lc[2].rgb;
            if (nlights > 3.5f && u_lm[3].x > 0.5f) acc += eval_light_factor(u_lattn.x, u_cf[0].w, vpos, vnrm, u_lp[3], u_ld[3], u_lcos[3], u_ldist[3]) * u_lc[3].rgb;
            rgb0 = mat0.rgb * saturate(acc);
        }
        float amat0 = (u_af[0].x > 0.5f) ? a_col0.a : u_mat[0].a;
        float aamb0 = (u_af[0].y > 0.5f) ? a_col0.a : u_amb[0].a;
        float al0 = amat0;
        if (u_af[0].z > 0.5f) {
            float acca = aamb0;
            if (nlights > 0.5f && u_lm[0].y > 0.5f) acca += eval_light_factor(u_lattn.y, u_af[0].w, vpos, vnrm, u_lp[0], u_ld[0], u_lcos[0], u_ldist[0]) * u_lc[0].a;
            if (nlights > 1.5f && u_lm[1].y > 0.5f) acca += eval_light_factor(u_lattn.y, u_af[0].w, vpos, vnrm, u_lp[1], u_ld[1], u_lcos[1], u_ldist[1]) * u_lc[1].a;
            if (nlights > 2.5f && u_lm[2].y > 0.5f) acca += eval_light_factor(u_lattn.y, u_af[0].w, vpos, vnrm, u_lp[2], u_ld[2], u_lcos[2], u_ldist[2]) * u_lc[2].a;
            if (nlights > 3.5f && u_lm[3].y > 0.5f) acca += eval_light_factor(u_lattn.y, u_af[0].w, vpos, vnrm, u_lp[3], u_ld[3], u_lcos[3], u_ldist[3]) * u_lc[3].a;
            al0 = amat0 * saturate(acca);
        }
        o_col0 = float4(rgb0, al0);
    } else {
        o_col0 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    // Channel 1
    if (numcol > 1.5f) {
        float4 mat1 = (u_cf[1].x > 0.5f) ? a_col1 : u_mat[1];
        float4 amb1 = (u_cf[1].y > 0.5f) ? a_col1 : u_amb[1];
        float3 rgb1 = mat1.rgb;
        if (u_cf[1].z > 0.5f) {
            float3 acc = amb1.rgb;
            if (nlights > 0.5f && u_lm[0].z > 0.5f) acc += eval_light_factor(u_lattn.z, u_cf[1].w, vpos, vnrm, u_lp[0], u_ld[0], u_lcos[0], u_ldist[0]) * u_lc[0].rgb;
            if (nlights > 1.5f && u_lm[1].z > 0.5f) acc += eval_light_factor(u_lattn.z, u_cf[1].w, vpos, vnrm, u_lp[1], u_ld[1], u_lcos[1], u_ldist[1]) * u_lc[1].rgb;
            if (nlights > 2.5f && u_lm[2].z > 0.5f) acc += eval_light_factor(u_lattn.z, u_cf[1].w, vpos, vnrm, u_lp[2], u_ld[2], u_lcos[2], u_ldist[2]) * u_lc[2].rgb;
            if (nlights > 3.5f && u_lm[3].z > 0.5f) acc += eval_light_factor(u_lattn.z, u_cf[1].w, vpos, vnrm, u_lp[3], u_ld[3], u_lcos[3], u_ldist[3]) * u_lc[3].rgb;
            rgb1 = mat1.rgb * saturate(acc);
        }
        float amat1 = (u_af[1].x > 0.5f) ? a_col1.a : u_mat[1].a;
        float aamb1 = (u_af[1].y > 0.5f) ? a_col1.a : u_amb[1].a;
        float al1 = amat1;
        if (u_af[1].z > 0.5f) {
            float acca = aamb1;
            if (nlights > 0.5f && u_lm[0].w > 0.5f) acca += eval_light_factor(u_lattn.w, u_af[1].w, vpos, vnrm, u_lp[0], u_ld[0], u_lcos[0], u_ldist[0]) * u_lc[0].a;
            if (nlights > 1.5f && u_lm[1].w > 0.5f) acca += eval_light_factor(u_lattn.w, u_af[1].w, vpos, vnrm, u_lp[1], u_ld[1], u_lcos[1], u_ldist[1]) * u_lc[1].a;
            if (nlights > 2.5f && u_lm[2].w > 0.5f) acca += eval_light_factor(u_lattn.w, u_af[1].w, vpos, vnrm, u_lp[2], u_ld[2], u_lcos[2], u_ldist[2]) * u_lc[2].a;
            if (nlights > 3.5f && u_lm[3].w > 0.5f) acca += eval_light_factor(u_lattn.w, u_af[1].w, vpos, vnrm, u_lp[3], u_ld[3], u_lcos[3], u_ldist[3]) * u_lc[3].a;
            al1 = amat1 * saturate(acca);
        }
        o_col1 = float4(rgb1, al1);
    } else {
        o_col1 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    o_uv0 = eval_texgen(u_tg[0], u_tm[0], u_tm[1], u_tm[2], a_pos, a_nrm, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv1 = eval_texgen(u_tg[1], u_tm[3], u_tm[4], u_tm[5], a_pos, a_nrm, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv2 = eval_texgen(u_tg[2], u_tm[6], u_tm[7], u_tm[8], a_pos, a_nrm, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv3 = eval_texgen(u_tg[3], u_tm[9], u_tm[10], u_tm[11], a_pos, a_nrm, a_uv0, a_uv1, a_uv2, a_uv3);
}
)";

struct VitaTevKey {
    uint32_t nstages = 1;
    uint32_t order[8] = {};
    uint32_t cenv[16] = {};
    uint32_t aenv[16] = {};
    uint32_t ksel_swap[8] = {};
    uint32_t alpha_func = 0x3F;
    uint8_t  slot_map[4] = {0xFF, 0xFF, 0xFF, 0xFF};

    bool operator==(const VitaTevKey& o) const {
        return memcmp(this, &o, sizeof(*this)) == 0;
    }
};

struct VitaTevKeyHash {
    size_t operator()(const VitaTevKey& k) const {
        const uint32_t* p = (const uint32_t*)&k;
        size_t h = 2166136261u;
        for (size_t i = 0; i < sizeof(k) / 4; i++) {
            h ^= p[i];
            h *= 16777619u;
        }
        return h;
    }
};

struct VitaProg {
    GLuint prog = 0;
    GLint u_proj = -1, u_vp_a = -1, u_vp_b = -1;
    GLint u_reg[4] = {-1, -1, -1, -1};
    GLint u_kstage[16];
    GLint u_alpharef = -1;
    // GPU-XF vertex uniforms (valid when prog uses g_vs_xf)
    GLint u_pm = -1, u_nm = -1, u_mat = -1, u_amb = -1, u_cf = -1, u_af = -1, u_lattn = -1;
    GLint u_lp = -1, u_lc = -1, u_ld = -1, u_lcos = -1, u_ldist = -1, u_lm = -1;
    GLint u_tg = -1, u_tm = -1;
    uint8_t slot_map[4] = {0xFF, 0xFF, 0xFF, 0xFF};
    uint32_t nstages = 1;
};

struct VitaStaticMesh {
    GLuint vbo = 0;
    GLuint ibo = 0;
    uint32_t index_count = 0;
};

struct VitaTex {
    GLuint gl_id = 0;
    GLuint fbo_id = 0;
    uint32_t w = 0, h = 0;
    uint8_t wrap_s = 0xFF;
    uint8_t wrap_t = 0xFF;
};

struct VitaVert {
    float pos[3];
    uint8_t col0[4];
    uint8_t col1[4];
    float tex[4][3];
};

static const char* kBlitVertCg = R"(
void main(
    float2 a_pos,
    float2 a_uv,
    out float4 o_pos : POSITION,
    out float2 o_uv  : TEXCOORD0
) {
    o_pos = float4(a_pos, 0.0f, 1.0f);
    o_uv  = a_uv;
}
)";

static const char* kBlitFragCg = R"(
float4 main(
    float2 v_uv : TEXCOORD0,
    uniform sampler2D u_tex : TEXUNIT0
) : COLOR {
    return float4(tex2D(u_tex, v_uv).rgb, 1.0f);
}
)";

static GLuint g_vs = 0;
static GLuint g_vs_xf = 0;
static GLuint g_blit_prog = 0;
static GLuint g_blit_vbo = 0;
static GLuint g_vbo = 0;
static GLuint g_white_tex = 0;
static GLuint g_efb_fbo = 0;
static GLuint g_efb_tex = 0;
static GLuint g_efb_depth = 0;
static std::unordered_map<VitaTevKey, VitaProg, VitaTevKeyHash> g_progs;
static std::unordered_map<VitaTevKey, VitaProg, VitaTevKeyHash> g_progs_xf;
static std::unordered_map<uint32_t, VitaTex> g_textures;
static std::unordered_map<uint32_t, VitaStaticMesh> g_static_meshes;
static std::vector<uint16_t> g_idx16;
static uint32_t g_last_disp_w = 640;
static uint32_t g_last_disp_h = 448;

struct VitaRenderProfile {
    double vbuf_ms = 0;
    double draw_ms = 0;
    double swap_ms = 0;
};
VitaRenderProfile g_vita_rprof;

static const GLenum kDepthFunc[8] = {
    GL_NEVER, GL_LESS, GL_EQUAL, GL_LEQUAL,
    GL_GREATER, GL_NOTEQUAL, GL_GEQUAL, GL_ALWAYS
};
static const GLenum kBlendSrc[8] = {
    GL_ZERO, GL_ONE, GL_DST_COLOR, GL_ONE_MINUS_DST_COLOR,
    GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA
};
static const GLenum kBlendDst[8] = {
    GL_ZERO, GL_ONE, GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR,
    GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA
};
static const GLenum kWrapMode[4] = { GL_CLAMP_TO_EDGE, GL_REPEAT, GL_MIRRORED_REPEAT, GL_REPEAT };

static inline int sx11(uint32_t v) {
    int x = (int)(v & 0x7FF);
    return (x & 0x400) ? (x - 0x800) : x;
}

static void appendf(std::string& s, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    s += buf;
}

static std::string cg_swizzle(const VitaTevKey& k, uint32_t tab) {
    static const char ch[4] = {'r', 'g', 'b', 'a'};
    uint32_t k0 = k.ksel_swap[2 * tab] & 15;
    uint32_t k1 = k.ksel_swap[2 * tab + 1] & 15;
    char out[5] = { ch[k0 & 3], ch[(k0 >> 2) & 3], ch[k1 & 3], ch[(k1 >> 2) & 3], 0 };
    return std::string(out);
}

static VitaTevKey make_vita_tev_key(const PixelState& st) {
    VitaTevKey k{};
    k.slot_map[0] = k.slot_map[1] = k.slot_map[2] = k.slot_map[3] = 0xFF;

    const uint32_t* bp = st.bp;
    uint32_t nstages = ((bp[0x00] >> 10) & 15) + 1;
    k.nstages = nstages;

    uint32_t swaps = 0;
    int next_slot = 0;
    for (uint32_t s = 0; s < nstages; s++) {
        uint32_t ord = (bp[0x28 + s / 2] >> ((s & 1) * 12)) & 0xFFF;
        k.order[s / 2] |= ord << ((s & 1) * 12);
        k.cenv[s] = bp[0xC0 + 2 * s];
        k.aenv[s] = bp[0xC1 + 2 * s];
        swaps |= (1u << (k.aenv[s] & 3)) | (1u << ((k.aenv[s] >> 2) & 3));
        if (ord & 0x40) {
            uint8_t map = (uint8_t)(ord & 7);
            bool found = false;
            for (int u = 0; u < next_slot; u++) {
                if (k.slot_map[u] == map) { found = true; break; }
            }
            if (!found && next_slot < 4) {
                k.slot_map[next_slot++] = map;
            }
        }
    }
    for (int i = 0; i < 8; i++) {
        k.ksel_swap[i] = ((swaps >> (i / 2)) & 1) ? (bp[0xF6 + i] & 15) : 0;
    }

    uint32_t af = (bp[0xF3] >> 16) & 0xFF;
    uint32_t f0 = af & 7, f1 = (af >> 3) & 7, logic = (af >> 6) & 3;
    int c0 = (f0 == 7) ? 1 : (f0 == 0) ? 0 : -1;
    int c1 = (f1 == 7) ? 1 : (f1 == 0) ? 0 : -1;
    bool always_pass = false;
    if (logic == 0) always_pass = (c0 == 1 && c1 == 1);
    else if (logic == 1) always_pass = (c0 == 1 || c1 == 1);
    else if (c0 >= 0 && c1 >= 0) always_pass = (logic == 2) ? (c0 != c1) : (c0 == c1);
    k.alpha_func = always_pass ? 0x3F : af;
    return k;
}

static std::string gen_vita_cg_frag(const VitaTevKey& k) {
    static const char* kColorIn[16] = {
        "prev.rgb", "prev.aaa", "c0.rgb", "c0.aaa",
        "c1.rgb", "c1.aaa", "c2.rgb", "c2.aaa",
        "tex.rgb", "tex.aaa", "ras.rgb", "ras.aaa",
        "float3(1.0f,1.0f,1.0f)", "float3(0.5f,0.5f,0.5f)", "konst.rgb", "float3(0.0f,0.0f,0.0f)"
    };
    static const char* kAlphaIn[8] = {
        "prev.a", "c0.a", "c1.a", "c2.a", "tex.a", "ras.a", "konst.a", "0.0f"
    };
    static const char* kDest[4] = {"prev", "c0", "c1", "c2"};

    std::string s;
    s.reserve(4096);
    s += "float4 main(\n";
    s += "    float4 v_col0 : COLOR0,\n";
    s += "    float4 v_col1 : COLOR1,\n";
    s += "    float2 v_uv0  : TEXCOORD0,\n";
    s += "    float2 v_uv1  : TEXCOORD1,\n";
    s += "    float2 v_uv2  : TEXCOORD2,\n";
    s += "    float2 v_uv3  : TEXCOORD3,\n";
    for (int u = 0; u < 4; u++) {
        if (k.slot_map[u] != 0xFF) {
            appendf(s, "    uniform sampler2D u_tex%d : TEXUNIT%d,\n", u, u);
        }
    }
    s += "    uniform float4 u_reg0,\n";
    s += "    uniform float4 u_reg1,\n";
    s += "    uniform float4 u_reg2,\n";
    s += "    uniform float4 u_reg3,\n";
    for (uint32_t st = 0; st < k.nstages; st++) {
        appendf(s, "    uniform float4 u_k%u,\n", st);
    }
    s += "    uniform float4 u_alpharef\n";
    s += ") : COLOR {\n";
    s += "    float4 prev = u_reg0;\n";
    s += "    float4 c0   = u_reg1;\n";
    s += "    float4 c1   = u_reg2;\n";
    s += "    float4 c2   = u_reg3;\n";
    s += "    float4 tex  = float4(1.0f, 1.0f, 1.0f, 1.0f);\n";
    s += "    float4 ras  = float4(0.0f, 0.0f, 0.0f, 0.0f);\n";
    s += "    float4 konst = float4(1.0f, 1.0f, 1.0f, 1.0f);\n";

    static const char* kBiasStr[3]  = {"", " + 0.5f", " - 0.5f"};
    static const char* kScaleStr[4] = {"", " * 2.0f", " * 4.0f", " * 0.5f"};

    for (uint32_t st = 0; st < k.nstages; st++) {
        uint32_t ord = (k.order[st / 2] >> ((st & 1) * 12)) & 0xFFF;
        uint32_t map = ord & 7;
        uint32_t coord = (ord >> 3) & 7;
        bool tex_en = (ord >> 6) & 1;
        uint32_t chan = (ord >> 7) & 7;
        uint32_t cenv = k.cenv[st], aenv = k.aenv[st];

        s += "    {\n";
        if (tex_en) {
            int slot = 0;
            for (int u = 0; u < 4; u++) {
                if (k.slot_map[u] == map) { slot = u; break; }
            }
            uint32_t uv_idx = (coord < 4) ? coord : 0;
            std::string tsw = cg_swizzle(k, (aenv >> 2) & 3);
            appendf(s, "        tex = tex2D(u_tex%d, v_uv%u).%s;\n", slot, uv_idx, tsw.c_str());
        } else {
            s += "        tex = float4(1.0f, 1.0f, 1.0f, 1.0f);\n";
        }

        std::string rsw = cg_swizzle(k, aenv & 3);
        if (chan == 0) appendf(s, "        ras = v_col0.%s;\n", rsw.c_str());
        else if (chan == 1) appendf(s, "        ras = v_col1.%s;\n", rsw.c_str());
        else s += "        ras = float4(0.0f, 0.0f, 0.0f, 0.0f);\n";

        appendf(s, "        konst = u_k%u;\n", st);

        // Color combiner
        {
            uint32_t d = cenv & 15, c = (cenv >> 4) & 15, b = (cenv >> 8) & 15, a = (cenv >> 12) & 15;
            uint32_t bias = (cenv >> 16) & 3, op = (cenv >> 18) & 1, clamp = (cenv >> 19) & 1;
            uint32_t scale = (cenv >> 20) & 3, dest = (cenv >> 22) & 3;
            appendf(s, "        float3 ca = saturate(%s), cb = saturate(%s), cc = saturate(%s), cd = %s;\n",
                    kColorIn[a], kColorIn[b], kColorIn[c], kColorIn[d]);
            if (bias != 3) {
                appendf(s, "        float3 cr = (cd %c lerp(ca, cb, cc)%s)%s;\n",
                        op ? '-' : '+', kBiasStr[bias], kScaleStr[scale]);
            } else {
                uint32_t mode = (scale << 1) | op;
                switch (mode) {
                case 0: s += "        float3 cr = cd + ((ca.r > cb.r) ? cc : float3(0.0f,0.0f,0.0f));\n"; break;
                case 1: s += "        float3 cr = cd + ((abs(ca.r - cb.r) < 0.002f) ? cc : float3(0.0f,0.0f,0.0f));\n"; break;
                case 6: s += "        float3 cr = cd + float3(ca.r > cb.r, ca.g > cb.g, ca.b > cb.b) * cc;\n"; break;
                case 7: s += "        float3 cr = cd + float3(abs(ca.r-cb.r)<0.002f, abs(ca.g-cb.g)<0.002f, abs(ca.b-cb.b)<0.002f) * cc;\n"; break;
                default: s += "        float3 cr = cd + ((ca.r > cb.r) ? cc : float3(0.0f,0.0f,0.0f));\n"; break;
                }
            }
            if (clamp) appendf(s, "        %s.rgb = saturate(cr);\n", kDest[dest]);
            else appendf(s, "        %s.rgb = clamp(cr, -4.0f, 4.0f);\n", kDest[dest]);
        }

        // Alpha combiner
        {
            uint32_t d = (aenv >> 4) & 7, c = (aenv >> 7) & 7, b = (aenv >> 10) & 7, a = (aenv >> 13) & 7;
            uint32_t bias = (aenv >> 16) & 3, op = (aenv >> 18) & 1, clamp = (aenv >> 19) & 1;
            uint32_t scale = (aenv >> 20) & 3, dest = (aenv >> 22) & 3;
            appendf(s, "        float aa = saturate(%s), ab = saturate(%s), ac = saturate(%s), ad = %s;\n",
                    kAlphaIn[a], kAlphaIn[b], kAlphaIn[c], kAlphaIn[d]);
            if (bias != 3) {
                appendf(s, "        float ar = (ad %c lerp(aa, ab, ac)%s)%s;\n",
                        op ? '-' : '+', kBiasStr[bias], kScaleStr[scale]);
            } else {
                uint32_t mode = (scale << 1) | op;
                if (mode & 1) s += "        float ar = ad + ((abs(aa - ab) < 0.002f) ? ac : 0.0f);\n";
                else          s += "        float ar = ad + ((aa > ab) ? ac : 0.0f);\n";
            }
            if (clamp) appendf(s, "        %s.a = saturate(ar);\n", kDest[dest]);
            else appendf(s, "        %s.a = clamp(ar, -4.0f, 4.0f);\n", kDest[dest]);
        }
        s += "    }\n";
    }

    s += "    float4 outc = saturate(prev);\n";

    // Alpha compare (bp[0xF3])
    if (k.alpha_func != 0x3F) {
        static const char* kCmp[8] = {
            "false",
            "(outc.a < %s - 0.002f)",
            "(abs(outc.a - %s) <= 0.002f)",
            "(outc.a <= %s + 0.002f)",
            "(outc.a > %s + 0.002f)",
            "(abs(outc.a - %s) > 0.002f)",
            "(outc.a >= %s - 0.002f)",
            "true"
        };
        static const char* kLogic[4] = {"&&", "||", "!=", "=="};
        uint32_t f0 = k.alpha_func & 7, f1 = (k.alpha_func >> 3) & 7, logic = (k.alpha_func >> 6) & 3;
        char c0s[64], c1s[64];
        snprintf(c0s, sizeof(c0s), kCmp[f0], "u_alpharef.x");
        snprintf(c1s, sizeof(c1s), kCmp[f1], "u_alpharef.y");
        appendf(s, "    if (!(%s %s %s)) discard;\n", c0s, kLogic[logic], c1s);
    }

    s += "    return outc;\n";
    s += "}\n";
    return s;
}

static GLuint compile_cg(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    GLint len = (GLint)strlen(src);
    glShaderSource(s, 1, &src, &len);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        memset(log, 0, sizeof(log));
        glGetShaderInfoLog(s, sizeof(log) - 1, nullptr, log);
        fprintf(stderr, "[render_vita] shader compile failed (0x%X): %s\n", type, log);
    }
    return s;
}

static const VitaProg& get_or_build_prog(const VitaTevKey& k, bool use_xf) {
    auto& tbl = use_xf ? g_progs_xf : g_progs;
    auto it = tbl.find(k);
    if (it != tbl.end()) return it->second;

    std::string fsrc = gen_vita_cg_frag(k);
    GLuint fs = compile_cg(GL_CG_FRAGMENT_SHADER_EXT, fsrc.c_str());
    GLuint p = glCreateProgram();
    glAttachShader(p, use_xf ? g_vs_xf : g_vs);
    glAttachShader(p, fs);
    if (use_xf) {
        glBindAttribLocation(p, 0, "a_pos");
        glBindAttribLocation(p, 1, "a_nrm");
        glBindAttribLocation(p, 2, "a_col0");
        glBindAttribLocation(p, 3, "a_col1");
        glBindAttribLocation(p, 4, "a_uv0");
        glBindAttribLocation(p, 5, "a_uv1");
        glBindAttribLocation(p, 6, "a_uv2");
        glBindAttribLocation(p, 7, "a_uv3");
    } else {
        glBindAttribLocation(p, 0, "a_pos");
        glBindAttribLocation(p, 1, "a_col0");
        glBindAttribLocation(p, 2, "a_col1");
        glBindAttribLocation(p, 3, "a_tex0");
        glBindAttribLocation(p, 4, "a_tex1");
        glBindAttribLocation(p, 5, "a_tex2");
        glBindAttribLocation(p, 6, "a_tex3");
    }
    glLinkProgram(p);
    GLint linked = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024];
        memset(log, 0, sizeof(log));
        glGetProgramInfoLog(p, sizeof(log) - 1, nullptr, log);
        fprintf(stderr, "[render_vita] prog link failed (xf=%d nstages=%u): %s\n", (int)use_xf, k.nstages, log);
    }
    glDeleteShader(fs);

    VitaProg vp;
    vp.prog = p;
    vp.nstages = k.nstages;
    memcpy(vp.slot_map, k.slot_map, 4);
    vp.u_proj = glGetUniformLocation(p, "u_proj");
    vp.u_vp_a = glGetUniformLocation(p, "u_vp_a");
    vp.u_vp_b = glGetUniformLocation(p, "u_vp_b");
    vp.u_alpharef = glGetUniformLocation(p, "u_alpharef");
    if (use_xf) {
        vp.u_pm    = glGetUniformLocation(p, "u_pm");
        vp.u_nm    = glGetUniformLocation(p, "u_nm");
        vp.u_mat   = glGetUniformLocation(p, "u_mat");
        vp.u_amb   = glGetUniformLocation(p, "u_amb");
        vp.u_cf    = glGetUniformLocation(p, "u_cf");
        vp.u_af    = glGetUniformLocation(p, "u_af");
        vp.u_lattn = glGetUniformLocation(p, "u_lattn");
        vp.u_lp    = glGetUniformLocation(p, "u_lp");
        vp.u_lc    = glGetUniformLocation(p, "u_lc");
        vp.u_ld    = glGetUniformLocation(p, "u_ld");
        vp.u_lcos  = glGetUniformLocation(p, "u_lcos");
        vp.u_ldist = glGetUniformLocation(p, "u_ldist");
        vp.u_lm    = glGetUniformLocation(p, "u_lm");
        vp.u_tg    = glGetUniformLocation(p, "u_tg");
        vp.u_tm    = glGetUniformLocation(p, "u_tm");
    }
    for (int i = 0; i < 4; i++) {
        char nm[16];
        snprintf(nm, sizeof(nm), "u_reg%d", i);
        vp.u_reg[i] = glGetUniformLocation(p, nm);
    }
    for (int i = 0; i < 16; i++) {
        if ((uint32_t)i < k.nstages) {
            char nm[16];
            snprintf(nm, sizeof(nm), "u_k%d", i);
            vp.u_kstage[i] = glGetUniformLocation(p, nm);
        } else {
            vp.u_kstage[i] = -1;
        }
    }

    auto res = tbl.emplace(k, vp);
    if (tbl.size() <= 20 || tbl.size() % 16 == 0) {
        fprintf(stderr, "[render_vita] compiled TEV%s prog #%u (stages=%u)\n",
                use_xf ? "-XF" : "", (unsigned)tbl.size(), k.nstages);
    }
    return res.first->second;
}

bool vita_render_init() {
    vglInitWithCustomSizes(
            0x200000,          // 2 MB circular/legacy pool
            960, 544,          // native Vita resolution
            16 * 1024 * 1024,  // 16 MB RAM pool
            32 * 1024 * 1024,  // 32 MB CDRAM/VRAM pool (leaves plenty for SceShell)
            0,                 // 0 phycont (kept free for SceAvPlayer)
            0,                 // 0 cdlg
            SCE_GXM_MULTISAMPLE_NONE);
    vglWaitVblankStart(GL_FALSE);

    g_vs = compile_cg(GL_CG_VERTEX_SHADER_EXT, kVitaVertCg);
    g_vs_xf = compile_cg(GL_CG_VERTEX_SHADER_EXT, kVitaGpuXfVertCg);
    {
        GLuint bvs = compile_cg(GL_CG_VERTEX_SHADER_EXT, kBlitVertCg);
        GLuint bfs = compile_cg(GL_CG_FRAGMENT_SHADER_EXT, kBlitFragCg);
        g_blit_prog = glCreateProgram();
        glAttachShader(g_blit_prog, bvs);
        glAttachShader(g_blit_prog, bfs);
        glBindAttribLocation(g_blit_prog, 0, "a_pos");
        glBindAttribLocation(g_blit_prog, 1, "a_uv");
        glLinkProgram(g_blit_prog);
        glDeleteShader(bvs);
        glDeleteShader(bfs);
        glGenBuffers(1, &g_blit_vbo);
    }
    glGenBuffers(1, &g_vbo);

    // 1x1 white fallback texture
    uint32_t white_px = 0xFFFFFFFFu;
    glGenTextures(1, &g_white_tex);
    glBindTexture(GL_TEXTURE_2D, g_white_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, &white_px);

    // Create native 960x544 EFB FBO (color + 24-bit depth) for crisp 16:9 Vita rendering & TV copies
    glGenTextures(1, &g_efb_tex);
    glBindTexture(GL_TEXTURE_2D, g_efb_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, EFB_TEX_W, EFB_TEX_H, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);

    glGenRenderbuffers(1, &g_efb_depth);
    glBindRenderbuffer(GL_RENDERBUFFER, g_efb_depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, EFB_TEX_W, EFB_TEX_H);

    glGenFramebuffers(1, &g_efb_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, g_efb_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_efb_tex, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, g_efb_depth);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClearDepthf(1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    vglSwapBuffers(GL_FALSE);
    fprintf(stderr, "[render_vita] vitaGL initialized (960x544, 640x528 EFB FBO + per-key Cg TEV)\n");
    return true;
}

void vita_render_idle_swap() {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    vglSwapBuffers(GL_FALSE);
}

static void upload_textures(const Batch& b) {
    for (const auto& td : b.new_textures) {
        if (!td || td->levels.empty() || td->levels[0].empty()) continue;
        auto& vt = g_textures[td->id];
        if (!vt.gl_id) glGenTextures(1, &vt.gl_id);
        vt.w = td->width;
        vt.h = td->height;
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, vt.gl_id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        vt.wrap_s = 0;
        vt.wrap_t = 0;
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)td->width, (GLsizei)td->height,
                     0, GL_RGBA, GL_UNSIGNED_BYTE, td->levels[0].data());
        // Free CPU-side RGBA8 pixel memory immediately now that it lives in GPU VRAM
        std::vector<std::vector<uint32_t>>().swap(td->levels);
    }
}

static void free_dead_textures(const Batch& b) {
    for (uint32_t id : b.dead_textures) {
        auto it = g_textures.find(id);
        if (it != g_textures.end()) {
            if (it->second.fbo_id) glDeleteFramebuffers(1, &it->second.fbo_id);
            if (it->second.gl_id) glDeleteTextures(1, &it->second.gl_id);
            g_textures.erase(it);
        }
    }
}

static void upload_static_meshes(const Batch& b) {
    for (const auto& up : b.new_meshes) {
        if (up.mesh_id == 0 || up.verts.empty() || up.indices.empty()) continue;
        auto& sm = g_static_meshes[up.mesh_id];
        if (!sm.vbo) glGenBuffers(1, &sm.vbo);
        if (!sm.ibo) glGenBuffers(1, &sm.ibo);
        sm.index_count = (uint32_t)up.indices.size();
        glBindBuffer(GL_ARRAY_BUFFER, sm.vbo);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(up.verts.size() * sizeof(RawGpuVertex)),
                     up.verts.data(), GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, sm.ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(up.indices.size() * sizeof(uint16_t)),
                     up.indices.data(), GL_STATIC_DRAW);
    }
    if (!b.new_meshes.empty()) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
        glBindBuffer(GL_ARRAY_BUFFER, g_vbo);
    }
}

static void free_dead_meshes(const Batch& b) {
    for (uint32_t id : b.dead_meshes) {
        auto it = g_static_meshes.find(id);
        if (it != g_static_meshes.end()) {
            if (it->second.vbo) glDeleteBuffers(1, &it->second.vbo);
            if (it->second.ibo) glDeleteBuffers(1, &it->second.ibo);
            g_static_meshes.erase(it);
        }
    }
}

static void eval_stage_konst(const uint32_t* bp, const float kon[4][4], int st, float out[4]) {
    static const float frac[8] = {
        1.0f, 223.0f / 255.0f, 191.0f / 255.0f, 159.0f / 255.0f,
        128.0f / 255.0f, 96.0f / 255.0f, 64.0f / 255.0f, 32.0f / 255.0f
    };
    const uint32_t ks = bp[0xF6 + st / 2] >> (10 * (st & 1));
    const uint32_t kc = (ks >> 4) & 31;
    const uint32_t ka = (ks >> 9) & 31;
    if (kc < 8) {
        out[0] = out[1] = out[2] = frac[kc];
    } else if (kc >= 12 && kc <= 15) {
        out[0] = kon[kc - 12][0]; out[1] = kon[kc - 12][1]; out[2] = kon[kc - 12][2];
    } else if (kc >= 16) {
        float v = kon[(kc - 16) & 3][(kc - 16) >> 2];
        out[0] = out[1] = out[2] = v;
    } else {
        out[0] = out[1] = out[2] = 1.0f;
    }
    if (ka < 8) out[3] = frac[ka];
    else if (ka >= 16) out[3] = kon[(ka - 16) & 3][(ka - 16) >> 2];
    else out[3] = 1.0f;
}

static GLuint g_bound_prog = 0;
static uint32_t g_cur_zm = ~0u;
static uint32_t g_cur_bm = ~0u;
static uint32_t g_cur_cull_key = ~0u;
static int g_cur_2d_clip = -1;
static GLuint g_cur_tex[4] = {0, 0, 0, 0};
static bool g_u_valid = false;
static float g_u_wx = 1.0f;
static float g_u_proj[7] = {};
static float g_u_vp[6] = {};
static int g_u_xoff = -1, g_u_yoff = -1;
static uint32_t g_u_reg[4][2] = {};
static uint32_t g_u_konst[4][2] = {};
static uint32_t g_u_ksel[8] = {};
static uint32_t g_u_af = ~0u;
static bool g_last_tev_valid = false;
static bool g_last_tev_xf = false;
static VitaTevKey g_last_tev_key{};
static const VitaProg* g_last_prog = nullptr;
static uint32_t g_last_xf_idx = ~0u;
static bool g_u_xf_valid = false;

static void reset_gl_cache() {
    g_bound_prog = 0;
    g_cur_zm = ~0u;
    g_cur_bm = ~0u;
    g_cur_cull_key = ~0u;
    g_cur_2d_clip = -1;
    g_cur_tex[0] = g_cur_tex[1] = g_cur_tex[2] = g_cur_tex[3] = 0;
    g_u_valid = false;
    g_u_xf_valid = false;
    g_last_xf_idx = ~0u;
    g_last_tev_valid = false;
    g_last_prog = nullptr;
}

static const VitaProg& apply_gx_state(const PixelState& st, int prim, bool use_xf) {
    const uint32_t* bp = st.bp;
    const VitaTevKey key = make_vita_tev_key(st);
    const VitaProg* pr_ptr = nullptr;
    if (g_last_tev_valid && g_last_tev_xf == use_xf && g_last_prog && key == g_last_tev_key) {
        pr_ptr = g_last_prog;
    } else {
        pr_ptr = &get_or_build_prog(key, use_xf);
        g_last_tev_key = key;
        g_last_tev_xf = use_xf;
        g_last_prog = pr_ptr;
        g_last_tev_valid = true;
    }
    const VitaProg& pr = *pr_ptr;

    if (pr.prog != g_bound_prog) {
        glUseProgram(pr.prog);
        g_bound_prog = pr.prog;
        g_u_valid = false;
        g_u_xf_valid = false;
    }

    const bool main_vp = (fabsf(st.viewport[0]) >= 300.0f);
    const bool is_2d = ((int)st.proj[6] != 0);
    const bool is_2d_untex_fade = (is_2d && st.tex_id[0] == 0);
    // True 16:9 widescreen for native Vita 960x544 (4:3 / (960/544) = 0.7555556).
    // Keep untextured 2D full-screen fade curtains & off-screen 4:3 TV passes at 1.0f.
    const float wx = (main_vp && !is_2d_untex_fade) ? ((4.0f / 3.0f) / (960.0f / 544.0f)) : 1.0f;
    // Clip textured 2D UI to the 4:3 HUD zone [117..843] so parked off-screen sprites (like
    // transition Pokeballs) never peek in at the 16:9 edges while 3D fills all 960x544!
    const int clip_2d = (main_vp && is_2d && !is_2d_untex_fade) ? 1 : 0;
    if (clip_2d != g_cur_2d_clip) {
        if (clip_2d) {
            glEnable(GL_SCISSOR_TEST);
            glScissor(117, 0, 726, EFB_TEX_H);
        } else {
            glDisable(GL_SCISSOR_TEST);
        }
        g_cur_2d_clip = clip_2d;
    }
    if (!g_u_valid || wx != g_u_wx || memcmp(g_u_proj, st.proj, sizeof(g_u_proj)) != 0) {
        const float* p = st.proj;
        float P[16] = {};
        if ((int)p[6] == 0) {
            P[0] = p[0] * wx; P[8] = p[1] * wx; P[5] = p[2]; P[9] = p[3]; P[10] = p[4]; P[14] = p[5]; P[11] = -1.0f;
        } else {
            P[0] = p[0] * wx; P[12] = p[1] * wx; P[5] = p[2]; P[13] = p[3]; P[10] = p[4]; P[14] = p[5]; P[15] = 1.0f;
        }
        glUniformMatrix4fv(pr.u_proj, 1, GL_FALSE, P);
        memcpy(g_u_proj, st.proj, sizeof(g_u_proj));
        g_u_wx = wx;
    }

    // Exact GX viewport into 640x528 EFB (matches render_gl.cpp bit-for-bit!)
    int xoff = (int)(bp[0x59] & 0x3FF) * 2;
    int yoff = (int)((bp[0x59] >> 10) & 0x3FF) * 2;
    if (!g_u_valid || xoff != g_u_xoff || yoff != g_u_yoff ||
        memcmp(g_u_vp, st.viewport, sizeof(g_u_vp)) != 0) {
        const float* vp = st.viewport;
        float vfar = std::min(vp[5], 16777215.0f);
        glUniform4f(pr.u_vp_a,
                    2.0f * (vp[3] - xoff) / (float)EFB_W - 1.0f,
                    2.0f * vp[0] / (float)EFB_W,
                    2.0f * (vp[4] - yoff) / (float)EFB_H - 1.0f,
                    2.0f * vp[1] / (float)EFB_H);
        glUniform4f(pr.u_vp_b,
                    2.0f * vfar / 16777215.0f - 1.0f,
                    2.0f * vp[2] / 16777215.0f,
                    0.0f, 0.0f);
        memcpy(g_u_vp, st.viewport, sizeof(g_u_vp));
        g_u_xoff = xoff;
        g_u_yoff = yoff;
    }

    // Depth state (bp[0x40])
    uint32_t zm = bp[0x40] & 0x1F;
    if (zm != g_cur_zm) {
        if (zm & 1) {
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(kDepthFunc[(zm >> 1) & 7]);
        } else {
            glDisable(GL_DEPTH_TEST);
        }
        glDepthMask((zm >> 4) & 1 ? GL_TRUE : GL_FALSE);
        g_cur_zm = zm;
    }

    // Blend state (bp[0x41])
    uint32_t bm = bp[0x41] & 0xFFF;
    if (bm != g_cur_bm) {
        bool blend = bm & 1;
        bool sub = (bm >> 11) & 1;
        if (sub) {
            glEnable(GL_BLEND);
            glBlendEquation(GL_FUNC_REVERSE_SUBTRACT);
            glBlendFunc(GL_ONE, GL_ONE);
        } else if (blend) {
            glEnable(GL_BLEND);
            glBlendEquation(GL_FUNC_ADD);
            glBlendFunc(kBlendSrc[(bm >> 8) & 7], kBlendDst[(bm >> 5) & 7]);
        } else {
            glDisable(GL_BLEND);
        }
        GLboolean cw = (bm >> 3) & 1 ? GL_TRUE : GL_FALSE;
        glColorMask(cw, cw, cw, GL_TRUE);
        g_cur_bm = bm;
    }

    // Cull mode (bp[0x00] bits 14..15)
    uint32_t cull = (bp[0x00] >> 14) & 3;
    uint32_t cull_key = ((uint32_t)prim << 2) | cull;
    if (cull_key != g_cur_cull_key) {
        if (prim == 0 && cull != 0) {
            glEnable(GL_CULL_FACE);
            glCullFace(cull == 1 ? GL_FRONT : cull == 2 ? GL_BACK : GL_FRONT_AND_BACK);
        } else {
            glDisable(GL_CULL_FACE);
        }
        g_cur_cull_key = cull_key;
    }

    // Bind textures for each active slot
    for (int u = 0; u < 4; u++) {
        uint8_t map = pr.slot_map[u];
        if (map == 0xFF) continue;
        uint32_t tid = st.tex_id[map];
        auto it = (tid != 0) ? g_textures.find(tid) : g_textures.end();
        if (it != g_textures.end() && it->second.gl_id) {
            VitaTex& vt = it->second;
            uint32_t mode0 = bp[(map < 4 ? 0x80 : 0xA0) + (map & 3)];
            uint8_t ws = (uint8_t)(mode0 & 3);
            uint8_t wt = (uint8_t)((mode0 >> 2) & 3);
            if (g_cur_tex[u] != vt.gl_id || vt.wrap_s != ws || vt.wrap_t != wt) {
                glActiveTexture(GL_TEXTURE0 + u);
                if (g_cur_tex[u] != vt.gl_id) {
                    glBindTexture(GL_TEXTURE_2D, vt.gl_id);
                    g_cur_tex[u] = vt.gl_id;
                }
                if (vt.wrap_s != ws) {
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, kWrapMode[ws]);
                    vt.wrap_s = ws;
                }
                if (vt.wrap_t != wt) {
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, kWrapMode[wt]);
                    vt.wrap_t = wt;
                }
            }
        } else {
            if (g_cur_tex[u] != g_white_tex) {
                glActiveTexture(GL_TEXTURE0 + u);
                glBindTexture(GL_TEXTURE_2D, g_white_tex);
                g_cur_tex[u] = g_white_tex;
            }
        }
    }

    // TEV registers & per-stage konsts (only upload changed uniforms!)
    for (int r = 0; r < 4; r++) {
        uint32_t ra = st.tev_reg[r][0], bg = st.tev_reg[r][1];
        if (pr.u_reg[r] >= 0 && (!g_u_valid || ra != g_u_reg[r][0] || bg != g_u_reg[r][1])) {
            glUniform4f(pr.u_reg[r],
                        sx11(ra) / 255.0f,
                        sx11(bg >> 12) / 255.0f,
                        sx11(bg) / 255.0f,
                        sx11(ra >> 12) / 255.0f);
            g_u_reg[r][0] = ra;
            g_u_reg[r][1] = bg;
        }
    }
    bool konst_dirty = !g_u_valid ||
                       memcmp(g_u_konst, st.tev_konst, sizeof(g_u_konst)) != 0 ||
                       memcmp(g_u_ksel, bp + 0xF6, sizeof(g_u_ksel)) != 0;
    if (konst_dirty) {
        float kon[4][4];
        for (int r = 0; r < 4; r++) {
            uint32_t ka = st.tev_konst[r][0], kb = st.tev_konst[r][1];
            kon[r][0] = (ka & 0xFF) / 255.0f;
            kon[r][1] = ((kb >> 12) & 0xFF) / 255.0f;
            kon[r][2] = (kb & 0xFF) / 255.0f;
            kon[r][3] = ((ka >> 12) & 0xFF) / 255.0f;
        }
        for (uint32_t s = 0; s < pr.nstages; s++) {
            if (pr.u_kstage[s] >= 0) {
                float ks[4];
                eval_stage_konst(bp, kon, (int)s, ks);
                glUniform4fv(pr.u_kstage[s], 1, ks);
            }
        }
        memcpy(g_u_konst, st.tev_konst, sizeof(g_u_konst));
        memcpy(g_u_ksel, bp + 0xF6, sizeof(g_u_ksel));
    }

    if (pr.u_alpharef >= 0) {
        uint32_t af = bp[0xF3] & 0xFFFF;
        if (!g_u_valid || af != g_u_af) {
            glUniform4f(pr.u_alpharef,
                        (float)(af & 0xFF) / 255.0f,
                        (float)((af >> 8) & 0xFF) / 255.0f,
                        0.0f, 0.0f);
            g_u_af = af;
        }
    }
    g_u_valid = true;
    return pr;
}

static void apply_gpu_xf_uniforms(const VitaProg& pr, const GpuXfState& xf) {
    if (pr.u_pm >= 0)    glUniform4fv(pr.u_pm, 3, xf.posmtx);
    if (pr.u_nm >= 0)    glUniform4fv(pr.u_nm, 3, xf.nrmmtx);
    if (pr.u_mat >= 0)   glUniform4fv(pr.u_mat, 2, &xf.mat[0][0]);
    if (pr.u_amb >= 0)   glUniform4fv(pr.u_amb, 2, &xf.amb[0][0]);
    if (pr.u_cf >= 0)    glUniform4fv(pr.u_cf, 2, &xf.cf[0][0]);
    if (pr.u_af >= 0)    glUniform4fv(pr.u_af, 2, &xf.af[0][0]);
    if (pr.u_lattn >= 0) glUniform4fv(pr.u_lattn, 1, xf.lattn);
    int nl = (int)xf.nrmmtx[11];
    if (nl > 0) {
        float lp[16], lc[16], ld[16], lcos[16], ldist[16], lm[16];
        for (int i = 0; i < nl; i++) {
            memcpy(lp + i * 4,    xf.lights[i].pos_dir, 16);
            memcpy(lc + i * 4,    xf.lights[i].col, 16);
            memcpy(ld + i * 4,    xf.lights[i].dir, 16);
            memcpy(lcos + i * 4,  xf.lights[i].cos_att, 16);
            memcpy(ldist + i * 4, xf.lights[i].dist_att, 16);
            memcpy(lm + i * 4,    xf.lights[i].mask, 16);
        }
        if (pr.u_lp >= 0)    glUniform4fv(pr.u_lp, nl, lp);
        if (pr.u_lc >= 0)    glUniform4fv(pr.u_lc, nl, lc);
        if (pr.u_ld >= 0)    glUniform4fv(pr.u_ld, nl, ld);
        if (pr.u_lcos >= 0)  glUniform4fv(pr.u_lcos, nl, lcos);
        if (pr.u_ldist >= 0) glUniform4fv(pr.u_ldist, nl, ldist);
        if (pr.u_lm >= 0)    glUniform4fv(pr.u_lm, nl, lm);
    }
    if (pr.u_tg >= 0) glUniform4fv(pr.u_tg, 4, &xf.texgen[0][0]);
    if (pr.u_tm >= 0) glUniform4fv(pr.u_tm, 12, &xf.texmtx[0][0]);
}

static void bind_efb_for_draw() {
    glBindFramebuffer(GL_FRAMEBUFFER, g_efb_fbo);
    glViewport(0, 0, EFB_TEX_W, EFB_TEX_H);
    glDisable(GL_SCISSOR_TEST);
}

static void blit_efb_rect(GLuint dst_fbo, int dx, int dy, int dw, int dh,
                          uint32_t sx, uint32_t sy, uint32_t sw, uint32_t sh, bool flip_v) {
    glBindFramebuffer(GL_FRAMEBUFFER, dst_fbo);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDepthMask(GL_FALSE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    if (dst_fbo == 0) {
        glViewport(0, 0, 960, 544);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glViewport(dx, dy, dw, dh);

    float u0 = (float)sx / (float)EFB_W;
    float u1 = (float)(sx + sw) / (float)EFB_W;
    // In vitaGL default FBO mode (!HAVE_UNFLIPPED_FBOS), GL v=1 is top (GX y=0) and v=0 is bottom (GX y=528)
    float v_top = 1.0f - (float)sy / (float)EFB_H;
    float v_bot = 1.0f - (float)(sy + sh) / (float)EFB_H;
    if (flip_v) std::swap(v_top, v_bot);

    // 4 vertices (triangle strip -> 2 triangles): x, y, u, v
    float q[6 * 4] = {
        -1.0f,  1.0f, u0, v_top,
        -1.0f, -1.0f, u0, v_bot,
         1.0f, -1.0f, u1, v_bot,
        -1.0f,  1.0f, u0, v_top,
         1.0f, -1.0f, u1, v_bot,
         1.0f,  1.0f, u1, v_top,
    };

    glUseProgram(g_blit_prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, g_efb_tex);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    glBindBuffer(GL_ARRAY_BUFFER, g_blit_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(q), q, GL_DYNAMIC_DRAW);
    for (int a = 2; a < 8; a++) glDisableVertexAttribArray(a);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (const void*)0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (const void*)(2 * sizeof(float)));
    glDrawArrays(GL_TRIANGLES, 0, 6);
    for (int a = 0; a < 7; a++) glEnableVertexAttribArray(a);
    glBindBuffer(GL_ARRAY_BUFFER, g_vbo);
}

static double g_swap_ms_accum = 0;

static void present_efb_to_screen(uint32_t sx, uint32_t sy, uint32_t sw, uint32_t sh) {
    if (sw == 0 || sw > (uint32_t)EFB_W) sw = g_last_disp_w;
    if (sh == 0 || sh > (uint32_t)EFB_H) sh = g_last_disp_h;
    g_last_disp_w = sw;
    g_last_disp_h = sh;

    auto t0 = std::chrono::steady_clock::now();
    blit_efb_rect(0, 0, 0, 960, 544, sx, sy, sw, sh, false);
    vglSwapBuffers(GL_FALSE);
    g_swap_ms_accum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_present_count.fetch_add(1, std::memory_order_relaxed);
    bind_efb_for_draw();
}

static void copy_efb_to_texture(const EfbCopyCmd& cp) {
    if (cp.tex_id == 0 || cp.dst_w == 0 || cp.dst_h == 0 || cp.depth) return;
    auto& vt = g_textures[cp.tex_id];
    if (!vt.gl_id || vt.w != cp.dst_w || vt.h != cp.dst_h) {
        if (!vt.gl_id) glGenTextures(1, &vt.gl_id);
        vt.w = cp.dst_w;
        vt.h = cp.dst_h;
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, vt.gl_id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)vt.w, (GLsizei)vt.h,
                     0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        if (!vt.fbo_id) glGenFramebuffers(1, &vt.fbo_id);
        glBindFramebuffer(GL_FRAMEBUFFER, vt.fbo_id);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, vt.gl_id, 0);
    }

    blit_efb_rect(vt.fbo_id, 0, 0, (int)cp.dst_w, (int)cp.dst_h,
                  cp.src_x, cp.src_y, cp.src_w, cp.src_h, true);
    bind_efb_for_draw();
}

void vita_render_batch(const Batch& b) {
    auto t_start = std::chrono::steady_clock::now();
    g_swap_ms_accum = 0;
    upload_textures(b);
    upload_static_meshes(b);
    bind_efb_for_draw();
    reset_gl_cache();

    const size_t nv = b.verts.size();
    const size_t ni = b.indices.size();
    const bool flat_vbase = (nv > 0 && nv <= 65535);
    if (nv > 0) {
        glBindBuffer(GL_ARRAY_BUFFER, g_vbo);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(nv * sizeof(GpuVertex)), b.verts.data(), GL_DYNAMIC_DRAW);
    }
    auto t_vbuf = std::chrono::steady_clock::now();
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);

    for (int a = 0; a < 7; a++) glEnableVertexAttribArray(a);
    glDisableVertexAttribArray(7);

    bool presented = false;
    uint32_t last_state = ~0u;
    int last_prim = -1;
    int last_mode_xf = -1; // 0 = CPU-XF, 1 = GPU-XF
    uint32_t last_vbase = ~0u;
    uint32_t last_mesh_id = 0;
    const VitaProg* cur_prog = nullptr;

    for (const Cmd& c : b.cmds) {
        if (c.type == CmdType::Draw) {
            if (c.static_mesh_id > 0) {
                auto mit = g_static_meshes.find(c.static_mesh_id);
                if (mit == g_static_meshes.end() || c.count == 0 || c.xf_state >= b.xf_states.size()) continue;
                const VitaStaticMesh& sm = mit->second;
                if (c.state != last_state || c.prim != last_prim || last_mode_xf != 1) {
                    cur_prog = &apply_gx_state(b.states[c.state], c.prim, true);
                    last_state = c.state;
                    last_prim = c.prim;
                    if (last_mode_xf != 1) {
                        glEnableVertexAttribArray(7);
                        last_mode_xf = 1;
                        last_vbase = ~0u;
                        last_mesh_id = 0;
                    }
                }
                if (!g_u_xf_valid || c.xf_state != g_last_xf_idx) {
                    apply_gpu_xf_uniforms(*cur_prog, b.xf_states[c.xf_state]);
                    g_last_xf_idx = c.xf_state;
                    g_u_xf_valid = true;
                }
                if (c.static_mesh_id != last_mesh_id) {
                    glBindBuffer(GL_ARRAY_BUFFER, sm.vbo);
                    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, sm.ibo);
                    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(RawGpuVertex), (const void*)offsetof(RawGpuVertex, pos));
                    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(RawGpuVertex), (const void*)offsetof(RawGpuVertex, nrm));
                    glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(RawGpuVertex), (const void*)offsetof(RawGpuVertex, col0));
                    glVertexAttribPointer(3, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(RawGpuVertex), (const void*)offsetof(RawGpuVertex, col1));
                    for (int t = 0; t < 4; t++) {
                        glVertexAttribPointer(4 + t, 2, GL_FLOAT, GL_FALSE, sizeof(RawGpuVertex),
                                              (const void*)(offsetof(RawGpuVertex, uv) + (size_t)t * 8));
                    }
                    last_mesh_id = c.static_mesh_id;
                }
                glDrawElements(GL_TRIANGLES, (GLsizei)c.count, GL_UNSIGNED_SHORT, (const void*)0);
                continue;
            }
            if (c.count == 0 || nv == 0 || c.first + c.count > ni) continue;
            if (c.state != last_state || c.prim != last_prim || last_mode_xf != 0) {
                cur_prog = &apply_gx_state(b.states[c.state], c.prim, false);
                last_state = c.state;
                last_prim = c.prim;
                if (last_mode_xf != 0) {
                    glDisableVertexAttribArray(7);
                    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
                    last_mode_xf = 0;
                    last_vbase = ~0u;
                    last_mesh_id = 0;
                }
            }
            uint32_t vbase = flat_vbase ? 0 : c.vfirst;
            if (vbase != last_vbase) {
                const uintptr_t off = (uintptr_t)vbase * sizeof(GpuVertex);
                glBindBuffer(GL_ARRAY_BUFFER, g_vbo);
                glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(GpuVertex), (const void*)(off + offsetof(GpuVertex, pos)));
                glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(GpuVertex), (const void*)(off + offsetof(GpuVertex, col)));
                glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(GpuVertex), (const void*)(off + offsetof(GpuVertex, col) + 4));
                for (int t = 0; t < 4; t++) {
                    glVertexAttribPointer(3 + t, 3, GL_FLOAT, GL_FALSE, sizeof(GpuVertex),
                                          (const void*)(off + offsetof(GpuVertex, tex) + (size_t)t * 12));
                }
                last_vbase = vbase;
            }
            if (g_idx16.size() < c.count) g_idx16.resize((c.count + 1023u) & ~size_t(1023u));
            uint16_t* idst = g_idx16.data();
            const uint32_t* isrc = b.indices.data() + c.first;
            if (flat_vbase) {
                for (uint32_t k = 0; k < c.count; k++) idst[k] = (uint16_t)isrc[k];
            } else {
                for (uint32_t k = 0; k < c.count; k++) {
                    uint32_t idx = isrc[k];
                    uint32_t rel = (idx >= vbase && idx < nv) ? (idx - vbase) : 0;
                    idst[k] = (uint16_t)(rel < 65535 ? rel : 0);
                }
            }
            GLenum mode = (c.prim == 0) ? GL_TRIANGLES : (c.prim == 1) ? GL_LINES : GL_POINTS;
            glDrawElements(mode, (GLsizei)c.count, GL_UNSIGNED_SHORT, idst);
        } else if (c.type == CmdType::EfbCopy) {
            if (c.copy.to_xfb) {
                present_efb_to_screen(c.copy.src_x, c.copy.src_y, c.copy.src_w, c.copy.src_h);
                presented = true;
            } else {
                copy_efb_to_texture(c.copy);
            }
            if (c.copy.clear) {
                GLbitfield mask = 0;
                if (c.copy.clear_color) {
                    uint32_t rgba = c.copy.clear_rgba;
                    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    glClearColor(((rgba >> 24) & 0xFF) / 255.0f,
                                 ((rgba >> 16) & 0xFF) / 255.0f,
                                 ((rgba >> 8) & 0xFF) / 255.0f,
                                 (rgba & 0xFF) / 255.0f);
                    mask |= GL_COLOR_BUFFER_BIT;
                }
                if (c.copy.clear_z) {
                    glDepthMask(GL_TRUE);
                    glClearDepthf((float)c.copy.clear_z_value / 16777215.0f);
                    mask |= GL_DEPTH_BUFFER_BIT;
                }
                if (mask) glClear(mask);
            }
            reset_gl_cache();
            last_state = ~0u;
            last_mode_xf = -1;
            last_vbase = ~0u;
            last_mesh_id = 0;
        } else if (c.type == CmdType::Present) {
            if (!presented) {
                present_efb_to_screen(0, 0, g_last_disp_w, g_last_disp_h);
                presented = true;
                reset_gl_cache();
                last_state = ~0u;
                last_mode_xf = -1;
                last_vbase = ~0u;
                last_mesh_id = 0;
            }
        }
    }

    if (!presented && !b.cmds.empty()) {
        present_efb_to_screen(0, 0, g_last_disp_w, g_last_disp_h);
    }

    free_dead_textures(b);
    free_dead_meshes(b);
    auto t_end = std::chrono::steady_clock::now();
    g_vita_rprof.vbuf_ms = std::chrono::duration<double, std::milli>(t_vbuf - t_start).count();
    g_vita_rprof.swap_ms = g_swap_ms_accum;
    g_vita_rprof.draw_ms = std::chrono::duration<double, std::milli>(t_end - t_vbuf).count() - g_swap_ms_accum;
}

}  // namespace gx
