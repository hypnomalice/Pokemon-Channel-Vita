// Native PS Vita VitaGXM (clean-room SceGxm) renderer backend for gcn-recomp's gx::Batch pipeline.
// Replaces libvitaGL.a with VitaGXM::VitaGXM (zero OpenGL wrapper overhead, direct transient ring,
// multi-scene EFB FBO with hardware depth persistence, and per-TEV-key Cg shader/pipeline cache).
#include "runtime.h"
#include "gx/render.h"
#include "vita_devmenu.h"
#include "vita_ui_font.h"
#include <vitagxm/vitagxm.h>
#include <vitagxm/vitagxm_2d.h>
#include <psp2/ctrl.h>
#include <psp2/kernel/threadmgr.h>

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

static constexpr uint32_t EFB_W = 640u;
static constexpr uint32_t EFB_H = 528u;
static constexpr uint32_t EFB_TEX_W = 960u;
static constexpr uint32_t EFB_TEX_H = 544u;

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
        ldir = (lp.w > 0.5f) ? lp.xyz : safe_norm(lp.xyz - vpos);
        float nd = dot(vnrm, ldir);
        float h = (nd >= 0.0f) ? max(0.0f, dot(vnrm, ld.xyz)) : 0.0f;
        float num = max(0.0f, lcos.x + lcos.y * h + lcos.z * h * h);
        float den = ldist.x + ldist.y * h + ldist.z * h * h;
        a = (abs(den) > 1e-12f) ? (num / den) : 0.0f;
    } else if (attn_mode > 2.5f) {
        float dist;
        float dist2;
        if (lp.w > 0.5f) {
            ldir = lp.xyz;
            dist = lp.w;
            dist2 = dist * dist;
        } else {
            float3 dv = lp.xyz - vpos;
            dist2 = dot(dv, dv);
            float inv_d = (dist2 > 1e-12f) ? rsqrt(dist2) : 0.0f;
            dist = dist2 * inv_d;
            ldir = (dist2 > 1e-12f) ? (dv * inv_d) : dv;
        }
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
                   float3 apos, float3 anrm, float4 col0, float4 col1,
                   float2 u0, float2 u1, float2 u2, float2 u3) {
    if (tg.x < -0.5f) return float2(0.0f, 0.0f);
    if (tg.x > 15.5f) return (tg.x < 16.5f) ? col0.rg : col1.rg;
    float2 uv_src = u0;
    if (tg.x > 5.5f && tg.x < 6.5f) uv_src = u1;
    else if (tg.x > 6.5f && tg.x < 7.5f) uv_src = u2;
    else if (tg.x > 7.5f) uv_src = u3;
    if (tg.w > 0.5f) return uv_src;
    float4 src = float4(uv_src.x, uv_src.y, (tg.y > 0.5f) ? 1.0f : 0.0f, 1.0f);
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
    uniform float4 u_scene[55] : BUFFER[0],
    uniform float4 u_pm[3],
    uniform float4 u_nm[3],
    uniform float4 u_mat[2],
    uniform float4 u_amb[2],
    uniform float4 u_cf[2],
    uniform float4 u_af[2],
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
    float4 clip = vpos.x * u_scene[0] + vpos.y * u_scene[1] + vpos.z * u_scene[2] + u_scene[3];
    float4 vp_a = u_scene[4];
    float4 vp_b = u_scene[5];
    float4 p;
    p.x = vp_a.x * clip.w + vp_a.y * clip.x;
    p.y = vp_a.z * clip.w + vp_a.w * clip.y;
    p.z = vp_b.x * clip.w + vp_b.y * clip.z;
    p.w = clip.w;
    o_pos = float4(p.x, -p.y, p.z, p.w);

    float3 vnrm = float3(0.0f, 0.0f, 1.0f);
    if (u_nm[0].w > 0.5f) {
        vnrm = safe_norm(float3(dot(u_nm[0].xyz, a_nrm), dot(u_nm[1].xyz, a_nrm), dot(u_nm[2].xyz, a_nrm)));
    }

    float numcol = u_nm[1].w;
    float nlights = u_nm[2].w;
    float4 lattn = u_scene[6];

    if (numcol > 0.5f) {
        float4 mat0 = (u_cf[0].x > 0.5f) ? a_col0 : u_mat[0];
        float4 amb0 = (u_cf[0].y > 0.5f) ? a_col0 : u_amb[0];
        float3 rgb0 = mat0.rgb;
        if (u_cf[0].z > 0.5f) {
            float3 acc = amb0.rgb;
            if (nlights > 0.5f && u_scene[27].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[7],  u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].rgb;
            if (nlights > 1.5f && u_scene[28].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[8],  u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].rgb;
            if (nlights > 2.5f && u_scene[29].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[9],  u_scene[17], u_scene[21], u_scene[25]) * u_scene[13].rgb;
            if (nlights > 3.5f && u_scene[30].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[10], u_scene[18], u_scene[22], u_scene[26]) * u_scene[14].rgb;
            if (nlights > 4.5f) {
                if (u_scene[51].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[31], u_scene[39], u_scene[43], u_scene[47]) * u_scene[35].rgb;
                if (nlights > 5.5f && u_scene[52].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[32], u_scene[40], u_scene[44], u_scene[48]) * u_scene[36].rgb;
                if (nlights > 6.5f && u_scene[53].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[33], u_scene[41], u_scene[45], u_scene[49]) * u_scene[37].rgb;
                if (nlights > 7.5f && u_scene[54].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[34], u_scene[42], u_scene[46], u_scene[50]) * u_scene[38].rgb;
            }
            rgb0 = mat0.rgb * saturate(acc);
        }
        float amat0 = (u_af[0].x > 0.5f) ? a_col0.a : u_mat[0].a;
        float aamb0 = (u_af[0].y > 0.5f) ? a_col0.a : u_amb[0].a;
        float al0 = amat0;
        if (u_af[0].z > 0.5f) {
            float acca = aamb0;
            if (nlights > 0.5f && u_scene[27].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[7],  u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].a;
            if (nlights > 1.5f && u_scene[28].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[8],  u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].a;
            if (nlights > 2.5f && u_scene[29].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[9],  u_scene[17], u_scene[21], u_scene[25]) * u_scene[13].a;
            if (nlights > 3.5f && u_scene[30].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[10], u_scene[18], u_scene[22], u_scene[26]) * u_scene[14].a;
            if (nlights > 4.5f) {
                if (u_scene[51].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[31], u_scene[39], u_scene[43], u_scene[47]) * u_scene[35].a;
                if (nlights > 5.5f && u_scene[52].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[32], u_scene[40], u_scene[44], u_scene[48]) * u_scene[36].a;
                if (nlights > 6.5f && u_scene[53].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[33], u_scene[41], u_scene[45], u_scene[49]) * u_scene[37].a;
                if (nlights > 7.5f && u_scene[54].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[34], u_scene[42], u_scene[46], u_scene[50]) * u_scene[38].a;
            }
            al0 = amat0 * saturate(acca);
        }
        o_col0 = float4(rgb0, al0);
    } else {
        o_col0 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    if (numcol > 1.5f) {
        float4 mat1 = (u_cf[1].x > 0.5f) ? a_col1 : u_mat[1];
        float4 amb1 = (u_cf[1].y > 0.5f) ? a_col1 : u_amb[1];
        float3 rgb1 = mat1.rgb;
        if (u_cf[1].z > 0.5f) {
            float3 acc = amb1.rgb;
            if (nlights > 0.5f && u_scene[27].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[7],  u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].rgb;
            if (nlights > 1.5f && u_scene[28].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[8],  u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].rgb;
            if (nlights > 2.5f && u_scene[29].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[9],  u_scene[17], u_scene[21], u_scene[25]) * u_scene[13].rgb;
            if (nlights > 3.5f && u_scene[30].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[10], u_scene[18], u_scene[22], u_scene[26]) * u_scene[14].rgb;
            if (nlights > 4.5f) {
                if (u_scene[51].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[31], u_scene[39], u_scene[43], u_scene[47]) * u_scene[35].rgb;
                if (nlights > 5.5f && u_scene[52].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[32], u_scene[40], u_scene[44], u_scene[48]) * u_scene[36].rgb;
                if (nlights > 6.5f && u_scene[53].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[33], u_scene[41], u_scene[45], u_scene[49]) * u_scene[37].rgb;
                if (nlights > 7.5f && u_scene[54].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[34], u_scene[42], u_scene[46], u_scene[50]) * u_scene[38].rgb;
            }
            rgb1 = mat1.rgb * saturate(acc);
        }
        float amat1 = (u_af[1].x > 0.5f) ? a_col1.a : u_mat[1].a;
        float aamb1 = (u_af[1].y > 0.5f) ? a_col1.a : u_amb[1].a;
        float al1 = amat1;
        if (u_af[1].z > 0.5f) {
            float acca = aamb1;
            if (nlights > 0.5f && u_scene[27].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[7],  u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].a;
            if (nlights > 1.5f && u_scene[28].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[8],  u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].a;
            if (nlights > 2.5f && u_scene[29].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[9],  u_scene[17], u_scene[21], u_scene[25]) * u_scene[13].a;
            if (nlights > 3.5f && u_scene[30].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[10], u_scene[18], u_scene[22], u_scene[26]) * u_scene[14].a;
            if (nlights > 4.5f) {
                if (u_scene[51].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[31], u_scene[39], u_scene[43], u_scene[47]) * u_scene[35].a;
                if (nlights > 5.5f && u_scene[52].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[32], u_scene[40], u_scene[44], u_scene[48]) * u_scene[36].a;
                if (nlights > 6.5f && u_scene[53].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[33], u_scene[41], u_scene[45], u_scene[49]) * u_scene[37].a;
                if (nlights > 7.5f && u_scene[54].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[34], u_scene[42], u_scene[46], u_scene[50]) * u_scene[38].a;
            }
            al1 = amat1 * saturate(acca);
        }
        o_col1 = float4(rgb1, al1);
    } else {
        o_col1 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    o_uv0 = eval_texgen(u_tg[0], u_tm[0], u_tm[1], u_tm[2], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv1 = eval_texgen(u_tg[1], u_tm[3], u_tm[4], u_tm[5], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv2 = eval_texgen(u_tg[2], u_tm[6], u_tm[7], u_tm[8], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv3 = eval_texgen(u_tg[3], u_tm[9], u_tm[10], u_tm[11], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
}
)";

static const char* kVitaGpuXfSkinVertCg = R"(
float3 safe_norm(float3 v) {
    float d = dot(v, v);
    return (d > 1e-12f) ? (v * rsqrt(d)) : float3(0.0f, 0.0f, 1.0f);
}

float eval_light_factor(float attn_mode, float diff_mode, float3 vpos, float3 vnrm,
                        float4 lp, float4 ld, float4 lcos, float4 ldist) {
    float3 ldir;
    float a = 1.0f;
    if (attn_mode > 0.5f && attn_mode < 1.5f) {
        ldir = (lp.w > 0.5f) ? lp.xyz : safe_norm(lp.xyz - vpos);
        float nd = dot(vnrm, ldir);
        float h = (nd >= 0.0f) ? max(0.0f, dot(vnrm, ld.xyz)) : 0.0f;
        float num = max(0.0f, lcos.x + lcos.y * h + lcos.z * h * h);
        float den = ldist.x + ldist.y * h + ldist.z * h * h;
        a = (abs(den) > 1e-12f) ? (num / den) : 0.0f;
    } else if (attn_mode > 2.5f) {
        float dist;
        float dist2;
        if (lp.w > 0.5f) {
            ldir = lp.xyz;
            dist = lp.w;
            dist2 = dist * dist;
        } else {
            float3 dv = lp.xyz - vpos;
            dist2 = dot(dv, dv);
            float inv_d = (dist2 > 1e-12f) ? rsqrt(dist2) : 0.0f;
            dist = dist2 * inv_d;
            ldir = (dist2 > 1e-12f) ? (dv * inv_d) : dv;
        }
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
                   float3 apos, float3 anrm, float4 col0, float4 col1,
                   float2 u0, float2 u1, float2 u2, float2 u3) {
    if (tg.x < -0.5f) return float2(0.0f, 0.0f);
    if (tg.x > 15.5f) return (tg.x < 16.5f) ? col0.rg : col1.rg;
    float2 uv_src = u0;
    if (tg.x > 5.5f && tg.x < 6.5f) uv_src = u1;
    else if (tg.x > 6.5f && tg.x < 7.5f) uv_src = u2;
    else if (tg.x > 7.5f) uv_src = u3;
    if (tg.w > 0.5f) return uv_src;
    float4 src = float4(uv_src.x, uv_src.y, (tg.y > 0.5f) ? 1.0f : 0.0f, 1.0f);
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
    float  a_mtx,
    uniform float4 u_scene[55] : BUFFER[0],
    uniform float4 u_pm[30],
    uniform float4 u_nm[30],
    uniform float4 u_meta,
    uniform float4 u_mat[2],
    uniform float4 u_amb[2],
    uniform float4 u_cf[2],
    uniform float4 u_af[2],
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
    float4 pm0, pm1, pm2;
    float4 nm0, nm1, nm2;
    if (a_mtx < 4.5f) {
        if (a_mtx < 1.5f) {
            if (a_mtx < 0.5f) { pm0 = u_pm[0];  pm1 = u_pm[1];  pm2 = u_pm[2];  nm0 = u_nm[0];  nm1 = u_nm[1];  nm2 = u_nm[2]; }
            else              { pm0 = u_pm[3];  pm1 = u_pm[4];  pm2 = u_pm[5];  nm0 = u_nm[3];  nm1 = u_nm[4];  nm2 = u_nm[5]; }
        } else if (a_mtx < 2.5f) {
            pm0 = u_pm[6];  pm1 = u_pm[7];  pm2 = u_pm[8];  nm0 = u_nm[6];  nm1 = u_nm[7];  nm2 = u_nm[8];
        } else if (a_mtx < 3.5f) {
            pm0 = u_pm[9];  pm1 = u_pm[10]; pm2 = u_pm[11]; nm0 = u_nm[9];  nm1 = u_nm[10]; nm2 = u_nm[11];
        } else {
            pm0 = u_pm[12]; pm1 = u_pm[13]; pm2 = u_pm[14]; nm0 = u_nm[12]; nm1 = u_nm[13]; nm2 = u_nm[14];
        }
    } else {
        if (a_mtx < 6.5f) {
            if (a_mtx < 5.5f) { pm0 = u_pm[15]; pm1 = u_pm[16]; pm2 = u_pm[17]; nm0 = u_nm[15]; nm1 = u_nm[16]; nm2 = u_nm[17]; }
            else              { pm0 = u_pm[18]; pm1 = u_pm[19]; pm2 = u_pm[20]; nm0 = u_nm[18]; nm1 = u_nm[19]; nm2 = u_nm[20]; }
        } else if (a_mtx < 7.5f) {
            pm0 = u_pm[21]; pm1 = u_pm[22]; pm2 = u_pm[23]; nm0 = u_nm[21]; nm1 = u_nm[22]; nm2 = u_nm[23];
        } else if (a_mtx < 8.5f) {
            pm0 = u_pm[24]; pm1 = u_pm[25]; pm2 = u_pm[26]; nm0 = u_nm[24]; nm1 = u_nm[25]; nm2 = u_nm[26];
        } else {
            pm0 = u_pm[27]; pm1 = u_pm[28]; pm2 = u_pm[29]; nm0 = u_nm[27]; nm1 = u_nm[28]; nm2 = u_nm[29];
        }
    }
    float4 p4 = float4(a_pos, 1.0f);
    float3 vpos = float3(dot(pm0, p4), dot(pm1, p4), dot(pm2, p4));
    float4 clip = vpos.x * u_scene[0] + vpos.y * u_scene[1] + vpos.z * u_scene[2] + u_scene[3];
    float4 vp_a = u_scene[4];
    float4 vp_b = u_scene[5];
    float4 p;
    p.x = vp_a.x * clip.w + vp_a.y * clip.x;
    p.y = vp_a.z * clip.w + vp_a.w * clip.y;
    p.z = vp_b.x * clip.w + vp_b.y * clip.z;
    p.w = clip.w;
    o_pos = float4(p.x, -p.y, p.z, p.w);

    float3 vnrm = float3(0.0f, 0.0f, 1.0f);
    if (u_meta.x > 0.5f) {
        vnrm = safe_norm(float3(dot(nm0.xyz, a_nrm), dot(nm1.xyz, a_nrm), dot(nm2.xyz, a_nrm)));
    }

    float numcol = u_meta.y;
    float nlights = u_meta.z;
    float4 lattn = u_scene[6];

    if (numcol > 0.5f) {
        float4 mat0 = (u_cf[0].x > 0.5f) ? a_col0 : u_mat[0];
        float4 amb0 = (u_cf[0].y > 0.5f) ? a_col0 : u_amb[0];
        float3 rgb0 = mat0.rgb;
        if (u_cf[0].z > 0.5f) {
            float3 acc = amb0.rgb;
            if (nlights > 0.5f && u_scene[27].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[7],  u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].rgb;
            if (nlights > 1.5f && u_scene[28].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[8],  u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].rgb;
            if (nlights > 2.5f && u_scene[29].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[9],  u_scene[17], u_scene[21], u_scene[25]) * u_scene[13].rgb;
            if (nlights > 3.5f && u_scene[30].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[10], u_scene[18], u_scene[22], u_scene[26]) * u_scene[14].rgb;
            if (nlights > 4.5f) {
                if (u_scene[51].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[31], u_scene[39], u_scene[43], u_scene[47]) * u_scene[35].rgb;
                if (nlights > 5.5f && u_scene[52].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[32], u_scene[40], u_scene[44], u_scene[48]) * u_scene[36].rgb;
                if (nlights > 6.5f && u_scene[53].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[33], u_scene[41], u_scene[45], u_scene[49]) * u_scene[37].rgb;
                if (nlights > 7.5f && u_scene[54].x > 0.5f) acc += eval_light_factor(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[34], u_scene[42], u_scene[46], u_scene[50]) * u_scene[38].rgb;
            }
            rgb0 = mat0.rgb * saturate(acc);
        }
        float amat0 = (u_af[0].x > 0.5f) ? a_col0.a : u_mat[0].a;
        float aamb0 = (u_af[0].y > 0.5f) ? a_col0.a : u_amb[0].a;
        float al0 = amat0;
        if (u_af[0].z > 0.5f) {
            float acca = aamb0;
            if (nlights > 0.5f && u_scene[27].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[7],  u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].a;
            if (nlights > 1.5f && u_scene[28].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[8],  u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].a;
            if (nlights > 2.5f && u_scene[29].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[9],  u_scene[17], u_scene[21], u_scene[25]) * u_scene[13].a;
            if (nlights > 3.5f && u_scene[30].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[10], u_scene[18], u_scene[22], u_scene[26]) * u_scene[14].a;
            if (nlights > 4.5f) {
                if (u_scene[51].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[31], u_scene[39], u_scene[43], u_scene[47]) * u_scene[35].a;
                if (nlights > 5.5f && u_scene[52].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[32], u_scene[40], u_scene[44], u_scene[48]) * u_scene[36].a;
                if (nlights > 6.5f && u_scene[53].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[33], u_scene[41], u_scene[45], u_scene[49]) * u_scene[37].a;
                if (nlights > 7.5f && u_scene[54].y > 0.5f) acca += eval_light_factor(lattn.y, u_af[0].w, vpos, vnrm, u_scene[34], u_scene[42], u_scene[46], u_scene[50]) * u_scene[38].a;
            }
            al0 = amat0 * saturate(acca);
        }
        o_col0 = float4(rgb0, al0);
    } else {
        o_col0 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    if (numcol > 1.5f) {
        float4 mat1 = (u_cf[1].x > 0.5f) ? a_col1 : u_mat[1];
        float4 amb1 = (u_cf[1].y > 0.5f) ? a_col1 : u_amb[1];
        float3 rgb1 = mat1.rgb;
        if (u_cf[1].z > 0.5f) {
            float3 acc = amb1.rgb;
            if (nlights > 0.5f && u_scene[27].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[7],  u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].rgb;
            if (nlights > 1.5f && u_scene[28].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[8],  u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].rgb;
            if (nlights > 2.5f && u_scene[29].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[9],  u_scene[17], u_scene[21], u_scene[25]) * u_scene[13].rgb;
            if (nlights > 3.5f && u_scene[30].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[10], u_scene[18], u_scene[22], u_scene[26]) * u_scene[14].rgb;
            if (nlights > 4.5f) {
                if (u_scene[51].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[31], u_scene[39], u_scene[43], u_scene[47]) * u_scene[35].rgb;
                if (nlights > 5.5f && u_scene[52].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[32], u_scene[40], u_scene[44], u_scene[48]) * u_scene[36].rgb;
                if (nlights > 6.5f && u_scene[53].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[33], u_scene[41], u_scene[45], u_scene[49]) * u_scene[37].rgb;
                if (nlights > 7.5f && u_scene[54].z > 0.5f) acc += eval_light_factor(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[34], u_scene[42], u_scene[46], u_scene[50]) * u_scene[38].rgb;
            }
            rgb1 = mat1.rgb * saturate(acc);
        }
        float amat1 = (u_af[1].x > 0.5f) ? a_col1.a : u_mat[1].a;
        float aamb1 = (u_af[1].y > 0.5f) ? a_col1.a : u_amb[1].a;
        float al1 = amat1;
        if (u_af[1].z > 0.5f) {
            float acca = aamb1;
            if (nlights > 0.5f && u_scene[27].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[7],  u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].a;
            if (nlights > 1.5f && u_scene[28].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[8],  u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].a;
            if (nlights > 2.5f && u_scene[29].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[9],  u_scene[17], u_scene[21], u_scene[25]) * u_scene[13].a;
            if (nlights > 3.5f && u_scene[30].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[10], u_scene[18], u_scene[22], u_scene[26]) * u_scene[14].a;
            if (nlights > 4.5f) {
                if (u_scene[51].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[31], u_scene[39], u_scene[43], u_scene[47]) * u_scene[35].a;
                if (nlights > 5.5f && u_scene[52].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[32], u_scene[40], u_scene[44], u_scene[48]) * u_scene[36].a;
                if (nlights > 6.5f && u_scene[53].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[33], u_scene[41], u_scene[45], u_scene[49]) * u_scene[37].a;
                if (nlights > 7.5f && u_scene[54].w > 0.5f) acca += eval_light_factor(lattn.w, u_af[1].w, vpos, vnrm, u_scene[34], u_scene[42], u_scene[46], u_scene[50]) * u_scene[38].a;
            }
            al1 = amat1 * saturate(acca);
        }
        o_col1 = float4(rgb1, al1);
    } else {
        o_col1 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    o_uv0 = eval_texgen(u_tg[0], u_tm[0], u_tm[1], u_tm[2], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv1 = eval_texgen(u_tg[1], u_tm[3], u_tm[4], u_tm[5], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv2 = eval_texgen(u_tg[2], u_tm[6], u_tm[7], u_tm[8], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv3 = eval_texgen(u_tg[3], u_tm[9], u_tm[10], u_tm[11], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
}
)";

/* Fast specialized rigid vertex shader (xf_mode=3): unlit + passthrough UVs (~18 instrs) */
static const char* kVitaGpuXfUnlitVertCg = R"(
// vgxm-xf-unlit-v1
void main(
    float3 a_pos,
    float4 a_col0,
    float2 a_uv0,
    float2 a_uv1,
    float2 a_uv2,
    float2 a_uv3,
    uniform float4 u_scene[31] : BUFFER[0],
    uniform float4 u_pm[3],
    uniform float4 u_mat0,
    uniform float4 u_cf0,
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
    float4 clip = vpos.x * u_scene[0] + vpos.y * u_scene[1] + vpos.z * u_scene[2] + u_scene[3];
    float4 vp_a = u_scene[4];
    float4 vp_b = u_scene[5];
    o_pos = float4(vp_a.x * clip.w + vp_a.y * clip.x,
                  -(vp_a.z * clip.w + vp_a.w * clip.y),
                   vp_b.x * clip.w + vp_b.y * clip.z,
                   clip.w);
    if (u_cf0.z > 0.5f) {
        o_col0 = float4((u_cf0.x > 0.5f) ? a_col0.rgb : u_mat0.rgb,
                        (u_cf0.y > 0.5f) ? a_col0.a   : u_mat0.a);
    } else {
        o_col0 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    o_col1 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    o_uv0 = a_uv0;
    o_uv1 = a_uv1;
    o_uv2 = a_uv2;
    o_uv3 = a_uv3;
}
)";

/* Fast specialized rigid vertex shader (xf_mode=4): 0-2 unattenuated diffuse lights + passthrough UVs (~35 instrs) */
static const char* kVitaGpuXfLit2VertCg = R"(
// vgxm-xf-lit2-v1
float3 safe_norm(float3 v) {
    float d = dot(v, v);
    return (d > 1e-12f) ? (v * rsqrt(d)) : float3(0.0f, 0.0f, 1.0f);
}
void main(
    float3 a_pos,
    float3 a_nrm,
    float4 a_col0,
    float2 a_uv0,
    float2 a_uv1,
    float2 a_uv2,
    float2 a_uv3,
    uniform float4 u_scene[31] : BUFFER[0],
    uniform float4 u_pm[3],
    uniform float4 u_nm[3],
    uniform float4 u_mat0,
    uniform float4 u_amb0,
    uniform float4 u_cf0,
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
    float4 clip = vpos.x * u_scene[0] + vpos.y * u_scene[1] + vpos.z * u_scene[2] + u_scene[3];
    float4 vp_a = u_scene[4];
    float4 vp_b = u_scene[5];
    o_pos = float4(vp_a.x * clip.w + vp_a.y * clip.x,
                  -(vp_a.z * clip.w + vp_a.w * clip.y),
                   vp_b.x * clip.w + vp_b.y * clip.z,
                   clip.w);
    float3 vnrm = (u_nm[0].w > 0.5f)
        ? safe_norm(float3(dot(u_nm[0].xyz, a_nrm), dot(u_nm[1].xyz, a_nrm), dot(u_nm[2].xyz, a_nrm)))
        : float3(0.0f, 0.0f, 1.0f);
    float3 mat0 = (u_cf0.x > 0.5f) ? a_col0.rgb : u_mat0.rgb;
    float3 acc  = (u_cf0.y > 0.5f) ? a_col0.rgb : u_amb0.rgb;
    float diff_mode = u_cf0.z;
    float nlights = u_nm[2].w;
    if (nlights > 0.5f && u_scene[27].x > 0.5f) {
        float4 lp0 = u_scene[7];
        float3 ld0 = (lp0.w > 0.5f) ? lp0.xyz : safe_norm(lp0.xyz - vpos);
        float df0 = (diff_mode < 0.5f) ? 1.0f : ((diff_mode < 1.5f) ? dot(ld0, vnrm) : max(0.0f, dot(ld0, vnrm)));
        acc += df0 * u_scene[11].rgb;
    }
    if (nlights > 1.5f && u_scene[28].x > 0.5f) {
        float4 lp1 = u_scene[8];
        float3 ld1 = (lp1.w > 0.5f) ? lp1.xyz : safe_norm(lp1.xyz - vpos);
        float df1 = (diff_mode < 0.5f) ? 1.0f : ((diff_mode < 1.5f) ? dot(ld1, vnrm) : max(0.0f, dot(ld1, vnrm)));
        acc += df1 * u_scene[12].rgb;
    }
    float al0 = (u_cf0.w > 0.5f) ? a_col0.a : u_mat0.a;
    o_col0 = float4(mat0 * saturate(acc), al0);
    o_col1 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    o_uv0 = a_uv0;
    o_uv1 = a_uv1;
    o_uv2 = a_uv2;
    o_uv3 = a_uv3;
}
)";

/* Fast specialized rigid vertex shader (xf_mode=5): 1-2 spot/dist attenuated diffuse lights + passthrough UVs (~55 instrs) */
static const char* kVitaGpuXfSpot2VertCg = R"(
// vgxm-xf-spot2-v1
float3 safe_norm(float3 v) {
    float d = dot(v, v);
    return (d > 1e-12f) ? (v * rsqrt(d)) : float3(0.0f, 0.0f, 1.0f);
}
float eval_spot(float diff_mode, float3 vpos, float3 vnrm,
                float4 lp, float4 ld, float4 lcos, float4 ldist) {
    float3 ldir;
    float dist, dist2;
    if (lp.w > 0.5f) {
        ldir = lp.xyz;
        dist = lp.w;
        dist2 = dist * dist;
    } else {
        float3 dv = lp.xyz - vpos;
        dist2 = dot(dv, dv);
        float inv_d = (dist2 > 1e-12f) ? rsqrt(dist2) : 0.0f;
        dist = dist2 * inv_d;
        ldir = (dist2 > 1e-12f) ? (dv * inv_d) : dv;
    }
    float c = max(0.0f, dot(ldir, ld.xyz));
    float num = max(0.0f, lcos.x + lcos.y * c + lcos.z * c * c);
    float den = ldist.x + ldist.y * dist + ldist.z * dist2;
    float a = (abs(den) > 1e-12f) ? (num / den) : 0.0f;
    float df = 1.0f;
    if (diff_mode > 0.5f && diff_mode < 1.5f) df = dot(ldir, vnrm);
    else if (diff_mode > 1.5f) df = max(0.0f, dot(ldir, vnrm));
    return a * df;
}
void main(
    float3 a_pos,
    float3 a_nrm,
    float4 a_col0,
    float2 a_uv0,
    float2 a_uv1,
    float2 a_uv2,
    float2 a_uv3,
    uniform float4 u_scene[31] : BUFFER[0],
    uniform float4 u_pm[3],
    uniform float4 u_nm[3],
    uniform float4 u_mat0,
    uniform float4 u_amb0,
    uniform float4 u_cf0,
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
    float4 clip = vpos.x * u_scene[0] + vpos.y * u_scene[1] + vpos.z * u_scene[2] + u_scene[3];
    float4 vp_a = u_scene[4];
    float4 vp_b = u_scene[5];
    o_pos = float4(vp_a.x * clip.w + vp_a.y * clip.x,
                  -(vp_a.z * clip.w + vp_a.w * clip.y),
                   vp_b.x * clip.w + vp_b.y * clip.z,
                   clip.w);
    float3 vnrm = (u_nm[0].w > 0.5f)
        ? safe_norm(float3(dot(u_nm[0].xyz, a_nrm), dot(u_nm[1].xyz, a_nrm), dot(u_nm[2].xyz, a_nrm)))
        : float3(0.0f, 0.0f, 1.0f);
    float3 mat0 = (u_cf0.x > 0.5f) ? a_col0.rgb : u_mat0.rgb;
    float3 acc  = (u_cf0.y > 0.5f) ? a_col0.rgb : u_amb0.rgb;
    float diff_mode = u_cf0.z;
    float nlights = u_nm[2].w;
    if (nlights > 0.5f && u_scene[27].x > 0.5f) {
        acc += eval_spot(diff_mode, vpos, vnrm, u_scene[7], u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].rgb;
    }
    if (nlights > 1.5f && u_scene[28].x > 0.5f) {
        acc += eval_spot(diff_mode, vpos, vnrm, u_scene[8], u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].rgb;
    }
    float al0 = (u_cf0.w > 0.5f) ? a_col0.a : u_mat0.a;
    o_col0 = float4(mat0 * saturate(acc), al0);
    o_col1 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    o_uv0 = a_uv0;
    o_uv1 = a_uv1;
    o_uv2 = a_uv2;
    o_uv3 = a_uv3;
}
)";

/* Fast specialized rigid vertex shader (xf_mode=6): 0-2 lights (none/spot) + optional col1 + uv0/uv1 texgen (~75 instrs vs ~260 in m1) */
static const char* kVitaGpuXfFast2VertCg = R"(
// vgxm-xf-fast2-v1
float3 safe_norm(float3 v) {
    float d = dot(v, v);
    return (d > 1e-12f) ? (v * rsqrt(d)) : float3(0.0f, 0.0f, 1.0f);
}
float eval_l2(float attn_mode, float diff_mode, float3 vpos, float3 vnrm,
              float4 lp, float4 ld, float4 lcos, float4 ldist) {
    float3 ldir;
    float a = 1.0f;
    if (attn_mode > 2.5f) {
        float dist, dist2;
        if (lp.w > 0.5f) {
            ldir = lp.xyz;
            dist = lp.w;
            dist2 = dist * dist;
        } else {
            float3 dv = lp.xyz - vpos;
            dist2 = dot(dv, dv);
            float inv_d = (dist2 > 1e-12f) ? rsqrt(dist2) : 0.0f;
            dist = dist2 * inv_d;
            ldir = (dist2 > 1e-12f) ? (dv * inv_d) : dv;
        }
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
float2 eval_tg2(float4 tg, float4 m0, float4 m1, float4 m2,
                float3 apos, float3 anrm, float4 col0, float4 col1,
                float2 u0, float2 u1, float2 u2, float2 u3) {
    if (tg.x < -0.5f) return float2(0.0f, 0.0f);
    if (tg.x > 15.5f) return (tg.x < 16.5f) ? col0.rg : col1.rg;
    float2 uv_src = u0;
    if (tg.x > 5.5f && tg.x < 6.5f) uv_src = u1;
    else if (tg.x > 6.5f && tg.x < 7.5f) uv_src = u2;
    else if (tg.x > 7.5f) uv_src = u3;
    if (tg.w > 0.5f) return uv_src;
    float4 src = float4(uv_src.x, uv_src.y, (tg.y > 0.5f) ? 1.0f : 0.0f, 1.0f);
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
    uniform float4 u_scene[31] : BUFFER[0],
    uniform float4 u_pm[3],
    uniform float4 u_nm[3],
    uniform float4 u_mat[2],
    uniform float4 u_amb[2],
    uniform float4 u_cf[2],
    uniform float4 u_af01,
    uniform float4 u_tg[2],
    uniform float4 u_tm[6],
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
    float4 clip = vpos.x * u_scene[0] + vpos.y * u_scene[1] + vpos.z * u_scene[2] + u_scene[3];
    float4 vp_a = u_scene[4];
    float4 vp_b = u_scene[5];
    o_pos = float4(vp_a.x * clip.w + vp_a.y * clip.x,
                  -(vp_a.z * clip.w + vp_a.w * clip.y),
                   vp_b.x * clip.w + vp_b.y * clip.z,
                   clip.w);
    float3 vnrm = (u_nm[0].w > 0.5f)
        ? safe_norm(float3(dot(u_nm[0].xyz, a_nrm), dot(u_nm[1].xyz, a_nrm), dot(u_nm[2].xyz, a_nrm)))
        : float3(0.0f, 0.0f, 1.0f);
    float numcol = u_nm[1].w;
    float nlights = u_nm[2].w;
    float4 lattn = u_scene[6];
    if (numcol > 0.5f) {
        float3 mat0 = (u_cf[0].x > 0.5f) ? a_col0.rgb : u_mat[0].rgb;
        float3 rgb0 = mat0;
        if (u_cf[0].z > 0.5f) {
            float3 acc = (u_cf[0].y > 0.5f) ? a_col0.rgb : u_amb[0].rgb;
            if (nlights > 0.5f && u_scene[27].x > 0.5f) acc += eval_l2(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[7], u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].rgb;
            if (nlights > 1.5f && u_scene[28].x > 0.5f) acc += eval_l2(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[8], u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].rgb;
            rgb0 = mat0 * saturate(acc);
        }
        float al0 = (u_af01.x > 0.5f) ? a_col0.a : u_mat[0].a;
        o_col0 = float4(rgb0, al0);
    } else {
        o_col0 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    if (numcol > 1.5f) {
        float3 mat1 = (u_cf[1].x > 0.5f) ? a_col1.rgb : u_mat[1].rgb;
        float3 rgb1 = mat1;
        if (u_cf[1].z > 0.5f) {
            float3 acc = (u_cf[1].y > 0.5f) ? a_col1.rgb : u_amb[1].rgb;
            if (nlights > 0.5f && u_scene[27].z > 0.5f) acc += eval_l2(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[7], u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].rgb;
            if (nlights > 1.5f && u_scene[28].z > 0.5f) acc += eval_l2(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[8], u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].rgb;
            rgb1 = mat1 * saturate(acc);
        }
        float al1 = (u_af01.y > 0.5f) ? a_col1.a : u_mat[1].a;
        o_col1 = float4(rgb1, al1);
    } else {
        o_col1 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    o_uv0 = eval_tg2(u_tg[0], u_tm[0], u_tm[1], u_tm[2], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv1 = eval_tg2(u_tg[1], u_tm[3], u_tm[4], u_tm[5], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv2 = a_uv2;
    o_uv3 = a_uv3;
}
)";

/* Fast specialized rigid vertex shader (xf_mode=7): 0-2 lights (none/spec/spot) + optional col1 + uv0/uv1 texgen.
 * Catches specular color1 draws that previously fell back to the 8-light Uber-shader (xf_mode=1). */
static const char* kVitaGpuXfSpec2VertCg = R"(
// vgxm-xf-spec2-v1
float3 safe_norm(float3 v) {
    float d = dot(v, v);
    return (d > 1e-12f) ? (v * rsqrt(d)) : float3(0.0f, 0.0f, 1.0f);
}
float eval_l2s(float attn_mode, float diff_mode, float3 vpos, float3 vnrm,
               float4 lp, float4 ld, float4 lcos, float4 ldist) {
    float3 ldir;
    float a = 1.0f;
    if (attn_mode > 0.5f && attn_mode < 1.5f) {
        ldir = (lp.w > 0.5f) ? lp.xyz : safe_norm(lp.xyz - vpos);
        float nd = dot(vnrm, ldir);
        float h = (nd >= 0.0f) ? max(0.0f, dot(vnrm, ld.xyz)) : 0.0f;
        float num = max(0.0f, lcos.x + lcos.y * h + lcos.z * h * h);
        float den = ldist.x + ldist.y * h + ldist.z * h * h;
        a = (abs(den) > 1e-12f) ? (num / den) : 0.0f;
    } else if (attn_mode > 2.5f) {
        float dist, dist2;
        if (lp.w > 0.5f) {
            ldir = lp.xyz;
            dist = lp.w;
            dist2 = dist * dist;
        } else {
            float3 dv = lp.xyz - vpos;
            dist2 = dot(dv, dv);
            float inv_d = (dist2 > 1e-12f) ? rsqrt(dist2) : 0.0f;
            dist = dist2 * inv_d;
            ldir = (dist2 > 1e-12f) ? (dv * inv_d) : dv;
        }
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
float2 eval_tg2(float4 tg, float4 m0, float4 m1, float4 m2,
                float3 apos, float3 anrm, float4 col0, float4 col1,
                float2 u0, float2 u1, float2 u2, float2 u3) {
    if (tg.x < -0.5f) return float2(0.0f, 0.0f);
    if (tg.x > 15.5f) return (tg.x < 16.5f) ? col0.rg : col1.rg;
    float2 uv_src = u0;
    if (tg.x > 5.5f && tg.x < 6.5f) uv_src = u1;
    else if (tg.x > 6.5f && tg.x < 7.5f) uv_src = u2;
    else if (tg.x > 7.5f) uv_src = u3;
    if (tg.w > 0.5f) return uv_src;
    float4 src = float4(uv_src.x, uv_src.y, (tg.y > 0.5f) ? 1.0f : 0.0f, 1.0f);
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
    uniform float4 u_scene[31] : BUFFER[0],
    uniform float4 u_pm[3],
    uniform float4 u_nm[3],
    uniform float4 u_mat[2],
    uniform float4 u_amb[2],
    uniform float4 u_cf[2],
    uniform float4 u_af01,
    uniform float4 u_tg[2],
    uniform float4 u_tm[6],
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
    float4 clip = vpos.x * u_scene[0] + vpos.y * u_scene[1] + vpos.z * u_scene[2] + u_scene[3];
    float4 vp_a = u_scene[4];
    float4 vp_b = u_scene[5];
    o_pos = float4(vp_a.x * clip.w + vp_a.y * clip.x,
                  -(vp_a.z * clip.w + vp_a.w * clip.y),
                   vp_b.x * clip.w + vp_b.y * clip.z,
                   clip.w);
    float3 vnrm = (u_nm[0].w > 0.5f)
        ? safe_norm(float3(dot(u_nm[0].xyz, a_nrm), dot(u_nm[1].xyz, a_nrm), dot(u_nm[2].xyz, a_nrm)))
        : float3(0.0f, 0.0f, 1.0f);
    float numcol = u_nm[1].w;
    float nlights = u_nm[2].w;
    float4 lattn = u_scene[6];
    if (numcol > 0.5f) {
        float3 mat0 = (u_cf[0].x > 0.5f) ? a_col0.rgb : u_mat[0].rgb;
        float3 rgb0 = mat0;
        if (u_cf[0].z > 0.5f) {
            float3 acc = (u_cf[0].y > 0.5f) ? a_col0.rgb : u_amb[0].rgb;
            if (nlights > 0.5f && u_scene[27].x > 0.5f) acc += eval_l2s(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[7], u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].rgb;
            if (nlights > 1.5f && u_scene[28].x > 0.5f) acc += eval_l2s(lattn.x, u_cf[0].w, vpos, vnrm, u_scene[8], u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].rgb;
            rgb0 = mat0 * saturate(acc);
        }
        float al0 = (u_af01.x > 0.5f) ? a_col0.a : u_mat[0].a;
        o_col0 = float4(rgb0, al0);
    } else {
        o_col0 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    if (numcol > 1.5f) {
        float3 mat1 = (u_cf[1].x > 0.5f) ? a_col1.rgb : u_mat[1].rgb;
        float3 rgb1 = mat1;
        if (u_cf[1].z > 0.5f) {
            float3 acc = (u_cf[1].y > 0.5f) ? a_col1.rgb : u_amb[1].rgb;
            if (nlights > 0.5f && u_scene[27].z > 0.5f) acc += eval_l2s(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[7], u_scene[15], u_scene[19], u_scene[23]) * u_scene[11].rgb;
            if (nlights > 1.5f && u_scene[28].z > 0.5f) acc += eval_l2s(lattn.z, u_cf[1].w, vpos, vnrm, u_scene[8], u_scene[16], u_scene[20], u_scene[24]) * u_scene[12].rgb;
            rgb1 = mat1 * saturate(acc);
        }
        float al1 = (u_af01.y > 0.5f) ? a_col1.a : u_mat[1].a;
        o_col1 = float4(rgb1, al1);
    } else {
        o_col1 = float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    o_uv0 = eval_tg2(u_tg[0], u_tm[0], u_tm[1], u_tm[2], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv1 = eval_tg2(u_tg[1], u_tm[3], u_tm[4], u_tm[5], a_pos, a_nrm, o_col0, o_col1, a_uv0, a_uv1, a_uv2, a_uv3);
    o_uv2 = a_uv2;
    o_uv3 = a_uv3;
}
)";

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

/* Exact GX EFB-to-texture copy format conversion (matches render_gl.cpp kCopyFS):
 * preserves alpha and replicates single-channel intensity/R/G/B/A formats (I4/I8/R4/R8/A8)
 * into all four components so projected shadows (HSD_Shadow) don't smear solid black. */
static const char* kCopyFragCg = R"(
float4 main(
    float2 v_uv : TEXCOORD0,
    uniform sampler2D u_tex : TEXUNIT0,
    uniform float4 u_mode
) : COLOR {
    float4 c = tex2D(u_tex, v_uv);
    int fmt = (int)(u_mode.x + 0.5f);
    bool intensity = (u_mode.y > 0.5f);
    if (intensity) {
        float y = saturate(dot(c.rgb, float3(0.257f, 0.504f, 0.098f)) + (16.0f / 255.0f));
        c.rgb = float3(y, y, y);
        if (fmt == 0) {
            float q = floor(floor(y * 255.0f + 0.5f) / 16.0f) / 15.0f;
            c = float4(q, q, q, q);
        } else if (fmt == 1) {
            c = float4(y, y, y, y);
        }
    }
    if (fmt == 7) {
        c = float4(c.a, c.a, c.a, c.a);
    } else if (fmt == 0 && !intensity) {
        float q = floor(c.r * 15.0f + 0.5f) / 15.0f;
        c = float4(q, q, q, q);
    } else if (fmt == 8 || (fmt == 1 && !intensity)) {
        c = float4(c.r, c.r, c.r, c.r);
    } else if (fmt == 9) {
        c = float4(c.g, c.g, c.g, c.g);
    } else if (fmt == 10) {
        c = float4(c.b, c.b, c.b, c.b);
    } else if (fmt == 11) {
        c = float4(c.g, c.g, c.g, c.r);
    } else if (fmt == 12) {
        c = float4(c.b, c.b, c.b, c.g);
    }
    if (fmt == 4) c.a = 1.0f;
    return c;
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

struct VgxmTevFrag {
    VgxmShader* fs = nullptr;
    VgxmUniform u_reg[4] = {};
    VgxmUniform u_kstage[16] = {};
    VgxmUniform u_alpharef = {};
    uint8_t slot_map[4] = {0xFF, 0xFF, 0xFF, 0xFF};
    uint32_t nstages = 1;
    uint8_t uses_reg_mask = 0;
    uint8_t used_uv_mask = 0;
    bool uses_konst = false;
    bool has_any_fu = false;
    bool uses_col1 = false;
    uint32_t mru_pkey[2] = {~0u, ~0u};
    VgxmPipeline* mru_pipe[2] = {nullptr, nullptr};
    std::unordered_map<uint32_t, VgxmPipeline*> pipes; /* key: (use_xf<<12) | bm */
};

struct VgxmStaticMesh {
    VgxmBuffer* vbo = nullptr;
    VgxmBuffer* ibo = nullptr;
    uint32_t index_count = 0;
    uint32_t vert_count = 0;
    float min_x = 0.0f, max_x = 0.0f;
    float min_y = 0.0f, max_y = 0.0f;
    float min_z = 0.0f, max_z = 0.0f;
    bool nicecard_right_ext = false;
};

static constexpr uint32_t kEfbRing = 3u;

struct VgxmTexEntry {
    VgxmTexture* tex = nullptr;
    VgxmTarget*  fbo_ring[kEfbRing] = {nullptr, nullptr, nullptr}; /* Ring-buffered EFB-copy targets */
    uint8_t fbo_slot = 0;
    uint8_t fbo_fmt = 0xFF;
    bool fbo_has_depth = false;
    uint8_t fmt = 0; /* 0 = RGBA8, 1 = I8 (U8_RRRR), 2 = IA8 (L8A8) */
    uint32_t w = 0, h = 0;
    uint8_t wrap_s = 0xFF;
    uint8_t wrap_t = 0xFF;
    bool pow2 = true;
    uint8_t widescreen_bg_kind = 0;
    uint8_t fbo_wrap_s[kEfbRing] = {0xFF, 0xFF, 0xFF};
    uint8_t fbo_wrap_t[kEfbRing] = {0xFF, 0xFF, 0xFF};
};

struct BlitVert {
    float x, y, u, v;
};

struct VitaRenderProfile {
    double vbuf_ms = 0;
    double draw_ms = 0;
    double swap_ms = 0;
};
VitaRenderProfile g_vita_rprof;

/* Global VitaGXM resources */
static VgxmShader* g_vs = nullptr;
static VgxmShader* g_vs_xf = nullptr;
static VgxmShader* g_vs_xf_skin = nullptr;
static VgxmShader* g_vs_xf_unlit = nullptr;
static VgxmShader* g_vs_xf_lit2 = nullptr;
static VgxmShader* g_vs_xf_spot2 = nullptr;
static VgxmShader* g_vs_xf_fast2 = nullptr;
static VgxmShader* g_vs_xf_spec2 = nullptr;
static VgxmShader* g_blit_vs = nullptr;
static VgxmShader* g_blit_fs = nullptr;
static VgxmShader* g_copy_fs = nullptr;
static VgxmPipeline* g_blit_pipe = nullptr;
static VgxmPipeline* g_copy_pipe = nullptr;
static VgxmPipeline* g_stencil_mask_pipe = nullptr;
static VgxmUniform g_copy_u_mode{};
static VgxmTexture* g_white_tex = nullptr;
static VgxmTexture* g_black_tex = nullptr;
static VgxmTexture* g_pmini_cream_tex = nullptr;
static VgxmTarget* g_efb_targets[kEfbRing] = {nullptr, nullptr, nullptr};
static uint32_t g_efb_slot = 0u;
static VgxmTarget* g_direct_copy_target = nullptr;
static uint32_t g_direct_copy_w = 0u;
static uint32_t g_direct_copy_h = 0u;
static uint32_t g_direct_copy_tex_id = 0u;
static uint8_t  g_direct_copy_slot = 0u;
static inline VgxmTarget* cur_efb_target() {
    return g_direct_copy_target ? g_direct_copy_target : g_efb_targets[g_efb_slot];
}

static bool  g_pass_direct_bb = false;
static float g_pass_eff_w = (float)EFB_W;
static float g_pass_eff_h = (float)EFB_H;
static uint32_t g_xf_mode_hits[8] = {};
static uint32_t g_xf_rej[5] = {}; // 0:tg, 1:nc2_col1, 2:af, 3:attn, 4:nl
static uint32_t g_direct_bb_frames = 0u;
static uint32_t g_efb_fbo_frames = 0u;
static uint32_t g_direct_copy_frames = 0u;
static uint32_t g_skip_at0_hits = 0u;

/* Fast pre-resolved vertex uniform handles (direct memcpy, zero sceGxmSetUniformDataF overhead) */
static VgxmUniform g_vu_proj{};
static VgxmUniform g_vu_vp_a{};
static VgxmUniform g_vu_vp_b{};

struct VgxmXfUniforms {
    VgxmUniform pm, nm, meta;
    VgxmUniform mat, amb, cf, af;
    VgxmUniform tg, tm;
};
static VgxmXfUniforms g_vxf{};
static VgxmXfUniforms g_vxfs{};

struct VgxmXfFastUniforms {
    VgxmUniform pm, nm, mat0, amb0, cf0;
};
static VgxmXfFastUniforms g_vxf_unlit{};
static VgxmXfFastUniforms g_vxf_lit2{};
static VgxmXfFastUniforms g_vxf_spot2{};
static VgxmXfUniforms g_vxf_fast2{};
static VgxmXfUniforms g_vxf_spec2{};

struct TevSerialCacheEntry {
    uint32_t serial = 0;
    VgxmTevFrag* frag = nullptr;
};
static TevSerialCacheEntry g_tev_serial_cache[4][256];

static inline bool is_ui_proj(const float p[7]) {
    // Bit 0 = GX_ORTHOGRAPHIC; Bit 1 = exact lbl_803504F4 UI/HUD/Pokeball-curtain camera
    // tagged by hle_GXSetProjection on Vita. Never matches 3D world cameras!
    return (((int)p[6]) & 3) != 0;
}

static constexpr float kVitaWideWx = (4.0f / 3.0f) / (960.0f / 544.0f);

static inline bool is_native_16_9_persp(const float p[7]) {
    const int ptype = (int)p[6];
    return ((ptype & 4) != 0) ||
           ((ptype & 3) == 0 && fabsf(p[0]) > 1e-4f && fabsf(p[2] / p[0]) > 1.55f);
}

static inline bool is_ui_untex_fade_candidate(const PixelState& st, bool is_static_mesh, bool* out_black_only = nullptr) {
    // 1-stage untextured solid-color quads on UI/ortho cameras:
    //   bp[0x00] bits 10..13 == 0 (1 TEV stage)
    if (((st.bp[0x00] >> 10) & 0xFu) != 0u) return false;
    const uint32_t c0_low = st.bp[0xC0] & 0xFFFFu;
    if (!is_static_mesh) {
        // bp[0xC0] low 16 bits == 0xFFFA (GX_PASSCLR: vertex color RAS0 directly) or 0xFFF2 (C0).
        if (c0_low != 0xFFFAu && c0_low != 0xFFF2u) return false;
        if (is_ui_proj(st.proj)) return true;
        if (st.view_space != 0 && (((st.bp[0x40] >> 1) & 7u) == 7u)) return true;
        return false;
    }
    if (!is_ui_proj(st.proj) || st.tex_id[0] != 0u) return false;
    if (c0_low == 0xFFF2u) {
        const uint32_t ra = st.tev_reg[1][0], bg = st.tev_reg[1][1];
        const bool is_black = ((ra & 0x7FFu) == 0u && ((bg >> 12) & 0x7FFu) == 0u && (bg & 0x7FFu) == 0u);
        if (out_black_only) *out_black_only = is_black;
        return true;
    }
    if (c0_low == 0xFFFAu) {
        if (out_black_only) *out_black_only = false;
        return true;
    }
    return false;
}

static std::vector<VgxmTexEntry> g_textures;
static uint8_t g_batch_ws_bg_kind = 0;
static float   g_batch_ws_bg_proj[7] = {};
static bool    g_batch_eyecatch_bg = false;
static float   g_batch_eyecatch_proj[7] = {};
static bool    g_batch_nicecard_bg = false;

static inline uint8_t tex_widescreen_bg_kind(const PixelState& st) {
    const uint32_t tid = st.tex_id[0];
    return (tid != 0u && tid < g_textures.size()) ? g_textures[tid].widescreen_bg_kind : 0u;
}

static inline bool is_fullscreen_43_yuv_video(const PixelState& st) {
    if (!is_ui_proj(st.proj)) return false;
    const uint32_t t0 = st.tex_id[0];
    if (t0 == 0u || t0 >= g_textures.size()) return false;
    const VgxmTexEntry& vt = g_textures[t0];
    return vt.fmt == 1u && vt.w >= 512u && vt.h >= 400u;
}

static inline bool same_proj7(const float a[7], const float b[7]) {
    return memcmp(a, b, 7u * sizeof(float)) == 0;
}

static inline bool proj_point_ndc_xy(const float p[7], float x, float y, float z, float& out_nx, float& out_ny) {
    if (((int)p[6] & 1) != 0) {
        out_nx = p[0] * x + p[1];
        out_ny = p[2] * y + p[3];
        return true;
    }
    const float w = -z;
    if (w <= 1e-4f) return false;
    out_nx = (p[0] * x + p[1] * z) / w;
    out_ny = (p[2] * y + p[3] * z) / w;
    return true;
}

// Verify a candidate fade/letterbox draw genuinely spans the full 4:3 width
// so smaller UI quads (Yes/No button highlights, dialog borders, shadows) stay 4:3 aligned.
static bool is_dynamic_full_width_16_9(const PixelState& st, const Batch& b, const Cmd& c) {
    const uint8_t k = tex_widescreen_bg_kind(st);
    if (k == 2u || k == 3u || k == 6u || k == 7u) return true;
    if (k == 1u || k == 4u) return false;
    if (g_batch_ws_bg_kind == 2u && st.tex_id[0] == 0u && same_proj7(st.proj, g_batch_ws_bg_proj)) return true;
    const bool solid_tex_fade = (k == 5u && is_ui_proj(st.proj));
    if (!solid_tex_fade && !is_ui_untex_fade_candidate(st, false)) return false;
    const size_t nv = b.verts.size();
    const size_t ni = b.indices.size();
    if (c.count == 0 || c.first + c.count > ni) return false;
    const float nx_scale = is_native_16_9_persp(st.proj) ? (1.0f / kVitaWideWx) : 1.0f;
    float min_nx = 1e9f, max_nx = -1e9f;
    bool any = false;
    const uint32_t limit = (c.count < 64u) ? c.count : 64u;
    for (uint32_t k0 = 0; k0 < limit; k0++) {
        const uint32_t idx = b.indices[c.first + k0];
        if (idx >= nv) continue;
        const GpuVertex& v = b.verts[idx];
        float nx = 0.0f, ny = 0.0f;
        if (proj_point_ndc_xy(st.proj, v.pos[0], v.pos[1], v.pos[2], nx, ny)) {
            nx *= nx_scale;
            if (nx < min_nx) min_nx = nx;
            if (nx > max_nx) max_nx = nx;
            any = true;
        }
    }
    return any && min_nx <= -0.92f && max_nx >= 0.92f;
}

static bool is_static_full_width_16_9(const PixelState& st, const VgxmStaticMesh& sm, const GpuXfState& xf) {
    const uint8_t k = tex_widescreen_bg_kind(st);
    if (k == 2u || k == 3u || k == 6u || k == 7u) return true;
    if (k == 1u || k == 4u) return false;
    // Live Pokemon Mini tiled backdrop: stretch untextured blue checkerboard backing in lockstep with the tiles!
    if (g_batch_ws_bg_kind == 2u && st.tex_id[0] == 0u && same_proj7(st.proj, g_batch_ws_bg_proj)) return true;
    // Pokemon Channel eyecatcher bumps: stretch the 4 untextured solid-black vignette/bar masks
    // (t_eyecatcher_mask_daen/jouge/maru/yoko) to 16:9 ONLY when an actual eyecatcher backdrop is
    // active in the final fullscreen pass (never in the 3D Bedroom!). Note that bg_bikkuri/sky/white
    // use fov=78.33 while the masks use fov=41.54, so we match any perspective camera here rather than
    // requiring same_proj7(st.proj, g_batch_eyecatch_proj).
    const bool is_flat_plane = ((sm.max_z - sm.min_z) < 0.01f) || ((sm.max_y - sm.min_y) < 0.01f);
    if (g_batch_eyecatch_bg && st.tex_id[0] == 0u && is_flat_plane &&
        (((int)st.proj[6] & 1) == 0) &&
        xf.mat[0][0] <= 0.01f && xf.mat[0][1] <= 0.01f && xf.mat[0][2] <= 0.01f) {
        return true;
    }
    // Kind 5 (system_fade_black/white, t_eyecatcher_bg_white): allow UI/ortho cams OR flat fullscreen backdrop quads
    // (t_eyecatcher_bg_white uses a perspective camera, and the min/max NDC check below rejects any 3D prop).
    const bool solid_tex_fade = (k == 5u && (is_ui_proj(st.proj) || (sm.max_z - sm.min_z) < 0.01f));
    bool black_only = false;
    const bool untex_fade = !solid_tex_fade && is_ui_untex_fade_candidate(st, true, &black_only);
    const bool case_frame = !solid_tex_fade && !untex_fade && (g_batch_ws_bg_kind == 1u) && st.tex_id[0] == 0u &&
                            same_proj7(st.proj, g_batch_ws_bg_proj);
    if (!solid_tex_fade && !untex_fade && !case_frame) return false;
    const float xs[2] = { sm.min_x, sm.max_x };
    const float ys[2] = { sm.min_y, sm.max_y };
    const float zs[2] = { sm.min_z, sm.max_z };
    const float* m = xf.posmtx;
    const float nx_scale = is_native_16_9_persp(st.proj) ? (1.0f / kVitaWideWx) : 1.0f;
    float min_nx = 1e9f, max_nx = -1e9f;
    float min_ny = 1e9f, max_ny = -1e9f;
    bool any = false;
    for (int ix = 0; ix < 2; ix++) {
        for (int iy = 0; iy < 2; iy++) {
            for (int iz = 0; iz < 2; iz++) {
                const float x = xs[ix], y = ys[iy], z = zs[iz];
                const float vx = m[0] * x + m[1] * y + m[2] * z + m[3];
                const float vy = m[4] * x + m[5] * y + m[6] * z + m[7];
                const float vz = m[8] * x + m[9] * y + m[10] * z + m[11];
                float nx = 0.0f, ny = 0.0f;
                if (proj_point_ndc_xy(st.proj, vx, vy, vz, nx, ny)) {
                    nx *= nx_scale;
                    if (nx < min_nx) min_nx = nx;
                    if (nx > max_nx) max_nx = nx;
                    if (ny < min_ny) min_ny = ny;
                    if (ny > max_ny) max_ny = ny;
                    any = true;
                }
            }
        }
    }
    if (!any) return false;
    if (solid_tex_fade) {
        const bool ok = min_nx <= -0.92f && max_nx >= 0.92f && min_ny <= -0.92f && max_ny >= 0.92f;
        // t_eyecatcher_bg_white (kind 5 on perspective camera, fullscreen flat quad): also enable
        // eyecatcher black-mask stretching for subsequent draws in the same projection.
        if (ok && !is_ui_proj(st.proj)) {
            g_batch_eyecatch_bg = true;
            memcpy(g_batch_eyecatch_proj, st.proj, sizeof(g_batch_eyecatch_proj));
        }
        return ok;
    }
    if (untex_fade) {
        if (black_only) return min_nx <= -0.92f && max_nx >= 0.92f;
        // Non-black untextured transitions (white/colored fades, iris/slat wipes) must span full screen
        return min_nx <= -0.94f && max_nx >= 0.94f && min_ny <= -0.94f && max_ny >= 0.94f;
    }
    // Pokemon Mini outer blue rounded case border (strictly outer edge, keeps inner tray cutouts aligned to cartridges!)
    return min_nx <= -0.94f && max_nx >= 0.94f && min_ny <= -0.94f && max_ny >= 0.94f;
}

static inline bool is_cursor_zclear_cmd(const PixelState& st, const Batch& b, const Cmd& c,
                                        float& out_cx, float& out_cy) {
    if (c.type != CmdType::Draw || c.static_mesh_id != 0u || c.count != 6u) return false;
    if (!is_ui_proj(st.proj)) return false;
    // fn_800AC54C (only caller: fn_8002AF48 cursor pass): Z-only clear (color/alpha write OFF, Z enable+ALWAYS+write)
    if ((st.bp[0x41] & 0x18u) != 0u) return false;
    if ((st.bp[0x40] & 0x1Fu) != 0x1Fu) return false;
    const size_t nv = b.verts.size();
    const size_t ni = b.indices.size();
    if (c.first + c.count > ni) return false;
    float min_nx = 1e9f, max_nx = -1e9f, min_ny = 1e9f, max_ny = -1e9f;
    bool any = false;
    for (uint32_t k = 0; k < c.count; k++) {
        const uint32_t idx = b.indices[c.first + k];
        if (idx >= nv) continue;
        const GpuVertex& v = b.verts[idx];
        float nx = 0.0f, ny = 0.0f;
        if (proj_point_ndc_xy(st.proj, v.pos[0], v.pos[1], v.pos[2], nx, ny)) {
            if (nx < min_nx) min_nx = nx;
            if (nx > max_nx) max_nx = nx;
            if (ny < min_ny) min_ny = ny;
            if (ny > max_ny) max_ny = ny;
            any = true;
        }
    }
    if (!any) return false;
    const float span_x = max_nx - min_nx;
    // Distinguish small cursor Z-clear (fn_800AC54C) from full-screen UI Z-clear (fn_800AC3B4, span_x ~= 2.0)
    if (span_x <= 0.02f || span_x >= 1.25f) return false;
    out_cx = 0.5f * (min_nx + max_nx);
    out_cy = 0.5f * (min_ny + max_ny);
    return true;
}

static bool is_static_cursor_badge(const PixelState& st, const VgxmStaticMesh& sm, const GpuXfState& xf,
                                   float cur_nx, float cur_ny) {
    const float xs[2] = { sm.min_x, sm.max_x };
    const float ys[2] = { sm.min_y, sm.max_y };
    const float zs[2] = { sm.min_z, sm.max_z };
    const float* m = xf.posmtx;
    float min_nx = 1e9f, max_nx = -1e9f, min_ny = 1e9f, max_ny = -1e9f;
    bool any = false;
    for (int ix = 0; ix < 2; ix++) {
        for (int iy = 0; iy < 2; iy++) {
            for (int iz = 0; iz < 2; iz++) {
                const float x = xs[ix], y = ys[iy], z = zs[iz];
                const float vx = m[0] * x + m[1] * y + m[2] * z + m[3];
                const float vy = m[4] * x + m[5] * y + m[6] * z + m[7];
                const float vz = m[8] * x + m[9] * y + m[10] * z + m[11];
                float nx = 0.0f, ny = 0.0f;
                if (proj_point_ndc_xy(st.proj, vx, vy, vz, nx, ny)) {
                    if (nx < min_nx) min_nx = nx;
                    if (nx > max_nx) max_nx = nx;
                    if (ny < min_ny) min_ny = ny;
                    if (ny > max_ny) max_ny = ny;
                    any = true;
                }
            }
        }
    }
    if (!any) return false;
    const float span_x = max_nx - min_nx;
    const float span_y = max_ny - min_ny;
    if (span_x >= 0.65f || span_y >= 0.45f) return false;
    const float cx = 0.5f * (min_nx + max_nx);
    const float cy = 0.5f * (min_ny + max_ny);
    const float dy = cur_ny - cy;
    return fabsf(cx - cur_nx) < 0.55f && dy > -0.25f && dy < 0.65f;
}

static bool is_dynamic_cursor_badge(const PixelState& st, const Batch& b, const Cmd& c,
                                    float cur_nx, float cur_ny) {
    const size_t nv = b.verts.size();
    const size_t ni = b.indices.size();
    if (c.count == 0 || c.first + c.count > ni) return false;
    float min_nx = 1e9f, max_nx = -1e9f, min_ny = 1e9f, max_ny = -1e9f;
    bool any = false;
    const uint32_t limit = (c.count < 64u) ? c.count : 64u;
    for (uint32_t k = 0; k < limit; k++) {
        const uint32_t idx = b.indices[c.first + k];
        if (idx >= nv) continue;
        const GpuVertex& v = b.verts[idx];
        float nx = 0.0f, ny = 0.0f;
        if (proj_point_ndc_xy(st.proj, v.pos[0], v.pos[1], v.pos[2], nx, ny)) {
            if (nx < min_nx) min_nx = nx;
            if (nx > max_nx) max_nx = nx;
            if (ny < min_ny) min_ny = ny;
            if (ny > max_ny) max_ny = ny;
            any = true;
        }
    }
    if (!any) return false;
    const float span_x = max_nx - min_nx;
    const float span_y = max_ny - min_ny;
    if (span_x >= 0.65f || span_y >= 0.45f) return false;
    const float cx = 0.5f * (min_nx + max_nx);
    const float cy = 0.5f * (min_ny + max_ny);
    const float dy = cur_ny - cy;
    return fabsf(cx - cur_nx) < 0.55f && dy > -0.25f && dy < 0.65f;
}

static inline bool state_scissor_4_3(const PixelState& st, bool full_width_16_9, bool unclip_4_3) {
    const bool main_vp = (fabsf(st.viewport[0]) >= 300.0f);
    if (!main_vp) return false;
    if (!is_ui_proj(st.proj)) return false;
    return !full_width_16_9 && !unclip_4_3;
}

static inline bool state_clip_4_3(const PixelState& st, bool is_static_mesh) {
    // 4:3 UI clipping is now performed in hardware via sceGxm stencil + region clip
    // with ZERO shader WPOS / discard punch-through overhead on SGX543!
    (void)st; (void)is_static_mesh;
    return false;
}

static inline bool state_skip_zero_at(const PixelState& st, bool allow_alpha_write) {
    const uint32_t* bp = st.bp;
    const uint32_t r0 = bp[0xF3] & 0xFFu;
    const uint32_t r1 = (bp[0xF3] >> 8) & 0xFFu;
    const uint32_t af = (bp[0xF3] >> 16) & 0xFFu;
    const uint32_t f0 = af & 7u, f1 = (af >> 3) & 7u, logic = (af >> 6) & 3u;
    // Equivalent to (alpha > 0) for 8-bit alpha: (a > 0), (a != 0), or (a >= 1/255)
    const bool nz0 = (f0 == 4u && r0 == 0u) || (f0 == 5u && r0 == 0u) || (f0 == 6u && r0 == 1u);
    const bool nz1 = (f1 == 4u && r1 == 0u) || (f1 == 5u && r1 == 0u) || (f1 == 6u && r1 == 1u);
    const bool is_gt0 = (logic == 0u && ((nz0 && (nz1 || f1 == 7u)) || (nz1 && f0 == 7u))) ||
                        (logic == 1u && nz0 && nz1);
    if (!is_gt0) return false;
    // Depth write disabled (bp[0x40] bit 4 == 0)
    if ((bp[0x40] & 0x10u) != 0u) return false;
    // Blend enabled (bit 0 == 1), !sub (bit 11 == 0), src = SRC_ALPHA (4), dst = INV_SRC_ALPHA (5).
    // When rendering to the final swapchain without DST_ALPHA blending, alpha_update (bit 4) is unused.
    const uint32_t bm = bp[0x41];
    const uint32_t bm_mask = allow_alpha_write ? 0x801u : 0x811u;
    if ((bm & bm_mask) != 0x001u) return false;
    if (((bm >> 8) & 7u) != 4u || ((bm >> 5) & 7u) != 5u) return false;
    return true;
}

struct SceneUboData {
    float proj[16];     // u_scene[0..3]
    float vp_a[4];      // u_scene[4]
    float vp_b[4];      // u_scene[5]
    float lattn[4];     // u_scene[6]
    float lp[4][4];     // u_scene[7..10]   (lights 0..3; fast 0-2L shaders read u_scene[0..30] unchanged)
    float lc[4][4];     // u_scene[11..14]
    float ld[4][4];     // u_scene[15..18]
    float lcos[4][4];   // u_scene[19..22]
    float ldist[4][4];  // u_scene[23..26]
    float lm[4][4];     // u_scene[27..30]
    float lp2[4][4];    // u_scene[31..34]  (lights 4..7; full VS only)
    float lc2[4][4];    // u_scene[35..38]
    float ld2[4][4];    // u_scene[39..42]
    float lcos2[4][4];  // u_scene[43..46]
    float ldist2[4][4]; // u_scene[47..50]
    float lm2[4][4];    // u_scene[51..54]
};
static_assert(sizeof(SceneUboData) == 55u * 16u, "SceneUboData must be 55 float4s");

static const char* kVgxmBundledCacheDir = "app0:vgxm_cache";
static const char* kVgxmShaderCacheDir = "ux0:data/pokechan/vgxm_cache";

static VgxmShader* load_shader_bundled_or_cached(const char* cg_source, size_t cg_len, VgxmShaderStage stage) {
    if (!cg_source) return nullptr;
    const size_t len = cg_len ? cg_len : strlen(cg_source);
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)(unsigned char)cg_source[i];
        h *= 0x100000001B3ULL;
    }
    h ^= (stage == VGXM_STAGE_VERTEX) ? 0x56455254ULL : 0x46524147ULL;

    char bundled_path[128];
    snprintf(bundled_path, sizeof(bundled_path), "%s/%c_%016llx.gxp",
             kVgxmBundledCacheDir, (stage == VGXM_STAGE_VERTEX) ? 'v' : 'f', (unsigned long long)h);
    if (FILE* f = fopen(bundled_path, "rb")) {
        if (fseek(f, 0, SEEK_END) == 0) {
            long sz = ftell(f);
            if (sz >= 16L && fseek(f, 0, SEEK_SET) == 0) {
                std::vector<uint8_t> buf((size_t)sz);
                if (fread(buf.data(), 1, (size_t)sz, f) == (size_t)sz) {
                    fclose(f);
                    if (VgxmShader* sh = vgxm_shader_from_gxp(buf.data(), buf.size(), stage)) {
                        return sh;
                    }
                    f = nullptr;
                }
            }
        }
        if (f) fclose(f);
    }
    return vgxm_shader_from_cg_cached(kVgxmShaderCacheDir, cg_source, len, stage);
}

static std::unordered_map<VitaTevKey, VgxmTevFrag, VitaTevKeyHash> g_frags;
static std::vector<VgxmStaticMesh> g_static_meshes;
static const char* g_pending_shot_path = nullptr;
void vita_request_screenshot(const char* path) { g_pending_shot_path = path; }
static uint32_t g_last_disp_w = 640u;
static uint32_t g_last_disp_h = 448u;
static bool g_in_frame = false;
static bool g_in_efb_pass = false;
static bool g_efb_need_clear = true;
static VgxmClear g_efb_pending_clear = { true, 0.0f, 0.0f, 0.0f, 1.0f, true, 1.0f, true, 0 };

static const VgxmDepthFunc kDepthFunc[8] = {
    VGXM_DEPTH_NEVER, VGXM_DEPTH_LESS, VGXM_DEPTH_EQUAL, VGXM_DEPTH_LEQUAL,
    VGXM_DEPTH_GREATER, VGXM_DEPTH_NOTEQUAL, VGXM_DEPTH_GEQUAL, VGXM_DEPTH_ALWAYS
};
static const SceGxmBlendFactor kBlendSrc[8] = {
    SCE_GXM_BLEND_FACTOR_ZERO, SCE_GXM_BLEND_FACTOR_ONE,
    SCE_GXM_BLEND_FACTOR_DST_COLOR, SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
    SCE_GXM_BLEND_FACTOR_SRC_ALPHA, SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
    SCE_GXM_BLEND_FACTOR_DST_ALPHA, SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_ALPHA
};
static const SceGxmBlendFactor kBlendDst[8] = {
    SCE_GXM_BLEND_FACTOR_ZERO, SCE_GXM_BLEND_FACTOR_ONE,
    SCE_GXM_BLEND_FACTOR_SRC_COLOR, SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
    SCE_GXM_BLEND_FACTOR_SRC_ALPHA, SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
    SCE_GXM_BLEND_FACTOR_DST_ALPHA, SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_ALPHA
};
static const VgxmWrap kWrapMode[4] = {
    VGXM_WRAP_CLAMP, VGXM_WRAP_REPEAT, VGXM_WRAP_MIRROR, VGXM_WRAP_REPEAT
};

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

static VitaTevKey make_vita_tev_key(const PixelState& st, bool clip_4_3 = false, bool skip_zero_at = false) {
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
    bool always_pass = skip_zero_at;
    if (!always_pass) {
        if (logic == 0) always_pass = (c0 == 1 && c1 == 1);
        else if (logic == 1) always_pass = (c0 == 1 || c1 == 1);
        else if (c0 >= 0 && c1 >= 0) always_pass = (logic == 2) ? (c0 != c1) : (c0 == c1);
    }
    k.alpha_func = (always_pass ? 0x3Fu : af) | (clip_4_3 ? 0x100u : 0u);
    return k;
}

static std::string gen_vita_cg_frag(const VitaTevKey& k) {
    static const char* kColorIn[16] = {
        "prev.rgb", "prev.aaa", "c0.rgb", "c0.aaa",
        "c1.rgb", "c1.aaa", "c2.rgb", "c2.aaa",
        "tex.rgb", "tex.aaa", "ras.rgb", "ras.aaa",
        "half3(1.0h,1.0h,1.0h)", "half3(0.5h,0.5h,0.5h)", "konst.rgb", "half3(0.0h,0.0h,0.0h)"
    };
    static const char* kAlphaIn[8] = {
        "prev.a", "c0.a", "c1.a", "c2.a", "tex.a", "ras.a", "konst.a", "0.0h"
    };
    static const char* kDest[4] = {"prev", "c0", "c1", "c2"};
    const bool clip_4_3 = (k.alpha_func & 0x100u) != 0u;
    const uint32_t af_bits = k.alpha_func & 0xFFu;

    // Pre-scan active stages to eliminate dead varyings, dead uniforms, and dead texture fetches on SGX543.
    bool need_col0 = false, need_col1 = false;
    uint8_t need_uv_mask = 0u;
    uint8_t need_reg_init_mask = 0u;
    uint8_t reg_rgb_written = 0u, reg_a_written = 0u;
    uint16_t need_k_mask = 0u;
    bool stage_uses_tex[16] = {};
    bool stage_uses_ras[16] = {};
    bool stage_uses_konst[16] = {};

    auto mark_cin = [&](uint32_t in, uint32_t st) {
        if (in < 8u) {
            uint32_t r = in >> 1;
            bool is_a = (in & 1u) != 0u;
            if (is_a) { if (!(reg_a_written & (1u << r))) need_reg_init_mask |= (uint8_t)(1u << r); }
            else      { if (!(reg_rgb_written & (1u << r))) need_reg_init_mask |= (uint8_t)(1u << r); }
        } else if (in == 8u || in == 9u) {
            stage_uses_tex[st] = true;
        } else if (in == 10u || in == 11u) {
            stage_uses_ras[st] = true;
        } else if (in == 14u) {
            stage_uses_konst[st] = true;
            need_k_mask |= (uint16_t)(1u << st);
        }
    };
    auto mark_ain = [&](uint32_t in, uint32_t st) {
        if (in < 4u) {
            if (!(reg_a_written & (1u << in))) need_reg_init_mask |= (uint8_t)(1u << in);
        } else if (in == 4u) {
            stage_uses_tex[st] = true;
        } else if (in == 5u) {
            stage_uses_ras[st] = true;
        } else if (in == 6u) {
            stage_uses_konst[st] = true;
            need_k_mask |= (uint16_t)(1u << st);
        }
    };

    for (uint32_t st = 0; st < k.nstages && st < 16u; st++) {
        uint32_t ord = (k.order[st / 2] >> ((st & 1) * 12)) & 0xFFF;
        uint32_t coord = (ord >> 3) & 7;
        bool tex_en = ((ord >> 6) & 1) != 0;
        uint32_t chan = (ord >> 7) & 7;
        uint32_t cenv = k.cenv[st], aenv = k.aenv[st];

        uint32_t cd = cenv & 15, cc = (cenv >> 4) & 15, cb = (cenv >> 8) & 15, ca = (cenv >> 12) & 15;
        uint32_t cbias = (cenv >> 16) & 3, cdest = (cenv >> 22) & 3;
        mark_cin(cd, st);
        if (cbias != 3u) {
            if (ca == cb) { mark_cin(ca, st); }
            else if (cc == 15u) { mark_cin(ca, st); }
            else if (cc == 12u) { mark_cin(cb, st); }
            else {
                if (ca != 15u) mark_cin(ca, st);
                if (cb != 15u) mark_cin(cb, st);
                mark_cin(cc, st);
            }
        } else {
            mark_cin(ca, st); mark_cin(cb, st); mark_cin(cc, st);
        }

        uint32_t ad = (aenv >> 4) & 7, ac = (aenv >> 7) & 7, ab = (aenv >> 10) & 7, aa = (aenv >> 13) & 7;
        uint32_t abias = (aenv >> 16) & 3, adest = (aenv >> 22) & 3;
        mark_ain(ad, st);
        if (abias != 3u) {
            if (aa == ab) { mark_ain(aa, st); }
            else if (ac == 7u) { mark_ain(aa, st); }
            else {
                if (aa != 7u) mark_ain(aa, st);
                if (ab != 7u) mark_ain(ab, st);
                mark_ain(ac, st);
            }
        } else {
            mark_ain(aa, st); mark_ain(ab, st); mark_ain(ac, st);
        }

        reg_rgb_written |= (uint8_t)(1u << cdest);
        reg_a_written   |= (uint8_t)(1u << adest);

        if (stage_uses_tex[st] && tex_en) {
            uint32_t uv_idx = (coord < 4u) ? coord : 0u;
            need_uv_mask |= (uint8_t)(1u << uv_idx);
        }
        if (stage_uses_ras[st]) {
            if (chan == 0u) need_col0 = true;
            else if (chan == 1u) need_col1 = true;
        }
    }
    if (!(reg_rgb_written & 1u) || !(reg_a_written & 1u)) {
        need_reg_init_mask |= 1u;
    }

    // Collect actually-sampled texture units
    uint8_t need_tex_unit_mask = 0u;
    for (uint32_t st = 0; st < k.nstages && st < 16u; st++) {
        uint32_t ord = (k.order[st / 2] >> ((st & 1) * 12)) & 0xFFF;
        if (stage_uses_tex[st] && ((ord >> 6) & 1u)) {
            uint32_t map = ord & 7u;
            for (int u = 0; u < 4; u++) {
                if (k.slot_map[u] == map) { need_tex_unit_mask |= (uint8_t)(1u << u); break; }
            }
        }
    }

    std::string s;
    s.reserve(4096);
    s += clip_4_3 ? "// vgxm-tev-v4-fp16-opt-clip43\n" : "// vgxm-tev-v4-fp16-opt\n";
    s += "half4 main(\n";
    bool first_param = true;
    auto add_param = [&](const char* fmt, ...) {
        if (!first_param) s += ",\n";
        first_param = false;
        char buf[256];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        s += "    ";
        s += buf;
    };
    if (clip_4_3) add_param("float4 v_wpos : WPOS");
    if (need_col0) add_param("half4 v_col0 : COLOR0");
    if (need_col1) add_param("half4 v_col1 : COLOR1");
    for (int u = 0; u < 4; u++) {
        if (need_uv_mask & (1u << u)) add_param("float2 v_uv%d : TEXCOORD%d", u, u);
    }
    for (int u = 0; u < 4; u++) {
        if (need_tex_unit_mask & (1u << u)) add_param("uniform sampler2D u_tex%d : TEXUNIT%d", u, u);
    }
    for (int r = 0; r < 4; r++) {
        if (need_reg_init_mask & (1u << r)) add_param("uniform float4 u_reg%d", r);
    }
    for (uint32_t st = 0; st < k.nstages && st < 16u; st++) {
        if (need_k_mask & (1u << st)) add_param("uniform float4 u_k%u", st);
    }
    if (af_bits != 0x3Fu) add_param("uniform float4 u_alpharef");
    if (first_param) add_param("half4 v_col0 : COLOR0");
    s += "\n) : COLOR {\n";

    if (clip_4_3) {
        s += "    if (v_wpos.x < 117.0f || v_wpos.x > 843.0f) discard;\n";
    }
    for (int r = 0; r < 4; r++) {
        const bool needed = (r == 0) || ((need_reg_init_mask | reg_rgb_written | reg_a_written) & (1u << r)) != 0u;
        if (!needed) continue;
        if (need_reg_init_mask & (1u << r)) {
            appendf(s, "    half4 %s = (half4)u_reg%d;\n", kDest[r], r);
        } else {
            appendf(s, "    half4 %s = half4(0.0h, 0.0h, 0.0h, 0.0h);\n", kDest[r]);
        }
    }

    static const char* kBiasStr[3]  = {"", " + 0.5h", " - 0.5h"};
    static const char* kScaleStr[4] = {"", " * 2.0h", " * 4.0h", " * 0.5h"};
    bool rgb_clamped[4] = {false, false, false, false};
    bool a_clamped[4]   = {false, false, false, false};

    auto cin_sat = [&](uint32_t in) -> std::string {
        if (in >= 8u) return kColorIn[in]; // tex, ras, 1, 0.5, konst, 0 are already in [0,1]
        uint32_t r = in >> 1;
        bool is_a = (in & 1u) != 0u;
        if (is_a ? a_clamped[r] : rgb_clamped[r]) return kColorIn[in];
        return std::string("saturate(") + kColorIn[in] + ")";
    };
    auto ain_sat = [&](uint32_t in) -> std::string {
        if (in >= 4u) return kAlphaIn[in]; // tex, ras, konst, 0 are already in [0,1]
        if (a_clamped[in]) return kAlphaIn[in];
        return std::string("saturate(") + kAlphaIn[in] + ")";
    };

    for (uint32_t st = 0; st < k.nstages && st < 16u; st++) {
        uint32_t ord = (k.order[st / 2] >> ((st & 1) * 12)) & 0xFFF;
        uint32_t map = ord & 7;
        uint32_t coord = (ord >> 3) & 7;
        bool tex_en = (ord >> 6) & 1;
        uint32_t chan = (ord >> 7) & 7;
        uint32_t cenv = k.cenv[st], aenv = k.aenv[st];

        s += "    {\n";
        if (stage_uses_tex[st]) {
            if (tex_en) {
                int slot = 0;
                for (int u = 0; u < 4; u++) {
                    if (k.slot_map[u] == map) { slot = u; break; }
                }
                uint32_t uv_idx = (coord < 4) ? coord : 0;
                std::string tsw = cg_swizzle(k, (aenv >> 2) & 3);
                if (tsw == "rgba") {
                    appendf(s, "        half4 tex = (half4)tex2D(u_tex%d, v_uv%u);\n", slot, uv_idx);
                } else {
                    appendf(s, "        half4 tex = (half4)tex2D(u_tex%d, v_uv%u).%s;\n", slot, uv_idx, tsw.c_str());
                }
            } else {
                s += "        half4 tex = half4(1.0h, 1.0h, 1.0h, 1.0h);\n";
            }
        }

        if (stage_uses_ras[st]) {
            std::string rsw = cg_swizzle(k, aenv & 3);
            if (chan == 0) {
                if (rsw == "rgba") s += "        half4 ras = v_col0;\n";
                else appendf(s, "        half4 ras = v_col0.%s;\n", rsw.c_str());
            } else if (chan == 1) {
                if (rsw == "rgba") s += "        half4 ras = v_col1;\n";
                else appendf(s, "        half4 ras = v_col1.%s;\n", rsw.c_str());
            } else {
                s += "        half4 ras = half4(0.0h, 0.0h, 0.0h, 0.0h);\n";
            }
        }

        if (stage_uses_konst[st]) {
            appendf(s, "        half4 konst = (half4)u_k%u;\n", st);
        }

        {
            uint32_t d = cenv & 15, c = (cenv >> 4) & 15, b = (cenv >> 8) & 15, a = (cenv >> 12) & 15;
            uint32_t bias = (cenv >> 16) & 3, op = (cenv >> 18) & 1, clamp = (cenv >> 19) & 1;
            uint32_t scale = (cenv >> 20) & 3, dest = (cenv >> 22) & 3;
            std::string expr;
            if (bias != 3u) {
                std::string mix;
                bool mix_zero = false;
                if (a == b) {
                    if (a == 15u) mix_zero = true;
                    else mix = cin_sat(a);
                } else if (c == 15u) {
                    if (a == 15u) mix_zero = true;
                    else mix = cin_sat(a);
                } else if (c == 12u) {
                    if (b == 15u) mix_zero = true;
                    else mix = cin_sat(b);
                } else if (a == 15u) {
                    mix = "(" + cin_sat(b) + " * " + cin_sat(c) + ")";
                } else if (b == 15u) {
                    mix = "(" + cin_sat(a) + " * (half3(1.0h,1.0h,1.0h) - " + cin_sat(c) + "))";
                } else {
                    mix = "lerp(" + cin_sat(a) + ", " + cin_sat(b) + ", " + cin_sat(c) + ")";
                }
                if (d == 15u) {
                    if (mix_zero) expr = "half3(0.0h,0.0h,0.0h)";
                    else expr = op ? ("(-" + mix + ")") : mix;
                } else {
                    if (mix_zero) expr = kColorIn[d];
                    else expr = std::string("(") + kColorIn[d] + (op ? " - " : " + ") + mix + ")";
                }
                if (bias != 0u) expr = "(" + expr + kBiasStr[bias] + ")";
                if (scale != 0u) expr = "(" + expr + kScaleStr[scale] + ")";
            } else {
                std::string sa = cin_sat(a), sb = cin_sat(b), sc = cin_sat(c);
                appendf(s, "        half3 ca = %s, cb = %s, cc = %s;\n", sa.c_str(), sb.c_str(), sc.c_str());
                uint32_t mode = (scale << 1) | op;
                switch (mode) {
                case 0: expr = std::string(kColorIn[d]) + " + ((ca.r > cb.r) ? cc : half3(0.0h,0.0h,0.0h))"; break;
                case 1: expr = std::string(kColorIn[d]) + " + ((abs(ca.r - cb.r) < 0.002h) ? cc : half3(0.0h,0.0h,0.0h))"; break;
                case 6: expr = std::string(kColorIn[d]) + " + half3(ca.r > cb.r, ca.g > cb.g, ca.b > cb.b) * cc"; break;
                case 7: expr = std::string(kColorIn[d]) + " + half3(abs(ca.r-cb.r)<0.002h, abs(ca.g-cb.g)<0.002h, abs(ca.b-cb.b)<0.002h) * cc"; break;
                default: expr = std::string(kColorIn[d]) + " + ((ca.r > cb.r) ? cc : half3(0.0h,0.0h,0.0h))"; break;
                }
            }
            if (clamp) appendf(s, "        %s.rgb = saturate(%s);\n", kDest[dest], expr.c_str());
            else       appendf(s, "        %s.rgb = clamp(%s, -4.0h, 4.0h);\n", kDest[dest], expr.c_str());
            rgb_clamped[dest] = (clamp != 0u);
        }

        {
            uint32_t d = (aenv >> 4) & 7, c = (aenv >> 7) & 7, b = (aenv >> 10) & 7, a = (aenv >> 13) & 7;
            uint32_t bias = (aenv >> 16) & 3, op = (aenv >> 18) & 1, clamp = (aenv >> 19) & 1;
            uint32_t scale = (aenv >> 20) & 3, dest = (aenv >> 22) & 3;
            std::string expr;
            if (bias != 3u) {
                std::string mix;
                bool mix_zero = false;
                if (a == b) {
                    if (a == 7u) mix_zero = true;
                    else mix = ain_sat(a);
                } else if (c == 7u) {
                    if (a == 7u) mix_zero = true;
                    else mix = ain_sat(a);
                } else if (a == 7u) {
                    mix = "(" + ain_sat(b) + " * " + ain_sat(c) + ")";
                } else if (b == 7u) {
                    mix = "(" + ain_sat(a) + " * (1.0h - " + ain_sat(c) + "))";
                } else {
                    mix = "lerp(" + ain_sat(a) + ", " + ain_sat(b) + ", " + ain_sat(c) + ")";
                }
                if (d == 7u) {
                    if (mix_zero) expr = "0.0h";
                    else expr = op ? ("(-" + mix + ")") : mix;
                } else {
                    if (mix_zero) expr = kAlphaIn[d];
                    else expr = std::string("(") + kAlphaIn[d] + (op ? " - " : " + ") + mix + ")";
                }
                if (bias != 0u) expr = "(" + expr + kBiasStr[bias] + ")";
                if (scale != 0u) expr = "(" + expr + kScaleStr[scale] + ")";
            } else {
                std::string sa = ain_sat(a), sb = ain_sat(b), sc = ain_sat(c);
                appendf(s, "        half aa = %s, ab = %s, ac = %s;\n", sa.c_str(), sb.c_str(), sc.c_str());
                uint32_t mode = (scale << 1) | op;
                if (mode & 1) expr = std::string(kAlphaIn[d]) + " + ((abs(aa - ab) < 0.002h) ? ac : 0.0h)";
                else          expr = std::string(kAlphaIn[d]) + " + ((aa > ab) ? ac : 0.0h)";
            }
            if (clamp) appendf(s, "        %s.a = saturate(%s);\n", kDest[dest], expr.c_str());
            else       appendf(s, "        %s.a = clamp(%s, -4.0h, 4.0h);\n", kDest[dest], expr.c_str());
            a_clamped[dest] = (clamp != 0u);
        }
        s += "    }\n";
    }

    if (rgb_clamped[0] && a_clamped[0]) {
        s += "    half4 outc = prev;\n";
    } else {
        s += "    half4 outc = saturate(prev);\n";
    }
    if (af_bits != 0x3Fu) {
        static const char* kCmp[8] = {
            "false",
            "(outc.a < %s - 0.002h)",
            "(abs(outc.a - %s) <= 0.002h)",
            "(outc.a <= %s + 0.002h)",
            "(outc.a > %s + 0.002h)",
            "(abs(outc.a - %s) > 0.002h)",
            "(outc.a >= %s - 0.002h)",
            "true"
        };
        static const char* kLogic[4] = {"&&", "||", "!=", "=="};
        uint32_t f0 = af_bits & 7, f1 = (af_bits >> 3) & 7, logic = (af_bits >> 6) & 3;
        char c0s[64], c1s[64];
        s += "    half2 aref = (half2)u_alpharef.xy;\n";
        snprintf(c0s, sizeof(c0s), kCmp[f0], "aref.x");
        snprintf(c1s, sizeof(c1s), kCmp[f1], "aref.y");
        appendf(s, "    if (!(%s %s %s)) discard;\n", c0s, kLogic[logic], c1s);
    }
    s += "    return outc;\n";
    s += "}\n";
    return s;
}

static const char* kTevManifestPath = "ux0:data/pokechan/vgxm_cache/tev_keys.bin";
static constexpr uint32_t kTevManifestMagic = 0x54455634u;  // "TEV4"
static bool g_tev_prewarming = false;

static void tev_manifest_append(const VitaTevKey& k) {
    if (g_tev_prewarming) return;
    FILE* f = fopen(kTevManifestPath, "rb+");
    if (!f) {
        f = fopen(kTevManifestPath, "wb");
        if (!f) return;
        uint32_t hdr[2] = { kTevManifestMagic, (uint32_t)sizeof(VitaTevKey) };
        fwrite(hdr, sizeof(uint32_t), 2, f);
    } else {
        fseek(f, 0, SEEK_END);
    }
    fwrite(&k, sizeof(VitaTevKey), 1, f);
    fclose(f);
}

static VgxmTevFrag& get_or_build_frag(const VitaTevKey& k) {
    auto it = g_frags.find(k);
    if (it != g_frags.end()) return it->second;

    std::string fsrc = gen_vita_cg_frag(k);
    VgxmShader* fs = load_shader_bundled_or_cached(fsrc.c_str(), fsrc.size(), VGXM_STAGE_FRAGMENT);
    if (!fs) {
        fprintf(stderr, "[render_vitagxm] FRAG compile failed (nstages=%u clip=%u)\n",
                k.nstages, (k.alpha_func >> 8) & 1u);
    }

    VgxmTevFrag entry;
    entry.fs = fs;
    entry.nstages = k.nstages;
    memcpy(entry.slot_map, k.slot_map, 4);
    for (uint32_t st = 0; st < k.nstages; st++) {
        uint32_t ord = (k.order[st / 2] >> ((st & 1) * 12)) & 0xFFF;
        if (((ord >> 7) & 7u) == 1u) entry.uses_col1 = true;
        if ((ord >> 6) & 1u) {
            uint32_t coord = (ord >> 3) & 7u;
            uint32_t uv_idx = (coord < 4u) ? coord : 0u;
            entry.used_uv_mask |= (uint8_t)(1u << uv_idx);
        }
    }
    if (fs) {
        entry.u_alpharef = vgxm_shader_uniform(fs, "u_alpharef");
        for (int i = 0; i < 4; i++) {
            char nm[16];
            snprintf(nm, sizeof(nm), "u_reg%d", i);
            entry.u_reg[i] = vgxm_shader_uniform(fs, nm);
            if (entry.u_reg[i].param) entry.uses_reg_mask |= (uint8_t)(1u << i);
        }
        for (uint32_t i = 0; i < k.nstages && i < 16; i++) {
            char nm[16];
            snprintf(nm, sizeof(nm), "u_k%u", i);
            entry.u_kstage[i] = vgxm_shader_uniform(fs, nm);
            if (entry.u_kstage[i].param) entry.uses_konst = true;
        }
        entry.has_any_fu = (entry.uses_reg_mask != 0u || entry.uses_konst || entry.u_alpharef.param != nullptr);
    }
    auto res = g_frags.emplace(k, std::move(entry));
    if (fs) tev_manifest_append(k);
    if (!g_tev_prewarming && (g_frags.size() <= 24 || g_frags.size() % 16 == 0)) {
        fprintf(stderr, "[render_vitagxm] compiled TEV frag #%u (stages=%u clip=%u)\n",
                (unsigned)g_frags.size(), k.nstages, (k.alpha_func >> 8) & 1u);
    }
    return res.first->second;
}

static void prewarm_tev_manifest_file(const char* path, bool removable, uint32_t& loaded) {
    FILE* f = fopen(path, "rb");
    if (!f) return;
    uint32_t hdr[2] = {};
    if (fread(hdr, sizeof(uint32_t), 2, f) != 2 ||
        hdr[0] != kTevManifestMagic || hdr[1] != (uint32_t)sizeof(VitaTevKey)) {
        fclose(f);
        if (removable) remove(path);
        return;
    }
    VitaTevKey k{};
    while (fread(&k, sizeof(VitaTevKey), 1, f) == 1 && loaded < 512u) {
        if (k.nstages >= 1u && k.nstages <= 16u && g_frags.find(k) == g_frags.end()) {
            get_or_build_frag(k);
            loaded++;
        }
    }
    fclose(f);
}

static void prewarm_tev_shaders() {
    auto t0 = std::chrono::steady_clock::now();
    g_tev_prewarming = true;
    uint32_t loaded = 0;
    prewarm_tev_manifest_file("app0:vgxm_cache/tev_keys.bin", false, loaded);
    prewarm_tev_manifest_file(kTevManifestPath, true, loaded);
    g_tev_prewarming = false;
    if (loaded > 0u) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[render_vitagxm] pre-warmed %u cached TEV shaders in %.1f ms\n", loaded, ms);
    }
}

static VgxmPipeline* get_or_build_pipe(VgxmTevFrag& frag, int xf_mode, uint32_t bm) {
    uint32_t pkey = ((uint32_t)xf_mode << 12) | (bm & 0xFFFu);
    if (frag.mru_pkey[0] == pkey && frag.mru_pipe[0]) return frag.mru_pipe[0];
    if (frag.mru_pkey[1] == pkey && frag.mru_pipe[1]) return frag.mru_pipe[1];
    auto it = frag.pipes.find(pkey);
    if (it != frag.pipes.end()) {
        frag.mru_pkey[1] = frag.mru_pkey[0]; frag.mru_pipe[1] = frag.mru_pipe[0];
        frag.mru_pkey[0] = pkey;             frag.mru_pipe[0] = it->second;
        return it->second;
    }
    if (!frag.fs) return nullptr;

    VgxmPipelineDesc pd;
    vgxm_pipeline_desc_defaults(&pd);
    pd.vertex_shader = (xf_mode == 3) ? g_vs_xf_unlit
                     : (xf_mode == 4) ? g_vs_xf_lit2
                     : (xf_mode == 5) ? g_vs_xf_spot2
                     : (xf_mode == 6) ? g_vs_xf_fast2
                     : (xf_mode == 7) ? g_vs_xf_spec2
                     : (xf_mode == 2) ? g_vs_xf_skin
                     : (xf_mode == 1) ? g_vs_xf
                                      : g_vs;
    pd.fragment_shader = frag.fs;
    if (xf_mode == 3) {
        pd.attrib_count = 6u;
        pd.attribs[0] = { "a_pos",  0, (uint16_t)offsetof(RawGpuVertex, pos),  SCE_GXM_ATTRIBUTE_FORMAT_F32, 3 };
        pd.attribs[1] = { "a_col0", 0, (uint16_t)offsetof(RawGpuVertex, col0), SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4 };
        pd.attribs[2] = { "a_uv0",  0, (uint16_t)(offsetof(RawGpuVertex, uv) +  0), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.attribs[3] = { "a_uv1",  0, (uint16_t)(offsetof(RawGpuVertex, uv) +  8), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.attribs[4] = { "a_uv2",  0, (uint16_t)(offsetof(RawGpuVertex, uv) + 16), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.attribs[5] = { "a_uv3",  0, (uint16_t)(offsetof(RawGpuVertex, uv) + 24), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.stream_count = 1u;
        pd.streams[0] = { (uint16_t)sizeof(RawGpuVertex), SCE_GXM_INDEX_SOURCE_INDEX_16BIT };
    } else if (xf_mode == 4 || xf_mode == 5) {
        pd.attrib_count = 7u;
        pd.attribs[0] = { "a_pos",  0, (uint16_t)offsetof(RawGpuVertex, pos),  SCE_GXM_ATTRIBUTE_FORMAT_F32, 3 };
        pd.attribs[1] = { "a_nrm",  0, (uint16_t)offsetof(RawGpuVertex, nrm),  SCE_GXM_ATTRIBUTE_FORMAT_F32, 3 };
        pd.attribs[2] = { "a_col0", 0, (uint16_t)offsetof(RawGpuVertex, col0), SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4 };
        pd.attribs[3] = { "a_uv0",  0, (uint16_t)(offsetof(RawGpuVertex, uv) +  0), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.attribs[4] = { "a_uv1",  0, (uint16_t)(offsetof(RawGpuVertex, uv) +  8), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.attribs[5] = { "a_uv2",  0, (uint16_t)(offsetof(RawGpuVertex, uv) + 16), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.attribs[6] = { "a_uv3",  0, (uint16_t)(offsetof(RawGpuVertex, uv) + 24), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.stream_count = 1u;
        pd.streams[0] = { (uint16_t)sizeof(RawGpuVertex), SCE_GXM_INDEX_SOURCE_INDEX_16BIT };
    } else if (xf_mode >= 1) {
        pd.attrib_count = (xf_mode == 2) ? 9u : 8u;
        pd.attribs[0] = { "a_pos",  0, (uint16_t)offsetof(RawGpuVertex, pos),  SCE_GXM_ATTRIBUTE_FORMAT_F32, 3 };
        pd.attribs[1] = { "a_nrm",  0, (uint16_t)offsetof(RawGpuVertex, nrm),  SCE_GXM_ATTRIBUTE_FORMAT_F32, 3 };
        pd.attribs[2] = { "a_col0", 0, (uint16_t)offsetof(RawGpuVertex, col0), SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4 };
        pd.attribs[3] = { "a_col1", 0, (uint16_t)offsetof(RawGpuVertex, col1), SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4 };
        pd.attribs[4] = { "a_uv0",  0, (uint16_t)(offsetof(RawGpuVertex, uv) +  0), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.attribs[5] = { "a_uv1",  0, (uint16_t)(offsetof(RawGpuVertex, uv) +  8), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.attribs[6] = { "a_uv2",  0, (uint16_t)(offsetof(RawGpuVertex, uv) + 16), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        pd.attribs[7] = { "a_uv3",  0, (uint16_t)(offsetof(RawGpuVertex, uv) + 24), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        if (xf_mode == 2) {
            pd.attribs[8] = { "a_mtx", 0, (uint16_t)offsetof(RawGpuVertex, mtx_idx), SCE_GXM_ATTRIBUTE_FORMAT_F32, 1 };
        }
        pd.stream_count = 1u;
        pd.streams[0] = { (uint16_t)sizeof(RawGpuVertex), SCE_GXM_INDEX_SOURCE_INDEX_16BIT };
    } else {
        pd.attrib_count = 7u;
        pd.attribs[0] = { "a_pos",  0, (uint16_t)offsetof(GpuVertex, pos),         SCE_GXM_ATTRIBUTE_FORMAT_F32, 3 };
        pd.attribs[1] = { "a_col0", 0, (uint16_t)offsetof(GpuVertex, col),         SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4 };
        pd.attribs[2] = { "a_col1", 0, (uint16_t)(offsetof(GpuVertex, col) + 4),   SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4 };
        pd.attribs[3] = { "a_tex0", 0, (uint16_t)(offsetof(GpuVertex, tex) +  0),  SCE_GXM_ATTRIBUTE_FORMAT_F32, 3 };
        pd.attribs[4] = { "a_tex1", 0, (uint16_t)(offsetof(GpuVertex, tex) + 12),  SCE_GXM_ATTRIBUTE_FORMAT_F32, 3 };
        pd.attribs[5] = { "a_tex2", 0, (uint16_t)(offsetof(GpuVertex, tex) + 24),  SCE_GXM_ATTRIBUTE_FORMAT_F32, 3 };
        pd.attribs[6] = { "a_tex3", 0, (uint16_t)(offsetof(GpuVertex, tex) + 36),  SCE_GXM_ATTRIBUTE_FORMAT_F32, 3 };
        pd.stream_count = 1u;
        pd.streams[0] = { (uint16_t)sizeof(GpuVertex), SCE_GXM_INDEX_SOURCE_INDEX_16BIT };
    }

    bool blend = (bm & 1u) != 0u;
    bool sub   = ((bm >> 11) & 1u) != 0u;
    uint8_t cmask = (uint8_t)((((bm >> 3) & 1u) ? VGXM_COLOR_MASK_RGB : 0u) |
                              (((bm >> 4) & 1u) ? VGXM_COLOR_MASK_A   : 0u));
    pd.blend = VGXM_BLEND_CUSTOM;
    if (sub) {
        pd.custom_blend = vgxm_make_blend_info(
            SCE_GXM_BLEND_FUNC_REVERSE_SUBTRACT, SCE_GXM_BLEND_FACTOR_ONE, SCE_GXM_BLEND_FACTOR_ONE,
            SCE_GXM_BLEND_FUNC_REVERSE_SUBTRACT, SCE_GXM_BLEND_FACTOR_ONE, SCE_GXM_BLEND_FACTOR_ONE,
            cmask);
    } else if (blend) {
        SceGxmBlendFactor sf = kBlendSrc[(bm >> 8) & 7];
        SceGxmBlendFactor df = kBlendDst[(bm >> 5) & 7];
        pd.custom_blend = vgxm_make_blend_info(
            SCE_GXM_BLEND_FUNC_ADD, sf, df,
            SCE_GXM_BLEND_FUNC_ADD, sf, df,
            cmask);
    } else {
        pd.custom_blend = vgxm_make_blend_info(
            SCE_GXM_BLEND_FUNC_NONE, SCE_GXM_BLEND_FACTOR_ONE, SCE_GXM_BLEND_FACTOR_ZERO,
            SCE_GXM_BLEND_FUNC_NONE, SCE_GXM_BLEND_FACTOR_ONE, SCE_GXM_BLEND_FACTOR_ZERO,
            cmask);
    }

    VgxmPipeline* p = vgxm_pipeline_create(&pd);
    frag.pipes[pkey] = p;
    frag.mru_pkey[1] = frag.mru_pkey[0]; frag.mru_pipe[1] = frag.mru_pipe[0];
    frag.mru_pkey[0] = pkey;             frag.mru_pipe[0] = p;
    return p;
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

static void ensure_frame() {
    if (!g_in_frame) {
        vgxm_begin_frame();
        g_in_frame = true;
    }
}

static void ensure_efb_pass() {
    ensure_frame();
    if (!g_in_efb_pass) {
        const VgxmClear* clr = g_efb_need_clear ? &g_efb_pending_clear : nullptr;
        VgxmTarget* tgt = g_pass_direct_bb ? nullptr : cur_efb_target();
        VgxmResult rc = vgxm_begin_pass(tgt, clr);
        if (rc != VGXM_OK) {
            fprintf(stderr, "[render_vitagxm] ensure_efb_pass(direct=%d) begin_pass rc=%d\n", (int)g_pass_direct_bb, (int)rc);
        }
        g_efb_need_clear = false;
        g_in_efb_pass = (rc == VGXM_OK);
    }
}

static void end_efb_pass() {
    if (g_in_efb_pass) {
        VgxmResult rc = vgxm_end_pass();
        if (rc != VGXM_OK) {
            fprintf(stderr, "[render_vitagxm] end_efb_pass rc=%d\n", (int)rc);
        }
        g_in_efb_pass = false;
    }
}

static void vgxm_err_cb(VgxmResult code, const char* where, const char* message) {
    static uint32_t s_err_count = 0;
    if (++s_err_count <= 32) {
        fprintf(stderr, "[VitaGXM ERR #%u] rc=%d at %s: %s\n",
                s_err_count, (int)code, where ? where : "?", message ? message : "?");
    }
}

bool vita_render_init() {
    vgxm_set_error_callback(vgxm_err_cb);
    VgxmDesc d;
    vgxm_desc_defaults(&d);
    d.param_buffer_bytes       = 16u * 1024u * 1024u;
    d.vdm_ring_bytes           = 128u * 1024u;
    d.vertex_ring_bytes        = 3u * 1024u * 1024u;
    d.fragment_ring_bytes      = 1u * 1024u * 1024u;
    d.fragment_usse_bytes      = 256u * 1024u;
    d.transient_bytes_per_slot = 3u * 1024u * 1024u;
    d.cdram_pool_bytes         = 48u * 1024u * 1024u;
    d.lpddr_pool_bytes         = 6u * 1024u * 1024u;
    d.patcher_buffer_bytes     = 2u * 1024u * 1024u;
    d.patcher_vusse_bytes      = 256u * 1024u;
    d.patcher_fusse_bytes      = 512u * 1024u;
    d.scenes_per_frame         = 2u;
    d.vsync                    = false;
    d.enable_runtime_cg        = true;

    if (vgxm_init(&d) != VGXM_OK) {
        fprintf(stderr, "[render_vitagxm] vgxm_init FAILED!\n");
        return false;
    }
    g_renderer_writes_back.store(true);

    g_vs          = load_shader_bundled_or_cached(kVitaVertCg, 0, VGXM_STAGE_VERTEX);
    g_vs_xf       = load_shader_bundled_or_cached(kVitaGpuXfVertCg, 0, VGXM_STAGE_VERTEX);
    g_vs_xf_skin  = load_shader_bundled_or_cached(kVitaGpuXfSkinVertCg, 0, VGXM_STAGE_VERTEX);
    g_vs_xf_unlit = load_shader_bundled_or_cached(kVitaGpuXfUnlitVertCg, 0, VGXM_STAGE_VERTEX);
    g_vs_xf_lit2  = load_shader_bundled_or_cached(kVitaGpuXfLit2VertCg, 0, VGXM_STAGE_VERTEX);
    g_vs_xf_spot2 = load_shader_bundled_or_cached(kVitaGpuXfSpot2VertCg, 0, VGXM_STAGE_VERTEX);
    g_vs_xf_fast2 = load_shader_bundled_or_cached(kVitaGpuXfFast2VertCg, 0, VGXM_STAGE_VERTEX);
    g_vs_xf_spec2 = load_shader_bundled_or_cached(kVitaGpuXfSpec2VertCg, 0, VGXM_STAGE_VERTEX);
    g_blit_vs     = load_shader_bundled_or_cached(kBlitVertCg, 0, VGXM_STAGE_VERTEX);
    g_blit_fs     = load_shader_bundled_or_cached(kBlitFragCg, 0, VGXM_STAGE_FRAGMENT);
    g_copy_fs     = load_shader_bundled_or_cached(kCopyFragCg, 0, VGXM_STAGE_FRAGMENT);
    if (!g_vs || !g_vs_xf || !g_vs_xf_skin || !g_vs_xf_unlit || !g_vs_xf_lit2 || !g_vs_xf_spot2 || !g_vs_xf_fast2 || !g_vs_xf_spec2 || !g_blit_vs || !g_blit_fs || !g_copy_fs) {
        fprintf(stderr, "[render_vitagxm] core Cg shader compile FAILED!\n");
        return false;
    }
    g_copy_u_mode = vgxm_shader_uniform(g_copy_fs, "u_mode");

    g_vu_proj = vgxm_shader_uniform(g_vs, "u_proj");
    g_vu_vp_a = vgxm_shader_uniform(g_vs, "u_vp_a");
    g_vu_vp_b = vgxm_shader_uniform(g_vs, "u_vp_b");

    auto resolve_xf_uniforms = [](VgxmShader* sh, VgxmXfUniforms& u) {
        u.pm    = vgxm_shader_uniform(sh, "u_pm");
        u.nm    = vgxm_shader_uniform(sh, "u_nm");
        u.meta  = vgxm_shader_uniform(sh, "u_meta");
        u.mat   = vgxm_shader_uniform(sh, "u_mat");
        u.amb   = vgxm_shader_uniform(sh, "u_amb");
        u.cf    = vgxm_shader_uniform(sh, "u_cf");
        u.af    = vgxm_shader_uniform(sh, "u_af");
        u.tg    = vgxm_shader_uniform(sh, "u_tg");
        u.tm    = vgxm_shader_uniform(sh, "u_tm");
    };
    resolve_xf_uniforms(g_vs_xf, g_vxf);
    resolve_xf_uniforms(g_vs_xf_skin, g_vxfs);
    g_vxf_unlit.pm   = vgxm_shader_uniform(g_vs_xf_unlit, "u_pm");
    g_vxf_unlit.mat0 = vgxm_shader_uniform(g_vs_xf_unlit, "u_mat0");
    g_vxf_unlit.cf0  = vgxm_shader_uniform(g_vs_xf_unlit, "u_cf0");
    g_vxf_lit2.pm    = vgxm_shader_uniform(g_vs_xf_lit2, "u_pm");
    g_vxf_lit2.nm    = vgxm_shader_uniform(g_vs_xf_lit2, "u_nm");
    g_vxf_lit2.mat0  = vgxm_shader_uniform(g_vs_xf_lit2, "u_mat0");
    g_vxf_lit2.amb0  = vgxm_shader_uniform(g_vs_xf_lit2, "u_amb0");
    g_vxf_lit2.cf0   = vgxm_shader_uniform(g_vs_xf_lit2, "u_cf0");
    g_vxf_spot2.pm   = vgxm_shader_uniform(g_vs_xf_spot2, "u_pm");
    g_vxf_spot2.nm   = vgxm_shader_uniform(g_vs_xf_spot2, "u_nm");
    g_vxf_spot2.mat0 = vgxm_shader_uniform(g_vs_xf_spot2, "u_mat0");
    g_vxf_spot2.amb0 = vgxm_shader_uniform(g_vs_xf_spot2, "u_amb0");
    g_vxf_spot2.cf0  = vgxm_shader_uniform(g_vs_xf_spot2, "u_cf0");
    g_vxf_fast2.pm   = vgxm_shader_uniform(g_vs_xf_fast2, "u_pm");
    g_vxf_fast2.nm   = vgxm_shader_uniform(g_vs_xf_fast2, "u_nm");
    g_vxf_fast2.mat  = vgxm_shader_uniform(g_vs_xf_fast2, "u_mat");
    g_vxf_fast2.amb  = vgxm_shader_uniform(g_vs_xf_fast2, "u_amb");
    g_vxf_fast2.cf   = vgxm_shader_uniform(g_vs_xf_fast2, "u_cf");
    g_vxf_fast2.af   = vgxm_shader_uniform(g_vs_xf_fast2, "u_af01");
    g_vxf_fast2.tg   = vgxm_shader_uniform(g_vs_xf_fast2, "u_tg");
    g_vxf_fast2.tm   = vgxm_shader_uniform(g_vs_xf_fast2, "u_tm");
    g_vxf_spec2.pm   = vgxm_shader_uniform(g_vs_xf_spec2, "u_pm");
    g_vxf_spec2.nm   = vgxm_shader_uniform(g_vs_xf_spec2, "u_nm");
    g_vxf_spec2.mat  = vgxm_shader_uniform(g_vs_xf_spec2, "u_mat");
    g_vxf_spec2.amb  = vgxm_shader_uniform(g_vs_xf_spec2, "u_amb");
    g_vxf_spec2.cf   = vgxm_shader_uniform(g_vs_xf_spec2, "u_cf");
    g_vxf_spec2.af   = vgxm_shader_uniform(g_vs_xf_spec2, "u_af01");
    g_vxf_spec2.tg   = vgxm_shader_uniform(g_vs_xf_spec2, "u_tg");
    g_vxf_spec2.tm   = vgxm_shader_uniform(g_vs_xf_spec2, "u_tm");

    {
        VgxmPipelineDesc bp;
        vgxm_pipeline_desc_defaults(&bp);
        bp.vertex_shader = g_blit_vs;
        bp.fragment_shader = g_blit_fs;
        bp.attrib_count = 2u;
        bp.attribs[0] = { "a_pos", 0, 0,                  SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        bp.attribs[1] = { "a_uv",  0, 2u * sizeof(float), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2 };
        bp.stream_count = 1u;
        bp.streams[0] = { sizeof(BlitVert), SCE_GXM_INDEX_SOURCE_INDEX_16BIT };
        bp.depth_test = false;
        bp.depth_write = false;
        bp.cull = VGXM_CULL_NONE;
        g_blit_pipe = vgxm_pipeline_create(&bp);
        bp.fragment_shader = g_copy_fs;
        g_copy_pipe = vgxm_pipeline_create(&bp);
        bp.fragment_shader = g_blit_fs;
        bp.blend = VGXM_BLEND_CUSTOM;
        bp.custom_blend = vgxm_make_blend_info(
            SCE_GXM_BLEND_FUNC_NONE, SCE_GXM_BLEND_FACTOR_ONE, SCE_GXM_BLEND_FACTOR_ZERO,
            SCE_GXM_BLEND_FUNC_NONE, SCE_GXM_BLEND_FACTOR_ONE, SCE_GXM_BLEND_FACTOR_ZERO,
            0u);
        bp.stencil.enabled = true;
        bp.stencil.two_sided = false;
        bp.stencil.front = {
            VGXM_STENCIL_ALWAYS,
            VGXM_STENCIL_OP_KEEP,
            VGXM_STENCIL_OP_KEEP,
            VGXM_STENCIL_OP_REPLACE,
            0xFFu, 0xFFu, 1u
        };
        g_stencil_mask_pipe = vgxm_pipeline_create(&bp);
    }

    uint32_t white_px[16];
    for (int i = 0; i < 16; ++i) white_px[i] = 0xFFFFFFFFu;
    VgxmTextureDesc wd{};
    wd.width = 4u; wd.height = 4u;
    wd.format = VGXM_TEX_RGBA8;
    wd.domain = VGXM_MEM_CDRAM;
    wd.min_filter = VGXM_FILTER_NEAREST;
    wd.mag_filter = VGXM_FILTER_NEAREST;
    wd.initial_data = white_px;
    g_white_tex = vgxm_texture_create(&wd);
    uint32_t black_px[16];
    for (int i = 0; i < 16; ++i) black_px[i] = 0xFF000000u;
    wd.initial_data = black_px;
    g_black_tex = vgxm_texture_create(&wd);
    // Sampled Pokemon Mini cartridge case cream artwork background (R=233, G=226, B=216, A=255 -> ABGR 0xFFD8E2E9)
    uint32_t pmini_cream_px[16];
    for (int i = 0; i < 16; ++i) pmini_cream_px[i] = 0xFFD8E2E9u;
    wd.initial_data = pmini_cream_px;
    g_pmini_cream_tex = vgxm_texture_create(&wd);

    VgxmTargetDesc efb_td;
    vgxm_target_desc_defaults(&efb_td, EFB_TEX_W, EFB_TEX_H);
    efb_td.with_depth = true;
    efb_td.preserve_depth = true;
    efb_td.scenes_per_frame = 8u;
    bool efb_ok = true;
    for (uint32_t i = 0; i < kEfbRing; i++) {
        g_efb_targets[i] = vgxm_target_create(&efb_td);
        if (!g_efb_targets[i]) efb_ok = false;
    }
    if (!g_blit_pipe || !g_copy_pipe || !g_white_tex || !efb_ok) {
        fprintf(stderr, "[render_vitagxm] EFB/blit setup FAILED!\n");
        return false;
    }

    /* Initial clear frame */
    vgxm_begin_frame();
    VgxmClear black = { true, 0.0f, 0.0f, 0.0f, 1.0f, true, 1.0f, false, 0 };
    vgxm_begin_pass(g_efb_targets[0], &black);
    vgxm_end_pass();
    vgxm_begin_pass(nullptr, &black);
    vgxm_end_pass();
    vgxm_end_frame();
    g_efb_need_clear = true;

    prewarm_tev_shaders();

    fprintf(stderr, "[render_vitagxm] VitaGXM initialized (16:9 + 3x ring EFB + direct-BB + dir-copy + fast VS + FP16 TEV + clip43)\n");
    return true;
}

void vita_render_idle_swap() {
    ensure_frame();
    end_efb_pass();
    VgxmClear black = { true, 0.0f, 0.0f, 0.0f, 1.0f, false, 1.0f, false, 0 };
    vgxm_begin_pass(nullptr, &black);
    vgxm_end_pass();
    vgxm_end_frame();
    g_in_frame = false;
}

struct RecycledTex {
    VgxmTexture* tex;
    uint32_t w, h;
    uint8_t fmt;
    bool pow2;
    uint32_t retire_frame;
};
static std::vector<RecycledTex> g_tex_recycle;
static uint32_t g_present_seq = 0;

static void upload_textures(const Batch& b) {
    for (const auto& td : b.new_textures) {
        if (!td) continue;
        const uint32_t* px = td->lvl0_buf ? td->lvl0_buf
                                          : ((!td->levels.empty() && !td->levels[0].empty()) ? td->levels[0].data() : nullptr);
        if (!px) continue;
        if (td->id >= g_textures.size()) g_textures.resize((size_t)td->id + 64u);
        auto& vt = g_textures[td->id];
        vt.widescreen_bg_kind = td->widescreen_bg_kind;
        for (uint32_t s = 0; s < kEfbRing; s++) {
            if (vt.fbo_ring[s]) { vgxm_target_destroy(vt.fbo_ring[s]); vt.fbo_ring[s] = nullptr; }
            vt.fbo_wrap_s[s] = vt.fbo_wrap_t[s] = 0xFF;
        }
        if (vt.tex) {
            vgxm_texture_destroy(vt.tex);
            vt.tex = nullptr;
        }
        {
            const uint8_t tfmt = td->lvl0_buf ? td->tex_fmt : 0u;
            const size_t bpp = (tfmt == 1u) ? 1u : (tfmt == 2u ? 2u : 4u);
            const size_t upload_bytes = (size_t)td->width * td->height * bpp;
            const bool pow2 = (td->width > 0u && (td->width & (td->width - 1u)) == 0u &&
                               td->height > 0u && (td->height & (td->height - 1u)) == 0u);
            // Reuse GPU-retired CDRAM texture of matching (w, h, fmt) (avoids alloc+memset+destroy/frame in HVQM4 video)
            VgxmTexture* reused = nullptr;
            bool reused_pow2 = false;
            for (size_t i = 0; i < g_tex_recycle.size(); i++) {
                const auto& r = g_tex_recycle[i];
                if (r.w == td->width && r.h == td->height && r.fmt == tfmt && (g_present_seq - r.retire_frame) >= 4u) {
                    reused = r.tex;
                    reused_pow2 = r.pow2;
                    g_tex_recycle[i] = g_tex_recycle.back();
                    g_tex_recycle.pop_back();
                    break;
                }
            }
            if (reused) {
                vgxm_texture_update(reused, 0u, px, upload_bytes);
                vgxm_texture_set_sampler(reused, VGXM_FILTER_LINEAR, VGXM_FILTER_LINEAR,
                                         VGXM_WRAP_CLAMP, VGXM_WRAP_CLAMP);
                vt.tex = reused;
                vt.w = td->width;
                vt.h = td->height;
                vt.fmt = tfmt;
                vt.pow2 = reused_pow2;
                vt.wrap_s = 0;
                vt.wrap_t = 0;
            } else {
                VgxmTextureDesc d{};
                d.width = td->width;
                d.height = td->height;
                d.format = (tfmt == 1u) ? VGXM_TEX_U8 : (tfmt == 2u ? VGXM_TEX_L8A8 : VGXM_TEX_RGBA8);
                d.domain = VGXM_MEM_CDRAM;
                d.swizzled = pow2;
                d.min_filter = VGXM_FILTER_LINEAR;
                d.mag_filter = VGXM_FILTER_LINEAR;
                d.wrap_u = VGXM_WRAP_CLAMP;
                d.wrap_v = VGXM_WRAP_CLAMP;
                d.initial_data = px;
                d.initial_bytes = upload_bytes;
                vt.tex = vgxm_texture_create(&d);
                if (!vt.tex) {
                    d.domain = VGXM_MEM_LPDDR;
                    d.swizzled = false;
                    vt.tex = vgxm_texture_create(&d);
                    if (!vt.tex) {
                        fprintf(stderr, "[render_vitagxm] WARN: tex create %ux%u fmt=%u FAILED in CDRAM+LPDDR!\n",
                                td->width, td->height, (unsigned)tfmt);
                    }
                }
                if (vt.tex && tfmt == 1u) {
                    // GameCube TF_I8 samples as (I, I, I, I) -> SceGxm U8_RRRR
                    sceGxmTextureSetFormat(const_cast<SceGxmTexture*>(vgxm_texture_raw(vt.tex)),
                                           SCE_GXM_TEXTURE_FORMAT_U8_RRRR);
                }
                vt.w = td->width;
                vt.h = td->height;
                vt.fmt = tfmt;
                vt.pow2 = pow2 && (d.domain == VGXM_MEM_CDRAM);
                vt.wrap_s = 0;
                vt.wrap_t = 0;
            }
        }
        if (td->lvl0_buf) tex_buf_recycle(td->lvl0_buf, td->lvl0_cap);
        if (!td->levels.empty()) std::vector<std::vector<uint32_t>>().swap(td->levels);
    }
}

static void free_dead_textures(const Batch& b) {
    for (uint32_t id : b.dead_textures) {
        if (id < g_textures.size()) {
            auto& vt = g_textures[id];
            for (uint32_t s = 0; s < kEfbRing; s++) {
                if (vt.fbo_ring[s]) { vgxm_target_destroy(vt.fbo_ring[s]); vt.fbo_ring[s] = nullptr; }
                vt.fbo_wrap_s[s] = vt.fbo_wrap_t[s] = 0xFF;
            }
            if (vt.tex) {
                if ((uint64_t)vt.w * vt.h >= 32768u && g_tex_recycle.size() < 12u) {
                    g_tex_recycle.push_back({vt.tex, vt.w, vt.h, vt.fmt, vt.pow2, g_present_seq});
                } else {
                    vgxm_texture_destroy(vt.tex);
                }
                vt.tex = nullptr;
            }
            vt.w = vt.h = 0;
            vt.fmt = 0;
            vt.wrap_s = vt.wrap_t = 0xFF;
        }
    }
    // Prune stale recycled CDRAM textures once video/dynamic streaming stops
    for (size_t i = 0; i < g_tex_recycle.size();) {
        if ((g_present_seq - g_tex_recycle[i].retire_frame) > 120u) {
            vgxm_texture_destroy(g_tex_recycle[i].tex);
            g_tex_recycle[i] = g_tex_recycle.back();
            g_tex_recycle.pop_back();
        } else {
            i++;
        }
    }
}

static void upload_static_meshes(const Batch& b) {
    for (const auto& up : b.new_meshes) {
        if (up.mesh_id == 0 || up.verts.empty() || up.indices.empty()) continue;
        if (up.mesh_id >= g_static_meshes.size()) g_static_meshes.resize((size_t)up.mesh_id + 128u);
        auto& sm = g_static_meshes[up.mesh_id];
        if (sm.vbo) vgxm_buffer_destroy(sm.vbo);
        if (sm.ibo) vgxm_buffer_destroy(sm.ibo);
        float x0 = up.verts[0].pos[0], x1 = x0;
        float y0 = up.verts[0].pos[1], y1 = y0;
        float z0 = up.verts[0].pos[2], z1 = z0;
        for (size_t i = 1; i < up.verts.size(); i++) {
            const float vx = up.verts[i].pos[0];
            const float vy = up.verts[i].pos[1];
            const float vz = up.verts[i].pos[2];
            if (vx < x0) x0 = vx;
            if (vx > x1) x1 = vx;
            if (vy < y0) y0 = vy;
            if (vy > y1) y1 = vy;
            if (vz < z0) z0 = vz;
            if (vz > z1) z1 = vz;
        }
        // Nice Card Binder true 16:9 right-edge extension:
        // t_nicecard_menu.dat (X in [-1..4.423], Y in [-2.962..3.000], flat Z) and
        // t_nicecard_menu_sentaku.dat (X in [-1.743..1.680], Y in [0..0.5], flat Z) have
        // rounded left caps and flat right-side strips ending at the 4:3 edge (+4.42).
        // Extending only their right-edge vertices by +1.45f reaches x=960 cleanly with
        // zero stretching of left curves, card text, or cursor hitboxes.
        sm.nicecard_right_ext = false;
        const RawGpuVertex* vdata = up.verts.data();
        std::vector<RawGpuVertex> patched;
        if (g_batch_nicecard_bg) {
            const bool is_binder_menu = (x1 >= 3.85f && x1 <= 4.45f && x0 >= -1.05f && x0 <= 1.40f &&
                                         y0 >= -3.05f && y1 <= 3.05f && (z1 - z0) < 0.15f);
            const bool is_binder_bar  = (x0 >= -1.78f && x0 <= -1.70f && x1 >= 1.65f && x1 <= 1.72f &&
                                         y0 >= -0.05f && y1 <= 0.55f && (z1 - z0) < 0.05f);
            if (is_binder_menu || is_binder_bar) {
                const float x_thresh = is_binder_menu ? 3.80f : 1.50f;
                patched = up.verts;
                for (auto& v : patched) {
                    if (v.pos[0] > x_thresh) v.pos[0] += 1.45f;
                }
                vdata = patched.data();
                x1 += 1.45f;
                sm.nicecard_right_ext = true;
            }
        }
        VgxmBufferDesc vd = { up.verts.size() * sizeof(RawGpuVertex), 16u, VGXM_MEM_CDRAM, vdata };
        VgxmBufferDesc id = { up.indices.size() * sizeof(uint16_t),   16u, VGXM_MEM_CDRAM, up.indices.data() };
        sm.vbo = vgxm_buffer_create(&vd);
        sm.ibo = vgxm_buffer_create(&id);
        sm.index_count = (uint32_t)up.indices.size();
        sm.vert_count = (uint32_t)up.verts.size();
        sm.min_x = x0; sm.max_x = x1;
        sm.min_y = y0; sm.max_y = y1;
        sm.min_z = z0; sm.max_z = z1;
    }
}

static void free_dead_meshes(const Batch& b) {
    for (uint32_t id : b.dead_meshes) {
        if (id < g_static_meshes.size()) {
            auto& sm = g_static_meshes[id];
            if (sm.vbo) { vgxm_buffer_destroy(sm.vbo); sm.vbo = nullptr; }
            if (sm.ibo) { vgxm_buffer_destroy(sm.ibo); sm.ibo = nullptr; }
            sm.index_count = 0;
            sm.nicecard_right_ext = false;
        }
    }
}

static void blit_efb_rect(VgxmTarget* dst_target, int dx, int dy, int dw, int dh,
                          uint32_t sx, uint32_t sy, uint32_t sw, uint32_t sh,
                          int copy_fmt = -1, bool crop_43_center = false) {
    if (g_efb_need_clear && !g_in_efb_pass) ensure_efb_pass();
    end_efb_pass();
    ensure_frame();

    VgxmClear black = { true, 0.0f, 0.0f, 0.0f, 1.0f, false, 1.0f, false, 0 };
    VgxmResult brc = vgxm_begin_pass(dst_target, dst_target ? nullptr : &black);
    if (brc != VGXM_OK) {
        fprintf(stderr, "[render_vitagxm] blit_efb_rect begin_pass(dst=%p) rc=%d\n", (void*)dst_target, (int)brc);
        return;
    }
    vgxm_set_viewport((float)dx, (float)dy, (float)dw, (float)dh, 0.0f, 1.0f);

    float u0 = (float)sx / (float)EFB_W;
    float u1 = (float)(sx + sw) / (float)EFB_W;
    if (crop_43_center) {
        const float margin = 0.5f * (1.0f - kVitaWideWx);
        u0 = margin + u0 * kVitaWideWx;
        u1 = margin + u1 * kVitaWideWx;
    }
    float v0 = (float)sy / (float)EFB_H;
    float v1 = (float)(sy + sh) / (float)EFB_H;

    BlitVert* qv = (BlitVert*)vgxm_alloc_transient(4u * sizeof(BlitVert), 16u);
    uint16_t* qi = (uint16_t*)vgxm_alloc_transient(6u * sizeof(uint16_t), 16u);
    if (qv && qi) {
        qv[0] = { -1.0f,  1.0f, u0, v0 };
        qv[1] = {  1.0f,  1.0f, u1, v0 };
        qv[2] = {  1.0f, -1.0f, u1, v1 };
        qv[3] = { -1.0f, -1.0f, u0, v1 };
        qi[0] = 0; qi[1] = 1; qi[2] = 2;
        qi[3] = 0; qi[4] = 2; qi[5] = 3;
        vgxm_bind_pipeline(copy_fmt >= 0 ? g_copy_pipe : g_blit_pipe);
        if (copy_fmt >= 0 && g_copy_u_mode.param) {
            void* fu = vgxm_reserve_fragment_uniforms();
            if (fu) {
                float mode_v[4] = {
                    (float)(copy_fmt & 15),
                    (copy_fmt & 16) ? 1.0f : 0.0f,
                    0.0f, 0.0f
                };
                vgxm_uniform_write_fast(fu, g_copy_u_mode, mode_v, 4u);
            }
        }
        vgxm_bind_vertex_stream(0u, qv);
        vgxm_bind_texture(0u, vgxm_target_texture(cur_efb_target()));
        vgxm_draw_indexed(VGXM_PRIM_TRIANGLES, VGXM_INDEX_U16, qi, 6u);
    }
    if (dst_target == nullptr) vita_devmenu_draw();
    vgxm_end_pass();
}

static double g_swap_ms_accum = 0;

static void present_efb_to_screen(uint32_t sx, uint32_t sy, uint32_t sw, uint32_t sh) {
    if (sw == 0 || sw > EFB_W) sw = g_last_disp_w;
    if (sh == 0 || sh > EFB_H) sh = g_last_disp_h;
    g_last_disp_w = sw;
    g_last_disp_h = sh;

    auto t0 = std::chrono::steady_clock::now();
    if (g_pass_direct_bb) {
        if (!g_in_efb_pass) ensure_efb_pass();
        vita_devmenu_draw();
        end_efb_pass();
    } else {
        blit_efb_rect(nullptr, 0, 0, 960, 544, sx, sy, sw, sh);
    }
    vgxm_end_frame();
    g_in_frame = false;
    g_swap_ms_accum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    uint32_t pc = g_present_count.fetch_add(1, std::memory_order_relaxed) + 1u;
    if (g_pending_shot_path) {
        const char* sp = g_pending_shot_path;
        g_pending_shot_path = nullptr;
        VgxmStats st{};
        vgxm_get_stats(&st);
        VgxmResult sres = vgxm_save_screenshot_bmp(sp);
        fprintf(stderr,
                "[render_vitagxm] shot=%s rc=%d pc=%u | cdram=%.1f/%.1fM lpddr=%.1f/%.1fM ring=%.1fK "
                "draws=%u verts=%u skips=%u val_err=%u end_scene=%.2fms disp=%.2fms | "
                "direct=%u/%u dir_cp=%u skip_at0=%u xf=[m0:%u m1:%u m2:%u m3:%u m4:%u m5:%u m6:%u m7:%u] rej=[tg:%u c1:%u af:%u at:%u nl:%u]\n",
                sp, (int)sres, pc,
                st.cdram_used_bytes / (1024.0f * 1024.0f), st.cdram_total_bytes / (1024.0f * 1024.0f),
                st.lpddr_used_bytes / (1024.0f * 1024.0f), st.lpddr_total_bytes / (1024.0f * 1024.0f),
                st.transient_peak_bytes / 1024.0f,
                st.draws, st.vertices, st.redundant_skips, st.validation_errors,
                st.end_scene_ms, st.display_queue_ms,
                g_direct_bb_frames, g_direct_bb_frames + g_efb_fbo_frames,
                g_direct_copy_frames, g_skip_at0_hits,
                g_xf_mode_hits[0], g_xf_mode_hits[1], g_xf_mode_hits[2], g_xf_mode_hits[3], g_xf_mode_hits[4], g_xf_mode_hits[5], g_xf_mode_hits[6], g_xf_mode_hits[7],
                g_xf_rej[0], g_xf_rej[1], g_xf_rej[2], g_xf_rej[3], g_xf_rej[4]);
    }
}

static VgxmTarget* prepare_direct_copy_fbo(const EfbCopyCmd& cp, uint8_t& out_slot) {
    if (cp.tex_id == 0 || cp.dst_w == 0 || cp.dst_h == 0 || cp.depth) return nullptr;
    if (cp.tex_id >= g_textures.size()) g_textures.resize((size_t)cp.tex_id + 64u);
    auto& vt = g_textures[cp.tex_id];
    if (vt.tex) { vgxm_texture_destroy(vt.tex); vt.tex = nullptr; }
    if (vt.w != cp.dst_w || vt.h != cp.dst_h || !vt.fbo_has_depth || vt.fbo_fmt != (uint8_t)cp.format) {
        for (uint32_t s = 0; s < kEfbRing; s++) {
            if (vt.fbo_ring[s]) { vgxm_target_destroy(vt.fbo_ring[s]); vt.fbo_ring[s] = nullptr; }
            vt.fbo_wrap_s[s] = vt.fbo_wrap_t[s] = 0xFF;
        }
        vt.w = cp.dst_w;
        vt.h = cp.dst_h;
        vt.fbo_has_depth = true;
        vt.fbo_fmt = (uint8_t)cp.format;
        vt.fbo_slot = 0;
        out_slot = 0;
    } else {
        out_slot = (uint8_t)((vt.fbo_slot + 1u) % kEfbRing);
    }
    VgxmTarget*& dst_fbo = vt.fbo_ring[out_slot];
    if (!dst_fbo) {
        VgxmTargetDesc td;
        vgxm_target_desc_defaults(&td, cp.dst_w, cp.dst_h);
        td.with_depth = true;
        td.preserve_depth = false;
        td.scenes_per_frame = 4u;
        dst_fbo = vgxm_target_create(&td);
        if (dst_fbo && cp.format == 4u) {
            const VgxmTexture* t = vgxm_target_texture(dst_fbo);
            if (t) {
                sceGxmTextureSetFormat(const_cast<SceGxmTexture*>(vgxm_texture_raw(t)),
                                       SCE_GXM_TEXTURE_FORMAT_X8U8U8U8_1BGR);
            }
        }
        vt.fbo_wrap_s[out_slot] = 0;
        vt.fbo_wrap_t[out_slot] = 0;
    }
    return dst_fbo;
}

static VgxmTarget* copy_efb_to_texture(const EfbCopyCmd& cp, bool crop_43_center = false) {
    if (cp.tex_id == 0 || cp.dst_w == 0 || cp.dst_h == 0 || cp.depth) return nullptr;
    if (cp.tex_id >= g_textures.size()) g_textures.resize((size_t)cp.tex_id + 64u);
    auto& vt = g_textures[cp.tex_id];
    if (vt.tex) { vgxm_texture_destroy(vt.tex); vt.tex = nullptr; }
    if (vt.w != cp.dst_w || vt.h != cp.dst_h || vt.fbo_has_depth || vt.fbo_fmt != 0xFFu) {
        for (uint32_t s = 0; s < kEfbRing; s++) {
            if (vt.fbo_ring[s]) { vgxm_target_destroy(vt.fbo_ring[s]); vt.fbo_ring[s] = nullptr; }
            vt.fbo_wrap_s[s] = vt.fbo_wrap_t[s] = 0xFF;
        }
        vt.w = cp.dst_w;
        vt.h = cp.dst_h;
        vt.fbo_has_depth = false;
        vt.fbo_fmt = 0xFFu;
        vt.fbo_slot = 0;
    } else {
        vt.fbo_slot = (uint8_t)((vt.fbo_slot + 1u) % kEfbRing);
    }
    VgxmTarget*& dst_fbo = vt.fbo_ring[vt.fbo_slot];
    if (!dst_fbo) {
        VgxmTargetDesc td;
        vgxm_target_desc_defaults(&td, cp.dst_w, cp.dst_h);
        td.with_depth = false;
        td.scenes_per_frame = 4u;
        dst_fbo = vgxm_target_create(&td);
        vt.fbo_wrap_s[vt.fbo_slot] = 0;
        vt.fbo_wrap_t[vt.fbo_slot] = 0;
    }
    if (dst_fbo) {
        blit_efb_rect(dst_fbo, 0, 0, (int)cp.dst_w, (int)cp.dst_h,
                      cp.src_x, cp.src_y, cp.src_w, cp.src_h,
                      (cp.format == 4u) ? -1 : (int)cp.format, crop_43_center);
    }
    return dst_fbo;
}

static void copy_writeback_from_target(const EfbCopyCmd& c, VgxmTarget* dst_fbo) {
    const uint32_t fmt = c.format & 0xFu;
    const uint32_t w = c.dst_w, h = c.dst_h;
    const bool one_byte = (fmt == 1u) || (fmt >= 7u && fmt <= 10u);
    const bool two_byte = (fmt == 3u) || (fmt == 11u) || (fmt == 12u);
    const bool colour   = (fmt == 4u) || (fmt == 5u) || (fmt == 6u);
    const uint32_t tw = one_byte ? 8u : 4u;
    const uint32_t bw = (w + tw - 1u) / tw;
    const uint32_t bh = (h + 3u) / 4u;
    const uint32_t bytes = (fmt == 6u) ? (bw * bh * 64u) : (bw * bh * 32u);
    const bool known = one_byte || two_byte || (colour && !c.depth);
    if (!dst_fbo || !known || w == 0u || h == 0u || (c.dest & 0x01FFFFFFu) + bytes > RAM_SIZE) {
        copy_writeback_done(c.writeback_ticket, {});
        return;
    }
    const VgxmTexture* vtex = vgxm_target_texture(dst_fbo);
    const SceGxmTexture* raw = vtex ? vgxm_texture_raw(vtex) : nullptr;
    const uint8_t* px = raw ? static_cast<const uint8_t*>(sceGxmTextureGetData(raw)) : nullptr;
    if (!px) {
        copy_writeback_done(c.writeback_ticket, {});
        return;
    }
    vgxm_wait_idle();
    uint32_t rt_w = w, rt_h = h;
    vgxm_target_size(dst_fbo, &rt_w, &rt_h);
    const uint32_t stride_bytes = ((rt_w + 63u) & ~63u) * 4u;
    auto at = [&](uint32_t x, uint32_t y) -> const uint8_t* {
        if (x >= rt_w) x = rt_w - 1u;
        if (y >= rt_h) y = rt_h - 1u;
        return px + (size_t)y * stride_bytes + (size_t)x * 4u;
    };
    std::vector<uint8_t> encoded(bytes);
    uint8_t* out = encoded.data();
    for (uint32_t by = 0; by < bh; by++) {
        for (uint32_t bx = 0; bx < bw; bx++) {
            uint8_t* blk = out + ((size_t)by * bw + bx) * (fmt == 6u ? 64u : 32u);
            if (one_byte) {
                for (uint32_t i = 0; i < 32u; i++) {
                    blk[i] = at(bx * 8u + (i & 7u), by * 4u + (i >> 3))[0];
                }
                continue;
            }
            for (uint32_t i = 0; i < 16u; i++) {
                const uint8_t* p = at(bx * 4u + (i & 3u), by * 4u + (i >> 2));
                if (two_byte) {
                    blk[2u * i] = p[3]; blk[2u * i + 1u] = p[0];
                    continue;
                }
                if (fmt == 6u) {
                    blk[2u * i] = p[3]; blk[2u * i + 1u] = p[0];
                    blk[32u + 2u * i] = p[1]; blk[32u + 2u * i + 1u] = p[2];
                    continue;
                }
                uint16_t v;
                if (fmt == 4u) {
                    v = (uint16_t)(((p[0] >> 3) << 11) | ((p[1] >> 2) << 5) | (p[2] >> 3));
                } else if (p[3] >= 0xE0u) {
                    v = (uint16_t)(0x8000u | ((p[0] >> 3) << 10) | ((p[1] >> 3) << 5) | (p[2] >> 3));
                } else {
                    v = (uint16_t)(((p[3] >> 5) << 12) | ((p[0] >> 4) << 8) | ((p[1] >> 4) << 4) | (p[2] >> 4));
                }
                blk[2u * i] = (uint8_t)(v >> 8);
                blk[2u * i + 1u] = (uint8_t)v;
            }
        }
    }
#ifdef POKECHAN_DEV_TOOLS
    fprintf(stderr, "[copy-wb] ticket=%u dest=%08X %ux%u fmt=%u bytes=%u\n",
            c.writeback_ticket, c.dest, w, h, fmt, bytes);
#endif
    copy_writeback_done(c.writeback_ticket, std::move(encoded));
}

struct SceneUboCache {
    SceneUboData data{};
    uint32_t last_light_set = ~0u;
    float last_proj[7] = {};
    float last_vp[6] = {};
    uint32_t last_bp59 = ~0u;
    float last_wx = 0.0f;
    bool valid = false;
};

/* Upload vertex uniforms: scene/camera/lights go into BUFFER[0] UBO (only re-uploaded when changed),
 * leaving only small per-object matrices/material/texgen in the default uniform ring. */
static void write_vertex_uniforms(const PixelState& st, int xf_mode, const GpuXfState* xf,
                                  const GpuXfLightSet* light_sets, size_t light_total,
                                  const GpuSkinMtx* skin_mtxs, size_t skin_total,
                                  SceneUboCache& sc, bool full_width_16_9, bool offscreen_pass) {
    const uint32_t* bp = st.bp;
    const bool is_yuv_43 = !offscreen_pass && is_fullscreen_43_yuv_video(st);
    const bool main_vp = !offscreen_pass && (fabsf(st.viewport[0]) >= 300.0f || is_yuv_43);
    const bool native_16_9_persp = is_native_16_9_persp(st.proj);
    float wx = 1.0f;
    if (is_yuv_43) {
        // Keep full-screen HVQM4 anime/movie playback (Pichu Bros, tpclogo) strictly 4:3.
        wx = kVitaWideWx;
    } else if (offscreen_pass && native_16_9_persp) {
        // Keep offscreen TV-screen EFB renders (e.g. Shop 'N Squirtle / attract TV) native 4:3
        // so the 4:3 TV texture never shows 16:9 backstage edges or horizontal squish!
        wx = 1.0f / kVitaWideWx;
    } else if (main_vp) {
        if (full_width_16_9) {
            wx = native_16_9_persp ? (1.0f / kVitaWideWx) : 1.0f;
        } else if (!native_16_9_persp) {
            wx = kVitaWideWx;
        }
    }

    if (xf_mode == 0) {
        const float* p = st.proj;
        float P[16] = {};
        if (((int)p[6] & 1) == 0) {
            P[0] = p[0] * wx; P[8] = p[1] * wx; P[5] = p[2]; P[9] = p[3]; P[10] = p[4]; P[14] = p[5]; P[11] = -1.0f;
        } else {
            P[0] = p[0] * wx; P[12] = p[1] * wx; P[5] = p[2]; P[13] = p[3]; P[10] = p[4]; P[14] = p[5]; P[15] = 1.0f;
        }
        int xoff = (int)(bp[0x59] & 0x3FF) * 2;
        int yoff = (int)((bp[0x59] >> 10) & 0x3FF) * 2;
        const float* vp = st.viewport;
        float vfar = std::min(vp[5], 16777215.0f);
        float vp_a[4] = {
            2.0f * (vp[3] - xoff) / g_pass_eff_w - 1.0f,
            2.0f * vp[0] / g_pass_eff_w,
            2.0f * (vp[4] - yoff) / g_pass_eff_h - 1.0f,
            2.0f * vp[1] / g_pass_eff_h
        };
        float vp_b[4] = { vfar / 16777215.0f, vp[2] / 16777215.0f, 0.0f, 0.0f };
        void* vu = vgxm_reserve_vertex_uniforms();
        if (!vu) return;
        vgxm_uniform_write_fast(vu, g_vu_proj, P, 16u);
        vgxm_uniform_write_fast(vu, g_vu_vp_a, vp_a, 4u);
        vgxm_uniform_write_fast(vu, g_vu_vp_b, vp_b, 4u);
        return;
    }

    if (xf) {
        const uint32_t ls_idx = xf->light_set;
        const bool cam_dirty = !sc.valid ||
                               sc.last_wx != wx ||
                               sc.last_bp59 != bp[0x59] ||
                               memcmp(sc.last_proj, st.proj, sizeof(sc.last_proj)) != 0 ||
                               memcmp(sc.last_vp, st.viewport, sizeof(sc.last_vp)) != 0;
        const bool lgt_dirty = !sc.valid ||
                               sc.last_light_set != ls_idx ||
                               memcmp(sc.data.lattn, xf->lattn, 16) != 0;
        if (cam_dirty || lgt_dirty) {
            if (cam_dirty) {
                const float* p = st.proj;
                memset(sc.data.proj, 0, sizeof(sc.data.proj));
                if (((int)p[6] & 1) == 0) {
                    sc.data.proj[0] = p[0] * wx; sc.data.proj[8] = p[1] * wx; sc.data.proj[5] = p[2];
                    sc.data.proj[9] = p[3]; sc.data.proj[10] = p[4]; sc.data.proj[14] = p[5]; sc.data.proj[11] = -1.0f;
                } else {
                    sc.data.proj[0] = p[0] * wx; sc.data.proj[12] = p[1] * wx; sc.data.proj[5] = p[2];
                    sc.data.proj[13] = p[3]; sc.data.proj[10] = p[4]; sc.data.proj[14] = p[5]; sc.data.proj[15] = 1.0f;
                }
                int xoff = (int)(bp[0x59] & 0x3FF) * 2;
                int yoff = (int)((bp[0x59] >> 10) & 0x3FF) * 2;
                const float* vp = st.viewport;
                float vfar = std::min(vp[5], 16777215.0f);
                sc.data.vp_a[0] = 2.0f * (vp[3] - xoff) / g_pass_eff_w - 1.0f;
                sc.data.vp_a[1] = 2.0f * vp[0] / g_pass_eff_w;
                sc.data.vp_a[2] = 2.0f * (vp[4] - yoff) / g_pass_eff_h - 1.0f;
                sc.data.vp_a[3] = 2.0f * vp[1] / g_pass_eff_h;
                sc.data.vp_b[0] = vfar / 16777215.0f;
                sc.data.vp_b[1] = vp[2] / 16777215.0f;
                sc.data.vp_b[2] = 0.0f;
                sc.data.vp_b[3] = 0.0f;
                memcpy(sc.last_proj, st.proj, sizeof(sc.last_proj));
                memcpy(sc.last_vp, st.viewport, sizeof(sc.last_vp));
                sc.last_bp59 = bp[0x59];
                sc.last_wx = wx;
            }
            if (lgt_dirty) {
                memcpy(sc.data.lattn, xf->lattn, 16);
                if (ls_idx < light_total) {
                    const GpuXfLightSet& ls = light_sets[ls_idx];
                    const uint32_t nl = ls.count < 8u ? ls.count : 8u;
                    const uint32_t nl0 = nl < 4u ? nl : 4u;
                    for (uint32_t i = 0; i < nl0; i++) {
                        memcpy(sc.data.lp[i],    ls.lights[i].pos_dir,  16);
                        memcpy(sc.data.lc[i],    ls.lights[i].col,      16);
                        memcpy(sc.data.ld[i],    ls.lights[i].dir,      16);
                        memcpy(sc.data.lcos[i],  ls.lights[i].cos_att,  16);
                        memcpy(sc.data.ldist[i], ls.lights[i].dist_att, 16);
                        memcpy(sc.data.lm[i],    ls.lights[i].mask,     16);
                    }
                    for (uint32_t i = 4u; i < nl; i++) {
                        const uint32_t j = i - 4u;
                        memcpy(sc.data.lp2[j],    ls.lights[i].pos_dir,  16);
                        memcpy(sc.data.lc2[j],    ls.lights[i].col,      16);
                        memcpy(sc.data.ld2[j],    ls.lights[i].dir,      16);
                        memcpy(sc.data.lcos2[j],  ls.lights[i].cos_att,  16);
                        memcpy(sc.data.ldist2[j], ls.lights[i].dist_att, 16);
                        memcpy(sc.data.lm2[j],    ls.lights[i].mask,     16);
                    }
                }
                sc.last_light_set = ls_idx;
            }
            void* ubo_gpu = vgxm_alloc_transient(sizeof(SceneUboData), 16u);
            if (ubo_gpu) {
                memcpy(ubo_gpu, &sc.data, sizeof(SceneUboData));
                vgxm_bind_vertex_ubo(0u, ubo_gpu);
                sc.valid = true;
            }
        }

        void* vu = vgxm_reserve_vertex_uniforms();
        if (!vu) return;
        if (xf_mode == 3) {
            vgxm_uniform_write_fast(vu, g_vxf_unlit.pm,   xf->posmtx, 12u);
            vgxm_uniform_write_fast(vu, g_vxf_unlit.mat0, &xf->mat[0][0], 4u);
            float cf0[4] = { xf->cf[0][0], xf->af[0][0], xf->nrmmtx[7], 0.0f };
            vgxm_uniform_write_fast(vu, g_vxf_unlit.cf0,  cf0, 4u);
            return;
        }
        if (xf_mode == 4 || xf_mode == 5) {
            const VgxmXfFastUniforms& fu = (xf_mode == 5) ? g_vxf_spot2 : g_vxf_lit2;
            vgxm_uniform_write_fast(vu, fu.pm,   xf->posmtx, 12u);
            vgxm_uniform_write_fast(vu, fu.nm,   xf->nrmmtx, 12u);
            vgxm_uniform_write_fast(vu, fu.mat0, &xf->mat[0][0], 4u);
            vgxm_uniform_write_fast(vu, fu.amb0, &xf->amb[0][0], 4u);
            float cf0[4] = { xf->cf[0][0], xf->cf[0][1], xf->cf[0][3], xf->af[0][0] };
            vgxm_uniform_write_fast(vu, fu.cf0,  cf0, 4u);
            return;
        }
        if (xf_mode == 6 || xf_mode == 7) {
            const VgxmXfUniforms& u = (xf_mode == 7) ? g_vxf_spec2 : g_vxf_fast2;
            vgxm_uniform_write_fast(vu, u.pm,  xf->posmtx, 12u);
            vgxm_uniform_write_fast(vu, u.nm,  xf->nrmmtx, 12u);
            vgxm_uniform_write_fast(vu, u.mat, &xf->mat[0][0], 8u);
            vgxm_uniform_write_fast(vu, u.amb, &xf->amb[0][0], 8u);
            vgxm_uniform_write_fast(vu, u.cf,  &xf->cf[0][0],  8u);
            float af01[4] = { xf->af[0][0], xf->af[1][0], 0.0f, 0.0f };
            vgxm_uniform_write_fast(vu, u.af,  af01, 4u);
            vgxm_uniform_write_fast(vu, u.tg,  &xf->texgen[0][0], 8u);
            if ((xf->texgen[0][0] >= -0.5f && xf->texgen[0][3] < 0.5f) ||
                (xf->texgen[1][0] >= -0.5f && xf->texgen[1][3] < 0.5f)) {
                vgxm_uniform_write_fast(vu, u.tm, &xf->texmtx[0][0], 24u);
            }
            return;
        }
        const VgxmXfUniforms& u = (xf_mode == 2) ? g_vxfs : g_vxf;
        if (xf_mode == 2 && skin_mtxs && xf->skin_count > 0 &&
            xf->skin_offset + xf->skin_count <= skin_total) {
            uint32_t s_cnt = xf->skin_count > 10u ? 10u : xf->skin_count;
            float pm_arr[120], nm_arr[120];
            for (uint32_t s = 0; s < s_cnt; s++) {
                memcpy(pm_arr + s * 12, skin_mtxs[xf->skin_offset + s].pm, 48);
                memcpy(nm_arr + s * 12, skin_mtxs[xf->skin_offset + s].nm, 48);
            }
            vgxm_uniform_write_fast(vu, u.pm, pm_arr, s_cnt * 12u);
            vgxm_uniform_write_fast(vu, u.nm, nm_arr, s_cnt * 12u);
            float meta[4] = { xf->nrmmtx[3], xf->nrmmtx[7], xf->nrmmtx[11], 0.0f };
            vgxm_uniform_write_fast(vu, u.meta, meta, 4u);
        } else {
            vgxm_uniform_write_fast(vu, u.pm, xf->posmtx, 12u);
            vgxm_uniform_write_fast(vu, u.nm, xf->nrmmtx, 12u);
        }
        vgxm_uniform_write_fast(vu, u.mat, &xf->mat[0][0], 8u);
        vgxm_uniform_write_fast(vu, u.amb, &xf->amb[0][0], 8u);
        vgxm_uniform_write_fast(vu, u.cf,  &xf->cf[0][0],  8u);
        vgxm_uniform_write_fast(vu, u.af,  &xf->af[0][0],  8u);
        vgxm_uniform_write_fast(vu, u.tg,  &xf->texgen[0][0], 16u);
        bool need_tm = false;
        for (int t = 0; t < 4; t++) {
            if (xf->texgen[t][0] >= -0.5f && xf->texgen[t][3] < 0.5f) { need_tm = true; break; }
        }
        if (need_tm) {
            vgxm_uniform_write_fast(vu, u.tm, &xf->texmtx[0][0], 48u);
        }
    }
}

static void write_fragment_uniforms(const VgxmTevFrag& frag, const PixelState& st) {
    if (!frag.has_any_fu) return;
    void* fu = vgxm_reserve_fragment_uniforms();
    if (!fu) return;
    const uint32_t* bp = st.bp;
    if (frag.uses_reg_mask) {
        for (int r = 0; r < 4; r++) {
            if (!(frag.uses_reg_mask & (1u << r))) continue;
            uint32_t ra = st.tev_reg[r][0], bg = st.tev_reg[r][1];
            float v[4] = {
                sx11(ra) / 255.0f,
                sx11(bg >> 12) / 255.0f,
                sx11(bg) / 255.0f,
                sx11(ra >> 12) / 255.0f
            };
            vgxm_uniform_write_fast(fu, frag.u_reg[r], v, 4u);
        }
    }
    if (frag.uses_konst) {
        float kon[4][4];
        for (int r = 0; r < 4; r++) {
            uint32_t ka = st.tev_konst[r][0], kb = st.tev_konst[r][1];
            kon[r][0] = (ka & 0xFF) / 255.0f;
            kon[r][1] = ((kb >> 12) & 0xFF) / 255.0f;
            kon[r][2] = (kb & 0xFF) / 255.0f;
            kon[r][3] = ((ka >> 12) & 0xFF) / 255.0f;
        }
        for (uint32_t s = 0; s < frag.nstages && s < 16; s++) {
            if (!frag.u_kstage[s].param) continue;
            float ks[4];
            eval_stage_konst(bp, kon, (int)s, ks);
            vgxm_uniform_write_fast(fu, frag.u_kstage[s], ks, 4u);
        }
    }
    if (frag.u_alpharef.param) {
        uint32_t af = bp[0xF3] & 0xFFFF;
        float ar[4] = {
            (float)(af & 0xFF) / 255.0f,
            (float)((af >> 8) & 0xFF) / 255.0f,
            0.0f, 0.0f
        };
        vgxm_uniform_write_fast(fu, frag.u_alpharef, ar, 4u);
    }
}

static inline int select_xf_mode(const GpuXfState& xf, bool frag_uses_col1, uint8_t frag_used_uv_mask,
                                   const GpuXfLightSet* light_sets, size_t light_total) {
    if (xf.skin_count > 0) return 2;
    const float numcol = xf.nrmmtx[7];
    const bool use_c1 = (numcol >= 1.5f && frag_uses_col1);
    const bool has_af = (xf.af[0][2] >= 0.5f) || (use_c1 && xf.af[1][2] >= 0.5f);
    const bool has_spec = (xf.lattn[0] > 0.5f && xf.lattn[0] < 1.5f) ||
                          (use_c1 && xf.lattn[2] > 0.5f && xf.lattn[2] < 1.5f);
    const bool many_lights = (xf.nrmmtx[11] >= 2.5f);

    bool tg_non_pass = false;
    bool tg_hi_non_pass = false;
    for (int t = 0; t < 4; t++) {
        if (!(frag_used_uv_mask & (1u << t))) continue;
        float row = xf.texgen[t][0];
        if (row < -0.5f) continue;
        if (xf.texgen[t][3] < 0.5f || fabsf(row - (float)(5 + t)) > 0.25f) {
            tg_non_pass = true;
            if (t >= 2) tg_hi_non_pass = true;
        }
    }
    if (tg_non_pass || use_c1) {
        if (!has_af && !many_lights && !tg_hi_non_pass) {
            return has_spec ? 7 : 6;
        }
        if (tg_non_pass) g_xf_rej[0]++;
        else g_xf_rej[1]++;
        return 1;
    }
    if (xf.cf[0][2] < 0.5f && xf.af[0][2] < 0.5f) return 3;
    if (xf.af[0][2] >= 0.5f) { g_xf_rej[2]++; return 1; }
    if (many_lights) { g_xf_rej[4]++; return 1; }
    if (numcol <= 0.5f) return 3;
    if (xf.lattn[0] > 0.5f && xf.lattn[0] < 1.5f) return 7;
    if (xf.lattn[0] > 2.5f) {
        bool unit_attn = true;
        if (xf.light_set < light_total) {
            const GpuXfLightSet& ls = light_sets[xf.light_set];
            uint32_t nl = ls.count < 2u ? ls.count : 2u;
            for (uint32_t i = 0; i < nl; i++) {
                const auto& L = ls.lights[i];
                if (L.mask[0] < 0.5f) continue;
                if (L.cos_att[0] != 1.0f || L.cos_att[1] != 0.0f || L.cos_att[2] != 0.0f ||
                    L.dist_att[0] != 1.0f || L.dist_att[1] != 0.0f || L.dist_att[2] != 0.0f) {
                    unit_attn = false;
                    break;
                }
            }
        }
        return unit_attn ? 4 : 5;
    }
    return 4;
}

// Conservative view-frustum AABB test for rigid (non-skinned) static meshes in perspective 3D passes.
// Eliminates off-screen room/stage props before GPU state setup & vertex shading with zero pop-in.
static inline bool is_static_aabb_outside_frustum(const PixelState& st, const VgxmStaticMesh& sm,
                                                  const GpuXfState& xf, bool full_width_16_9,
                                                  bool offscreen_pass) {
    if (xf.skin_count != 0u || full_width_16_9) return false;
    if (sm.min_x > sm.max_x || sm.min_y > sm.max_y || sm.min_z > sm.max_z) return false;
    const float* p = st.proj;
    if (((int)p[6] & 1) != 0 || is_ui_proj(p)) return false; // 3D perspective only (never cull 2D/UI cams)
    if (fabsf(st.viewport[0]) < 100.0f || fabsf(st.viewport[1]) < 100.0f) return false;

    const int xoff = (int)(st.bp[0x59] & 0x3FF) * 2;
    const int yoff = (int)((st.bp[0x59] >> 10) & 0x3FF) * 2;
    const float vpa0 = 2.0f * (st.viewport[3] - xoff) / g_pass_eff_w - 1.0f;
    const float vpa1 = 2.0f * st.viewport[0] / g_pass_eff_w;
    const float vpa2 = 2.0f * (st.viewport[4] - yoff) / g_pass_eff_h - 1.0f;
    const float vpa3 = 2.0f * st.viewport[1] / g_pass_eff_h;
    if (fabsf(vpa0) > 0.15f || fabsf(vpa2) > 0.15f ||
        fabsf(vpa1) > 1.15f || fabsf(vpa3) > 1.15f) return false;

    const bool is_yuv_43 = !offscreen_pass && is_fullscreen_43_yuv_video(st);
    const bool main_vp = !offscreen_pass && (fabsf(st.viewport[0]) >= 300.0f || is_yuv_43);
    const bool native_16_9_persp = is_native_16_9_persp(p);
    float wx = 1.0f;
    if (is_yuv_43) wx = kVitaWideWx;
    else if (offscreen_pass && native_16_9_persp) wx = 1.0f / kVitaWideWx;
    else if (main_vp && !native_16_9_persp) wx = kVitaWideWx;

    const float P0 = p[0] * wx;
    const float P8 = p[1] * wx;
    const float P5 = p[2];
    const float P9 = p[3];
    if (P0 <= 1e-4f || P5 <= 1e-4f) return false;

    const float cx = 0.5f * (sm.min_x + sm.max_x);
    const float cy = 0.5f * (sm.min_y + sm.max_y);
    const float cz = 0.5f * (sm.min_z + sm.max_z);
    const float hx = 0.5f * (sm.max_x - sm.min_x);
    const float hy = 0.5f * (sm.max_y - sm.min_y);
    const float hz = 0.5f * (sm.max_z - sm.min_z);

    const float* m = xf.posmtx;
    const float vx = m[0] * cx + m[1] * cy + m[2]  * cz + m[3];
    const float vy = m[4] * cx + m[5] * cy + m[6]  * cz + m[7];
    const float vz = m[8] * cx + m[9] * cy + m[10] * cz + m[11];

    const float ex = fabsf(m[0]) * hx + fabsf(m[1]) * hy + fabsf(m[2])  * hz;
    const float ey = fabsf(m[4]) * hx + fabsf(m[5]) * hy + fabsf(m[6])  * hz;
    const float ez = fabsf(m[8]) * hx + fabsf(m[9]) * hy + fabsf(m[10]) * hz;

    // Completely behind eye plane (clip_w = -z <= 0)
    if (vz - ez > 0.0f) return true;

    // 4 frustum side planes with generous 6% safety margin (exact linear clip-plane bounds)
    constexpr float kMargin = 1.06f;
    const float aL = P8 - kMargin;
    if (P0 * vx + aL * vz + P0 * ex + fabsf(aL) * ez < 0.0f) return true;
    const float aR = P8 + kMargin;
    if (P0 * vx + aR * vz - P0 * ex - fabsf(aR) * ez > 0.0f) return true;
    const float aB = P9 - kMargin;
    if (P5 * vy + aB * vz + P5 * ey + fabsf(aB) * ez < 0.0f) return true;
    const float aT = P9 + kMargin;
    if (P5 * vy + aT * vz - P5 * ey - fabsf(aT) * ez > 0.0f) return true;
    return false;
}

void vita_render_batch(const Batch& b) {
    auto t_start = std::chrono::steady_clock::now();
    g_swap_ms_accum = 0;

    /* Pre-scan batch commands to decide full or split-pass direct-to-backbuffer rendering */
    int last_tex_copy_idx = -1;
    uint32_t num_tex_copies = 0u;
    bool has_present = false;
    uint32_t pres_sx = 0, pres_sy = 0, pres_sw = g_last_disp_w, pres_sh = g_last_disp_h;
    for (size_t i = 0; i < b.cmds.size(); i++) {
        const Cmd& c = b.cmds[i];
        if (c.type == CmdType::EfbCopy && !c.copy.to_xfb) {
            last_tex_copy_idx = (int)i;
            num_tex_copies++;
        } else if (!has_present && (c.type == CmdType::Present || (c.type == CmdType::EfbCopy && c.copy.to_xfb))) {
            has_present = true;
            pres_sx = c.copy.src_x;
            pres_sy = c.copy.src_y;
            pres_sw = (c.copy.src_w > 0 && c.copy.src_w <= EFB_W) ? c.copy.src_w : g_last_disp_w;
            pres_sh = (c.copy.src_h > 0 && c.copy.src_h <= EFB_H) ? c.copy.src_h : g_last_disp_h;
        }
    }
    const bool full_clear_ready = g_efb_need_clear && g_efb_pending_clear.clear_color && g_efb_pending_clear.clear_depth;
    const bool can_present_direct = (has_present && pres_sx == 0 && pres_sy == 0);
    // Split-pass direct-BB + Direct-to-dst_fbo: when a frame has a single mid-frame EFB-to-texture
    // copy (e.g. 448x336 Oak TV or 640x448 pass, fmt=4) that clears color+depth, render the TV/pre-copy
    // pass DIRECTLY into dst_fbo (with preserve_depth=false -> 0 depth store, and ZERO blit_efb_rect copy!),
    // then render the main scene directly into the native 960x544 swapchain backbuffer.
    bool split_direct_bb = false;
    bool want_direct_copy = false;
    if (last_tex_copy_idx >= 0 && can_present_direct) {
        const EfbCopyCmd& lc = b.cmds[last_tex_copy_idx].copy;
        if (lc.clear && lc.clear_color && lc.clear_z) {
            split_direct_bb = true;
            if (num_tex_copies == 1u && full_clear_ready && !lc.depth && lc.tex_id != 0u &&
                lc.format == 4u && lc.src_x == 0u && lc.src_y == 0u &&
                lc.src_w > 0u && lc.src_h > 0u && lc.dst_w > 0u && lc.dst_h > 0u) {
                want_direct_copy = true;
            }
        }
    }
    bool any_dst_alpha_blend = false;
    bool any_dst_alpha_blend_pre = false;
    for (size_t i = 0; i < b.cmds.size(); i++) {
        const Cmd& c = b.cmds[i];
        if (c.type == CmdType::Draw && c.state < b.states.size()) {
            uint32_t bm = b.states[c.state].bp[0x41];
            if ((bm & 1u) && ((((bm >> 8) & 7u) >= 6u) || (((bm >> 5) & 7u) >= 6u))) {
                if (last_tex_copy_idx >= 0 && (int)i < last_tex_copy_idx) any_dst_alpha_blend_pre = true;
                else any_dst_alpha_blend = true;
            }
        }
    }

    ensure_frame();
    upload_textures(b);
    g_batch_nicecard_bg = false;
    const size_t final_pass_start = (last_tex_copy_idx >= 0) ? ((size_t)last_tex_copy_idx + 1u) : 0u;
    for (size_t ci = final_pass_start; ci < b.cmds.size(); ci++) {
        const Cmd& c = b.cmds[ci];
        if (c.type != CmdType::Draw || c.state >= b.states.size()) continue;
        if (tex_widescreen_bg_kind(b.states[c.state]) == 7u) {
            g_batch_nicecard_bg = true;
            break;
        }
    }
    upload_static_meshes(b);

    g_direct_copy_target = nullptr;
    g_direct_copy_w = 0u;
    g_direct_copy_h = 0u;
    g_direct_copy_tex_id = 0u;
    g_direct_copy_slot = 0u;
    g_pass_direct_bb = (last_tex_copy_idx < 0 && can_present_direct && full_clear_ready);
    if (g_pass_direct_bb) {
        g_pass_eff_w = (float)pres_sw;
        g_pass_eff_h = (float)pres_sh;
        g_direct_bb_frames++;
    } else if (want_direct_copy) {
        const EfbCopyCmd& lc = b.cmds[last_tex_copy_idx].copy;
        uint8_t dslot = 0u;
        VgxmTarget* dt = prepare_direct_copy_fbo(lc, dslot);
        if (dt) {
            g_direct_copy_target = dt;
            g_direct_copy_w = lc.dst_w;
            g_direct_copy_h = lc.dst_h;
            g_direct_copy_tex_id = lc.tex_id;
            g_direct_copy_slot = dslot;
            g_pass_eff_w = (float)lc.src_w;
            g_pass_eff_h = (float)lc.src_h;
            g_direct_copy_frames++;
            g_direct_bb_frames++;
        } else {
            if (full_clear_ready) g_efb_slot = (g_efb_slot + 1u) % kEfbRing;
            g_pass_eff_w = (float)EFB_W;
            g_pass_eff_h = (float)EFB_H;
            g_direct_bb_frames++;
        }
    } else {
        if (full_clear_ready) g_efb_slot = (g_efb_slot + 1u) % kEfbRing;
        g_pass_eff_w = (float)EFB_W;
        g_pass_eff_h = (float)EFB_H;
        if (split_direct_bb) g_direct_bb_frames++;
        else                 g_efb_fbo_frames++;
    }

    /* Copy dynamic batch vertices once into VitaGXM's zero-stall transient ring */
    const size_t nv = b.verts.size();
    const size_t ni = b.indices.size();
    const bool flat_vbase = (nv > 0 && nv <= 65535);
    GpuVertex* trans_verts = nullptr;
    if (nv > 0) {
        trans_verts = (GpuVertex*)vgxm_alloc_transient(nv * sizeof(GpuVertex), 16u);
        if (trans_verts) {
            memcpy(trans_verts, b.verts.data(), nv * sizeof(GpuVertex));
        }
    }
    const size_t nrv = b.dyn_raw_verts.size();
    const size_t nri = b.dyn_raw_indices.size();
    RawGpuVertex* trans_raw_verts = nullptr;
    uint16_t* trans_raw_indices = nullptr;
    if (nrv > 0 && nri > 0) {
        trans_raw_verts = (RawGpuVertex*)vgxm_alloc_transient(nrv * sizeof(RawGpuVertex), 16u);
        trans_raw_indices = (uint16_t*)vgxm_alloc_transient(nri * sizeof(uint16_t), 16u);
        if (trans_raw_verts && trans_raw_indices) {
            memcpy(trans_raw_verts, b.dyn_raw_verts.data(), nrv * sizeof(RawGpuVertex));
            memcpy(trans_raw_indices, b.dyn_raw_indices.data(), nri * sizeof(uint16_t));
        } else {
            trans_raw_verts = nullptr;
            trans_raw_indices = nullptr;
        }
    }
    auto t_vbuf = std::chrono::steady_clock::now();

    // Detect Pokemon Mini widescreen backdrop pass (kind 1 = cart case, kind 2 = live tiled bg)
    // and patterned Pokemon Channel eyecatcher bump pass (kind 6 in the final fullscreen pass ONLY,
    // so an offscreen TV eyecatcher never leaks g_batch_eyecatch_bg into the 3D Bedroom pass!).
    g_batch_ws_bg_kind = 0u;
    g_batch_eyecatch_bg = false;
    for (const auto& st : b.states) {
        const uint8_t k = tex_widescreen_bg_kind(st);
        if (g_batch_ws_bg_kind == 0u && (k == 1u || k == 2u)) {
            g_batch_ws_bg_kind = k;
            memcpy(g_batch_ws_bg_proj, st.proj, sizeof(g_batch_ws_bg_proj));
            break;
        }
    }
    for (size_t ci = final_pass_start; ci < b.cmds.size(); ci++) {
        const Cmd& c = b.cmds[ci];
        if (c.type != CmdType::Draw || c.state >= b.states.size()) continue;
        const PixelState& st = b.states[c.state];
        if (tex_widescreen_bg_kind(st) == 6u) {
            g_batch_eyecatch_bg = true;
            memcpy(g_batch_eyecatch_proj, st.proj, sizeof(g_batch_eyecatch_proj));
            break;
        }
    }

    // Locate the dedicated cursor pass (fn_800AC54C Z-clear + cursor hand JObj in fn_8002AF48)
    // so the cursor and its action badge ("Say Hi", etc.) render across full 16:9 [0..960]
    // while keeping use_wx=true (1:1 aspect) and keeping Pokeball curtains/menus clipped to 4:3.
    const bool tex_copy_clears_efb_pre = (last_tex_copy_idx >= 0 &&
                                          b.cmds[last_tex_copy_idx].copy.clear &&
                                          b.cmds[last_tex_copy_idx].copy.clear_color);
    const size_t cursor_scan_start = tex_copy_clears_efb_pre ? ((size_t)last_tex_copy_idx + 1u) : 0u;
    size_t cursor_zclear_idx = ~size_t(0);
    size_t cursor_pass_end_idx = 0u;
    float  cursor_raw_nx = 0.0f, cursor_raw_ny = 0.0f;
    float  cursor_proj[7] = {};
    for (size_t ci = cursor_scan_start; ci < b.cmds.size(); ci++) {
        const Cmd& cc = b.cmds[ci];
        if (cc.type != CmdType::Draw || cc.state >= b.states.size()) continue;
        float cx = 0.0f, cy = 0.0f;
        if (is_cursor_zclear_cmd(b.states[cc.state], b, cc, cx, cy)) {
            cursor_zclear_idx = ci;
            cursor_raw_nx = cx;
            cursor_raw_ny = cy;
            memcpy(cursor_proj, b.states[cc.state].proj, sizeof(cursor_proj));
            cursor_pass_end_idx = b.cmds.size();
            for (size_t cj = ci + 1; cj < b.cmds.size(); cj++) {
                const Cmd& nc = b.cmds[cj];
                if (nc.type == CmdType::EfbCopy) {
                    cursor_pass_end_idx = cj;
                    break;
                }
                if (nc.type == CmdType::Draw && nc.state < b.states.size()) {
                    const PixelState& nst = b.states[nc.state];
                    if (!same_proj7(nst.proj, cursor_proj)) {
                        cursor_pass_end_idx = cj;
                        break;
                    }
                    // Next Z-only clear (e.g. fn_800AC3B4 before Pokeball transition curtains) ends cursor pass
                    if ((nst.bp[0x41] & 0x18u) == 0u && (nst.bp[0x40] & 0x1Fu) == 0x1Fu) {
                        cursor_pass_end_idx = cj;
                        break;
                    }
                }
            }
            break;
        }
    }
    const bool cursor_near_edge = (cursor_zclear_idx != ~size_t(0)) &&
                                  (cursor_raw_nx < -0.50f || cursor_raw_nx > 0.50f);

    bool presented = false;
    VgxmPipeline* cur_pipe = nullptr;
    VgxmTevFrag* cur_frag = nullptr;
    uint32_t last_tev_serial = 0u;
    int last_tev_clip = -1;
    uint32_t last_pipe_key = ~0u;
    bool fu_valid = false;
    const VgxmTevFrag* last_fu_frag = nullptr;
    uint32_t last_fu_reg[4][2] = {};
    uint32_t last_fu_konst[4][2] = {};
    uint32_t last_fu_ksel[8] = {};
    uint32_t last_fu_af = ~0u;
    uint32_t last_state = ~0u;
    int last_prim = -1;
    int last_mode_xf = -1;
    uint32_t last_xf_idx = ~0u;
    int last_full_w16_9 = -1;
    int cur_2d_clip = -1;
    bool stencil_mask_drawn = false;
    bool sponsor_pillarbox_drawn = false;
    bool pmini_case_bg_drawn = false;
    uint32_t cur_zm = ~0u;
    int cur_dbias = -1;
    int cur_cull_mode = -1;
    const VgxmTexture* cur_tex[4] = {nullptr, nullptr, nullptr, nullptr};
    SceneUboCache scene_ubo{};
    static const VgxmStencilDesc kStencilClip43 = {
        true, false,
        { VGXM_STENCIL_EQUAL, VGXM_STENCIL_OP_KEEP, VGXM_STENCIL_OP_KEEP, VGXM_STENCIL_OP_KEEP, 0xFFu, 0x00u, 0u },
        {}
    };

    auto reset_pass_cache = [&]() {
        cur_pipe = nullptr;
        cur_frag = nullptr;
        last_tev_serial = 0u;
        last_tev_clip = -1;
        last_pipe_key = ~0u;
        fu_valid = false;
        last_fu_frag = nullptr;
        last_state = ~0u;
        last_prim = -1;
        last_mode_xf = -1;
        last_xf_idx = ~0u;
        last_full_w16_9 = -1;
        cur_2d_clip = -1;
        stencil_mask_drawn = false;
        sponsor_pillarbox_drawn = false;
        pmini_case_bg_drawn = false;
        cur_zm = ~0u;
        cur_dbias = -1;
        cur_cull_mode = -1;
        cur_tex[0] = cur_tex[1] = cur_tex[2] = cur_tex[3] = nullptr;
        scene_ubo.valid = false;
    };

    auto resolve_frag = [&](const PixelState& st, bool clip_4_3, bool skip_zero_at) -> VgxmTevFrag* {
        const int cidx = (clip_4_3 ? 1 : 0) | (skip_zero_at ? 2 : 0);
        if (st.tev_serial != 0u && st.tev_serial == last_tev_serial && cidx == last_tev_clip && cur_frag) {
            return cur_frag;
        }
        VgxmTevFrag* fp = nullptr;
        if (st.tev_serial != 0u) {
            TevSerialCacheEntry& ce = g_tev_serial_cache[cidx][st.tev_serial & 255u];
            if (ce.serial == st.tev_serial && ce.frag) {
                fp = ce.frag;
            } else {
                VitaTevKey key = make_vita_tev_key(st, clip_4_3, skip_zero_at);
                fp = &get_or_build_frag(key);
                ce.serial = st.tev_serial;
                ce.frag = fp;
            }
            last_tev_serial = st.tev_serial;
            last_tev_clip = cidx;
        } else {
            VitaTevKey key = make_vita_tev_key(st, clip_4_3, skip_zero_at);
            fp = &get_or_build_frag(key);
        }
        if (fp != cur_frag) last_pipe_key = ~0u;
        return fp;
    };

    auto apply_state = [&](const PixelState& st, int prim, int xf_mode, const GpuXfState* xf, VgxmTevFrag* frag_hint, bool full_width_16_9, bool unclip_4_3, bool offscreen_pass) -> bool {
        ensure_efb_pass();
        const uint32_t* bp = st.bp;
        uint32_t cull = (bp[0x00] >> 14) & 3u;
        if (prim == 0 && cull == 3u) return false;

        const bool need_pillarbox = !offscreen_pass && !g_direct_copy_target &&
                                    !sponsor_pillarbox_drawn &&
                                    (tex_widescreen_bg_kind(st) == 4u || is_fullscreen_43_yuv_video(st)) &&
                                    g_blit_pipe && g_black_tex;
        if (need_pillarbox) {
            // Paint pure-black sidebars [0..117] & [843..960] so 4:3 sponsor/credit splashes never leak the 3D room.
            vgxm_set_scissor(0u, 0u, EFB_TEX_W, EFB_TEX_H);
            vgxm_set_stencil_state(nullptr);
            vgxm_bind_pipeline(g_blit_pipe);
            vgxm_bind_texture(0u, g_black_tex);
            BlitVert* mv = (BlitVert*)vgxm_alloc_transient(8u * sizeof(BlitVert), 16u);
            uint16_t* mi = (uint16_t*)vgxm_alloc_transient(12u * sizeof(uint16_t), 16u);
            if (mv && mi) {
                const float xL = -1.0f + 2.0f * (117.0f / 960.0f);
                const float xR = -1.0f + 2.0f * (843.0f / 960.0f);
                mv[0] = { -1.0f,  1.0f, 0, 0 }; mv[1] = {    xL,  1.0f, 0, 0 };
                mv[2] = {    xL, -1.0f, 0, 0 }; mv[3] = { -1.0f, -1.0f, 0, 0 };
                mv[4] = {    xR,  1.0f, 0, 0 }; mv[5] = {  1.0f,  1.0f, 0, 0 };
                mv[6] = {  1.0f, -1.0f, 0, 0 }; mv[7] = {    xR, -1.0f, 0, 0 };
                mi[0] = 0; mi[1] = 1; mi[2] = 2; mi[3] = 0; mi[4] = 2; mi[5] = 3;
                mi[6] = 4; mi[7] = 5; mi[8] = 6; mi[9] = 4; mi[10] = 6; mi[11] = 7;
                vgxm_bind_vertex_stream(0u, mv);
                vgxm_draw_indexed(VGXM_PRIM_TRIANGLES, VGXM_INDEX_U16, mi, 12u);
            }
            sponsor_pillarbox_drawn = true;
            cur_pipe = nullptr;
            cur_frag = nullptr;
            last_pipe_key = ~0u;
            cur_zm = ~0u;
            cur_dbias = -1;
            cur_cull_mode = -1;
            cur_2d_clip = -1;
            cur_tex[0] = g_black_tex;
        }
        // Pokemon Mini cartridge case: paint solid sampled cream fill ONLY on the two widescreen side
        // strips [40..154] & [806..920] BEHIND the 16:9 blue border so left/right bands match the
        // artwork (x=150..810) seamlessly without overwriting 3D cartridges drawn earlier in the center!
        const bool need_pmini_cream = !offscreen_pass && !g_direct_copy_target &&
                                      !pmini_case_bg_drawn &&
                                      g_batch_ws_bg_kind == 1u && full_width_16_9 &&
                                      g_blit_pipe && g_pmini_cream_tex;
        if (need_pmini_cream) {
            vgxm_set_scissor(0u, 0u, EFB_TEX_W, EFB_TEX_H);
            vgxm_set_stencil_state(nullptr);
            vgxm_bind_pipeline(g_blit_pipe);
            vgxm_bind_texture(0u, g_pmini_cream_tex);
            BlitVert* mv = (BlitVert*)vgxm_alloc_transient(8u * sizeof(BlitVert), 16u);
            uint16_t* mi = (uint16_t*)vgxm_alloc_transient(12u * sizeof(uint16_t), 16u);
            if (mv && mi) {
                const float xL0 = -1.0f + 2.0f * (40.0f  / 960.0f);
                const float xL1 = -1.0f + 2.0f * (154.0f / 960.0f);
                const float xR0 = -1.0f + 2.0f * (806.0f / 960.0f);
                const float xR1 = -1.0f + 2.0f * (920.0f / 960.0f);
                const float yT  =  1.0f - 2.0f * (24.0f  / 544.0f);
                const float yB  =  1.0f - 2.0f * (520.0f / 544.0f);
                mv[0] = { xL0, yT, 0, 0 }; mv[1] = { xL1, yT, 1, 0 };
                mv[2] = { xL1, yB, 1, 1 }; mv[3] = { xL0, yB, 0, 1 };
                mv[4] = { xR0, yT, 0, 0 }; mv[5] = { xR1, yT, 1, 0 };
                mv[6] = { xR1, yB, 1, 1 }; mv[7] = { xR0, yB, 0, 1 };
                mi[0] = 0; mi[1] = 1; mi[2] = 2; mi[3] = 0; mi[4] = 2; mi[5] = 3;
                mi[6] = 4; mi[7] = 5; mi[8] = 6; mi[9] = 4; mi[10] = 6; mi[11] = 7;
                vgxm_bind_vertex_stream(0u, mv);
                vgxm_draw_indexed(VGXM_PRIM_TRIANGLES, VGXM_INDEX_U16, mi, 12u);
            }
            pmini_case_bg_drawn = true;
            cur_pipe = nullptr;
            cur_frag = nullptr;
            last_pipe_key = ~0u;
            cur_zm = ~0u;
            cur_dbias = -1;
            cur_cull_mode = -1;
            cur_2d_clip = -1;
            cur_tex[0] = g_pmini_cream_tex;
        }
        const bool scissor_4_3 = !offscreen_pass && !g_direct_copy_target && state_scissor_4_3(st, full_width_16_9, unclip_4_3);
        if (scissor_4_3 && !stencil_mask_drawn && g_stencil_mask_pipe) {
            // Paint stencil=1 on the two 16:9 sidebars [0..117] & [843..960] once per pass.
            vgxm_set_scissor(0u, 0u, EFB_TEX_W, EFB_TEX_H);
            vgxm_bind_pipeline(g_stencil_mask_pipe);
            vgxm_bind_texture(0u, g_white_tex);
            BlitVert* mv = (BlitVert*)vgxm_alloc_transient(8u * sizeof(BlitVert), 16u);
            uint16_t* mi = (uint16_t*)vgxm_alloc_transient(12u * sizeof(uint16_t), 16u);
            if (mv && mi) {
                const float xL = -1.0f + 2.0f * (117.0f / 960.0f);
                const float xR = -1.0f + 2.0f * (843.0f / 960.0f);
                mv[0] = { -1.0f,  1.0f, 0, 0 }; mv[1] = {    xL,  1.0f, 0, 0 };
                mv[2] = {    xL, -1.0f, 0, 0 }; mv[3] = { -1.0f, -1.0f, 0, 0 };
                mv[4] = {    xR,  1.0f, 0, 0 }; mv[5] = {  1.0f,  1.0f, 0, 0 };
                mv[6] = {  1.0f, -1.0f, 0, 0 }; mv[7] = {    xR, -1.0f, 0, 0 };
                mi[0] = 0; mi[1] = 1; mi[2] = 2; mi[3] = 0; mi[4] = 2; mi[5] = 3;
                mi[6] = 4; mi[7] = 5; mi[8] = 6; mi[9] = 4; mi[10] = 6; mi[11] = 7;
                vgxm_bind_vertex_stream(0u, mv);
                vgxm_draw_indexed(VGXM_PRIM_TRIANGLES, VGXM_INDEX_U16, mi, 12u);
            }
            stencil_mask_drawn = true;
            cur_pipe = nullptr;
            cur_frag = nullptr;
            last_pipe_key = ~0u;
            cur_zm = ~0u;
            cur_dbias = -1;
            cur_cull_mode = -1;
            cur_2d_clip = -1;
            cur_tex[0] = g_white_tex;
        }
        const bool clip_4_3 = state_clip_4_3(st, xf_mode > 0);
        const bool allow_aw = (g_pass_direct_bb && !any_dst_alpha_blend) ||
                              (g_direct_copy_target != nullptr && !any_dst_alpha_blend_pre);
        const bool skip_at0 = state_skip_zero_at(st, allow_aw);
        if (skip_at0) g_skip_at0_hits++;
        VgxmTevFrag* frag_ptr = frag_hint ? frag_hint : resolve_frag(st, clip_4_3, skip_at0);
        VgxmTevFrag& frag = *frag_ptr;
        uint32_t bm = bp[0x41] & 0xFFFu;
        uint32_t pkey = ((uint32_t)xf_mode << 12) | bm;
        VgxmPipeline* pipe = (frag_ptr == cur_frag && pkey == last_pipe_key)
                           ? cur_pipe
                           : get_or_build_pipe(frag, xf_mode, bm);
        if (!pipe) return false;

        bool pipe_changed = (pipe != cur_pipe);
        if (pipe_changed) {
            vgxm_bind_pipeline(pipe);
            cur_pipe = pipe;
            cur_frag = &frag;
            last_pipe_key = pkey;
            fu_valid = false;
            // vgxm_bind_pipeline() restores hardware depth, depth-bias, and cull to pipeline defaults
            // (depth_test=true, depth_write=true, LEQUAL -> 0x17; dbias=0; cull=NONE).
            cur_zm = 0x17u;
            cur_dbias = 0;
            cur_cull_mode = (int)VGXM_CULL_NONE;
        }

        /* 16:9 UI clip: hardware tile-cull scissor + pixel-exact hardware stencil (zero shader discard!) */
        const bool pmini_inner_clip = !offscreen_pass && !g_direct_copy_target &&
                                      (tex_widescreen_bg_kind(st) == 1u);
        const int clip_2d = pmini_inner_clip ? 2 : (scissor_4_3 ? 1 : 0);
        if (clip_2d != cur_2d_clip) {
            if (clip_2d == 2) {
                // Keep Pokemon Mini cream artwork strictly inside the 16:9 blue border's inner hole [y=32..512]
                vgxm_set_scissor(117u, 32u, 726u, 480u);
            } else if (clip_2d == 1) {
                vgxm_set_scissor(117u, 0u, 726u, EFB_TEX_H);
            } else {
                const uint32_t pw = g_direct_copy_target ? g_direct_copy_w : EFB_TEX_W;
                const uint32_t ph = g_direct_copy_target ? g_direct_copy_h : EFB_TEX_H;
                vgxm_set_scissor(0u, 0u, pw, ph);
            }
            cur_2d_clip = clip_2d;
            vgxm_set_stencil_state(scissor_4_3 ? &kStencilClip43 : nullptr);
        } else if (pipe_changed && scissor_4_3) {
            vgxm_set_stencil_state(&kStencilClip43);
        }

        /* Dynamic depth & cull register writes (locally shadowed to skip cross-TU calls) */
        uint32_t zm = bp[0x40] & 0x1Fu;
        if (zm != cur_zm) {
            vgxm_set_depth_state((zm & 1u) != 0u, ((zm >> 4) & 1u) != 0u, kDepthFunc[(zm >> 1) & 7u]);
            cur_zm = zm;
        }
        // Pull coplanar 3D depth-tested, non-depth-writing shadow/ground decals cleanly in front
        // of sloped terrain across the full frustum to eliminate SGX543 24-bit Z-fighting flicker.
        const uint32_t af_cmp = (bp[0xF3] >> 16) & 0x3Fu; // f0 (bits 0..2) and f1 (bits 3..5); 7 = ALWAYS
        const bool is_alpha_tested = (af_cmp != 0x3Fu);
        const int want_dbias = (!offscreen_pass && !is_ui_proj(st.proj) &&
                                (zm & 1u) != 0u && ((zm >> 4) & 1u) == 0u &&
                                ((bm & 1u) != 0u || is_alpha_tested)) ? 1 : 0;
        if (want_dbias != cur_dbias) {
            vgxm_set_depth_bias(want_dbias ? -4 : 0, want_dbias ? -96 : 0);
            cur_dbias = want_dbias;
        }

        int want_cull = (prim == 0 && cull == 1u) ? (int)VGXM_CULL_CCW
                      : (prim == 0 && cull == 2u) ? (int)VGXM_CULL_CW
                                                  : (int)VGXM_CULL_NONE;
        if (want_cull != cur_cull_mode) {
            vgxm_set_cull((VgxmCullMode)want_cull);
            cur_cull_mode = want_cull;
        }

        /* Bind active textures (O(1) flat vector lookup + local bind shadow) */
        for (int u = 0; u < 4; u++) {
            uint8_t map = frag.slot_map[u];
            if (map == 0xFF) continue;
            uint32_t tid = st.tex_id[map];
            const VgxmTexture* bound = g_white_tex;
            bool sampler_mutated = false;
            if (tid != 0 && tid < g_textures.size()) {
                VgxmTexEntry& vt = g_textures[tid];
                VgxmTarget* fbo = vt.fbo_ring[vt.fbo_slot];
                if (fbo) {
                    bound = vgxm_target_texture(fbo);
                    uint32_t mode0 = bp[(map < 4 ? 0x80 : 0xA0) + (map & 3)];
                    uint8_t ws = (uint8_t)(mode0 & 3);
                    uint8_t wt = (uint8_t)((mode0 >> 2) & 3);
                    if (bound && (vt.fbo_wrap_s[vt.fbo_slot] != ws || vt.fbo_wrap_t[vt.fbo_slot] != wt)) {
                        vgxm_texture_set_sampler(const_cast<VgxmTexture*>(bound),
                                                 VGXM_FILTER_LINEAR, VGXM_FILTER_LINEAR,
                                                 kWrapMode[ws], kWrapMode[wt]);
                        vt.fbo_wrap_s[vt.fbo_slot] = ws;
                        vt.fbo_wrap_t[vt.fbo_slot] = wt;
                        sampler_mutated = true;
                    }
                } else if (vt.tex) {
                    uint32_t mode0 = bp[(map < 4 ? 0x80 : 0xA0) + (map & 3)];
                    uint8_t ws = (uint8_t)(mode0 & 3);
                    uint8_t wt = (uint8_t)((mode0 >> 2) & 3);
                    if (!vt.pow2 && (ws != 0u || wt != 0u)) {
                        static uint32_t s_np2_warn = 0;
                        if (s_np2_warn++ < 16u) {
                            fprintf(stderr, "[render_vitagxm] non-pow2 %ux%u wrap=(%u,%u) clamped\n",
                                    vt.w, vt.h, (unsigned)ws, (unsigned)wt);
                        }
                        ws = 0u;
                        wt = 0u;
                    }
                    if (vt.wrap_s != ws || vt.wrap_t != wt) {
                        vgxm_texture_set_sampler(vt.tex, VGXM_FILTER_LINEAR, VGXM_FILTER_LINEAR,
                                                 kWrapMode[ws], kWrapMode[wt]);
                        vt.wrap_s = ws;
                        vt.wrap_t = wt;
                        sampler_mutated = true;
                    }
                    bound = vt.tex;
                }
            }
            if (bound != cur_tex[u] || sampler_mutated) {
                vgxm_bind_texture((uint32_t)u, bound);
                if (sampler_mutated) {
                    sceGxmSetFragmentTexture(vgxm_raw_context(), (uint32_t)u, vgxm_texture_raw(bound));
                }
                cur_tex[u] = bound;
            }
        }

        write_vertex_uniforms(st, xf_mode, xf, b.light_sets.data(), b.light_sets.size(),
                              b.skin_mtxs.data(), b.skin_mtxs.size(), scene_ubo, full_width_16_9, offscreen_pass);

        /* Skip fragment uniform reserve+write when shader uses none or active TEV uniforms are identical */
        if (frag.has_any_fu) {
            uint32_t af = frag.u_alpharef.param ? (bp[0xF3] & 0xFFFFu) : 0u;
            bool fu_dirty = !fu_valid || last_fu_frag != &frag ||
                            (frag.u_alpharef.param && af != last_fu_af) ||
                            (frag.uses_reg_mask && memcmp(last_fu_reg, st.tev_reg, sizeof(last_fu_reg)) != 0) ||
                            (frag.uses_konst && (memcmp(last_fu_konst, st.tev_konst, sizeof(last_fu_konst)) != 0 ||
                                                 memcmp(last_fu_ksel, bp + 0xF6, sizeof(last_fu_ksel)) != 0));
            if (fu_dirty) {
                write_fragment_uniforms(frag, st);
                fu_valid = true;
                last_fu_frag = &frag;
                last_fu_af = af;
                if (frag.uses_reg_mask) memcpy(last_fu_reg, st.tev_reg, sizeof(last_fu_reg));
                if (frag.uses_konst) {
                    memcpy(last_fu_konst, st.tev_konst, sizeof(last_fu_konst));
                    memcpy(last_fu_ksel, bp + 0xF6, sizeof(last_fu_ksel));
                }
            }
        }
        return true;
    };

    const bool tex_copy_clears_efb = (last_tex_copy_idx >= 0 &&
                                      b.cmds[last_tex_copy_idx].copy.clear &&
                                      b.cmds[last_tex_copy_idx].copy.clear_color);
    for (size_t ci = 0; ci < b.cmds.size(); ci++) {
        const Cmd& c = b.cmds[ci];
        const bool offscreen_pass = (tex_copy_clears_efb && (int)ci < last_tex_copy_idx);
        if (c.type == CmdType::Draw) {
            if (c.static_mesh_id > 0) {
                const bool is_dyn_raw = (c.static_mesh_id == Cmd::kDynRawMeshId);
                const void* vptr = nullptr;
                const void* iptr = nullptr;
                const VgxmStaticMesh* sm_ptr = nullptr;
                if (is_dyn_raw) {
                    if (!trans_raw_verts || !trans_raw_indices || c.count == 0 ||
                        c.xf_state >= b.xf_states.size() ||
                        c.vfirst + c.vcount > nrv || c.first + c.count > nri) continue;
                    vptr = trans_raw_verts + c.vfirst;
                    iptr = trans_raw_indices + c.first;
                } else {
                    if (c.static_mesh_id >= g_static_meshes.size() ||
                        c.count == 0 || c.xf_state >= b.xf_states.size()) continue;
                    sm_ptr = &g_static_meshes[c.static_mesh_id];
                    if (!sm_ptr->vbo || !sm_ptr->ibo) continue;
                    vptr = vgxm_buffer_ptr(sm_ptr->vbo);
                    iptr = vgxm_buffer_ptr(sm_ptr->ibo);
                }
                const GpuXfState& xf_st = b.xf_states[c.xf_state];
                const bool full_w16_9 = !offscreen_pass &&
                                        (sm_ptr ? is_static_full_width_16_9(b.states[c.state], *sm_ptr, xf_st)
                                                : ((tex_widescreen_bg_kind(b.states[c.state]) == 2u ||
                                                    tex_widescreen_bg_kind(b.states[c.state]) == 3u ||
                                                    tex_widescreen_bg_kind(b.states[c.state]) == 6u ||
                                                    tex_widescreen_bg_kind(b.states[c.state]) == 7u) ||
                                                   (g_batch_ws_bg_kind == 2u && b.states[c.state].tex_id[0] == 0u &&
                                                    same_proj7(b.states[c.state].proj, g_batch_ws_bg_proj))));
                if (sm_ptr && is_static_aabb_outside_frustum(b.states[c.state], *sm_ptr, xf_st, full_w16_9, offscreen_pass)) {
                    continue;
                }
                const bool clip_4_3 = state_clip_4_3(b.states[c.state], true);
                const bool allow_aw_st = (g_pass_direct_bb && !any_dst_alpha_blend) ||
                                         (g_direct_copy_target != nullptr && !any_dst_alpha_blend_pre);
                const bool skip_at0 = state_skip_zero_at(b.states[c.state], allow_aw_st);
                const int want_cidx = (clip_4_3 ? 1 : 0) | (skip_at0 ? 2 : 0);
                VgxmTevFrag* fhint = (c.state == last_state && want_cidx == last_tev_clip && cur_frag)
                                   ? cur_frag
                                   : resolve_frag(b.states[c.state], clip_4_3, skip_at0);
                const int xf_mode = select_xf_mode(xf_st, fhint->uses_col1, fhint->used_uv_mask, b.light_sets.data(), b.light_sets.size());
                g_xf_mode_hits[xf_mode]++;
                const bool unclip_4_3 = !offscreen_pass && !full_w16_9 &&
                                        ((g_batch_nicecard_bg && sm_ptr && sm_ptr->nicecard_right_ext) ||
                                         (ci >= cursor_zclear_idx && ci < cursor_pass_end_idx) ||
                                         (cursor_near_edge && ci < cursor_zclear_idx && sm_ptr &&
                                          same_proj7(b.states[c.state].proj, cursor_proj) &&
                                          is_static_cursor_badge(b.states[c.state], *sm_ptr, xf_st, cursor_raw_nx, cursor_raw_ny)));
                const int fw_i = (full_w16_9 ? 1 : 0) | (offscreen_pass ? 2 : 0) | (unclip_4_3 ? 4 : 0);
                if (c.state != last_state || c.prim != last_prim || last_mode_xf != xf_mode || last_full_w16_9 != fw_i) {
                    if (!apply_state(b.states[c.state], c.prim, xf_mode, &xf_st, fhint, full_w16_9, unclip_4_3, offscreen_pass)) continue;
                    last_state = c.state;
                    last_prim = c.prim;
                    last_mode_xf = xf_mode;
                    last_xf_idx = c.xf_state;
                    last_full_w16_9 = fw_i;
                } else if (c.xf_state != last_xf_idx) {
                    write_vertex_uniforms(b.states[c.state], xf_mode, &xf_st,
                                          b.light_sets.data(), b.light_sets.size(),
                                          b.skin_mtxs.data(), b.skin_mtxs.size(), scene_ubo, full_w16_9, offscreen_pass);
                    last_xf_idx = c.xf_state;
                }
                vgxm_bind_vertex_stream(0u, vptr);
                vgxm_draw_indexed(VGXM_PRIM_TRIANGLES, VGXM_INDEX_U16, iptr, c.count);
                continue;
            }

            if (c.count == 0 || !trans_verts || c.first + c.count > ni) continue;
            g_xf_mode_hits[0]++;
            const bool full_w16_9 = !offscreen_pass && is_dynamic_full_width_16_9(b.states[c.state], b, c);
            const bool unclip_4_3 = !offscreen_pass && !full_w16_9 &&
                                    ((ci >= cursor_zclear_idx && ci < cursor_pass_end_idx) ||
                                     (cursor_near_edge && ci < cursor_zclear_idx &&
                                      same_proj7(b.states[c.state].proj, cursor_proj) &&
                                      is_dynamic_cursor_badge(b.states[c.state], b, c, cursor_raw_nx, cursor_raw_ny)));
            const int fw_i = (full_w16_9 ? 1 : 0) | (offscreen_pass ? 2 : 0) | (unclip_4_3 ? 4 : 0);
            if (c.state != last_state || c.prim != last_prim || last_mode_xf != 0 || last_full_w16_9 != fw_i) {
                if (!apply_state(b.states[c.state], c.prim, 0, nullptr, nullptr, full_w16_9, unclip_4_3, offscreen_pass)) continue;
                last_state = c.state;
                last_prim = c.prim;
                last_mode_xf = 0;
                last_xf_idx = ~0u;
                last_full_w16_9 = fw_i;
            }

            uint32_t vbase = flat_vbase ? 0u : c.vfirst;
            uint16_t* idst = (uint16_t*)vgxm_alloc_transient(c.count * sizeof(uint16_t), 16u);
            if (!idst) continue;
            const uint32_t* isrc = b.indices.data() + c.first;
            if (flat_vbase) {
                for (uint32_t k = 0; k < c.count; k++) idst[k] = (uint16_t)isrc[k];
            } else {
                for (uint32_t k = 0; k < c.count; k++) {
                    uint32_t idx = isrc[k];
                    uint32_t rel = (idx >= vbase && idx < nv) ? (idx - vbase) : 0u;
                    idst[k] = (uint16_t)(rel < 65535u ? rel : 0u);
                }
            }
            VgxmPrimitive prim = (c.prim == 0) ? VGXM_PRIM_TRIANGLES
                               : (c.prim == 1) ? VGXM_PRIM_LINES
                                               : VGXM_PRIM_POINTS;
            vgxm_bind_vertex_stream(0u, trans_verts + vbase);
            vgxm_draw_indexed(prim, VGXM_INDEX_U16, idst, c.count);
        } else if (c.type == CmdType::EfbCopy) {
            if (c.copy.to_xfb) {
                if (!presented) {
                    present_efb_to_screen(c.copy.src_x, c.copy.src_y, c.copy.src_w, c.copy.src_h);
                    presented = true;
                }
            } else if (g_direct_copy_target && (int)ci == last_tex_copy_idx) {
                if (g_efb_need_clear && !g_in_efb_pass) ensure_efb_pass();
                end_efb_pass();
                if (g_direct_copy_tex_id < g_textures.size()) {
                    g_textures[g_direct_copy_tex_id].fbo_slot = g_direct_copy_slot;
                }
                if (c.copy.writeback) {
                    copy_writeback_from_target(c.copy, g_direct_copy_target);
                }
                g_direct_copy_target = nullptr;
            } else {
                const bool crop_43_wb = c.copy.writeback && !(tex_copy_clears_efb && (int)ci == last_tex_copy_idx);
                VgxmTarget* wb_target = copy_efb_to_texture(c.copy, crop_43_wb);
                if (c.copy.writeback) {
                    copy_writeback_from_target(c.copy, wb_target);
                }
            }
            if (c.copy.clear && (c.copy.clear_color || c.copy.clear_z)) {
                uint32_t rgba = c.copy.clear_rgba;
                g_efb_pending_clear = {
                    c.copy.clear_color,
                    ((rgba >> 24) & 0xFF) / 255.0f,
                    ((rgba >> 16) & 0xFF) / 255.0f,
                    ((rgba >>  8) & 0xFF) / 255.0f,
                    ( rgba        & 0xFF) / 255.0f,
                    c.copy.clear_z,
                    (float)c.copy.clear_z_value / 16777215.0f,
                    c.copy.clear_z, 0
                };
                g_efb_need_clear = true;
            }
            if (split_direct_bb && (int)ci == last_tex_copy_idx) {
                g_pass_direct_bb = true;
                g_pass_eff_w = (float)pres_sw;
                g_pass_eff_h = (float)pres_sh;
            }
            reset_pass_cache();
        } else if (c.type == CmdType::Present) {
            if (!presented) {
                present_efb_to_screen(c.copy.src_x, c.copy.src_y, c.copy.src_w, c.copy.src_h);
                presented = true;
                reset_pass_cache();
            }
        }
    }

    if (!presented && !b.cmds.empty() && !b.no_present) {
        present_efb_to_screen(0, 0, g_last_disp_w, g_last_disp_h);
        presented = true;
    } else if (g_in_efb_pass) {
        end_efb_pass();
    }
    if (presented) g_present_seq++;

    free_dead_textures(b);
    free_dead_meshes(b);

    auto t_end = std::chrono::steady_clock::now();
    g_vita_rprof.vbuf_ms = std::chrono::duration<double, std::milli>(t_vbuf - t_start).count();
    g_vita_rprof.swap_ms = g_swap_ms_accum;
    g_vita_rprof.draw_ms = std::chrono::duration<double, std::milli>(t_end - t_vbuf).count() - g_swap_ms_accum;
}

void vita_show_fatal_error(const char* heading, const char* line1, const char* line2, const char* note) {
    if (vgxm_2d_init() != VGXM_OK) return;

    // Expand 4-bit M PLUS Rounded 1c Bold alpha atlas into a linear-filtered RGBA8 VitaGXM texture
    constexpr uint32_t AW = vita_ui_font::kAtlasW;
    constexpr uint32_t AH = vita_ui_font::kAtlasH;
    std::vector<uint32_t> atlas_rgba(AW * AH, 0u);
    for (uint32_t i = 0; i < (AW * AH) / 2u; ++i) {
        const uint8_t b = vita_ui_font::kAtlas4Bit[i];
        const uint32_t a0 = (uint32_t)(b & 0x0Fu) * 17u;
        const uint32_t a1 = (uint32_t)(b >> 4) * 17u;
        atlas_rgba[i * 2u + 0u] = (a0 << 24) | 0x00FFFFFFu;
        atlas_rgba[i * 2u + 1u] = (a1 << 24) | 0x00FFFFFFu;
    }
    VgxmTextureDesc td{};
    td.width        = AW;
    td.height       = AH;
    td.format       = VGXM_TEX_RGBA8;
    td.domain       = VGXM_MEM_CDRAM;
    td.swizzled     = true;
    td.min_filter   = VGXM_FILTER_LINEAR;
    td.mag_filter   = VGXM_FILTER_LINEAR;
    td.wrap_u       = VGXM_WRAP_CLAMP;
    td.wrap_v       = VGXM_WRAP_CLAMP;
    td.initial_data = atlas_rgba.data();
    VgxmTexture* font_tex = vgxm_texture_create(&td);

    auto draw_centered = [&](float y_base, float scale, uint32_t abgr, const char* text) {
        if (!text || !text[0]) return;
        if (!font_tex) {
            vgxm_2d_text(100.0f, y_base - 16.0f, 2.0f, abgr, text);
            return;
        }
        float tw = 0.0f;
        for (const unsigned char* p = (const unsigned char*)text; *p; ++p) {
            const uint32_t idx = (*p == 0x7Fu) ? 95u : ((*p >= 32u && *p <= 126u) ? (*p - 32u) : (uint32_t)('?' - 32));
            tw += (float)vita_ui_font::kGlyphs[idx].adv * scale;
        }
        float cx = (960.0f - tw) * 0.5f;
        const float inv_w = 1.0f / (float)AW;
        const float inv_h = 1.0f / (float)AH;
        for (const unsigned char* p = (const unsigned char*)text; *p; ++p) {
            const uint32_t idx = (*p == 0x7Fu) ? 95u : ((*p >= 32u && *p <= 126u) ? (*p - 32u) : (uint32_t)('?' - 32));
            const auto& g = vita_ui_font::kGlyphs[idx];
            if (g.w > 0u && g.h > 0u) {
                const float u0 = (float)g.x * inv_w;
                const float v0 = (float)g.y * inv_h;
                const float u1 = (float)(g.x + g.w) * inv_w;
                const float v1 = (float)(g.y + g.h) * inv_h;
                vgxm_2d_sprite(font_tex,
                               cx + (float)g.xoff * scale,
                               y_base + (float)g.yoff * scale,
                               (float)g.w * scale,
                               (float)g.h * scale,
                               u0, v0, u1, v1, abgr);
            }
            cx += (float)g.adv * scale;
        }
    };

    VgxmClear clr{};
    clr.clear_color = true;
    clr.r = 0.0f; clr.g = 0.0f; clr.b = 0.0f; clr.a = 1.0f;
    clr.clear_depth = false;
    clr.clear_stencil = false;
    SceCtrlData prev{};
    sceCtrlPeekBufferPositive(0, &prev, 1);
    for (int f = 0; f < 18000; f++) {
        SceCtrlData ctrl{};
        sceCtrlPeekBufferPositive(0, &ctrl, 1);
        const uint32_t pressed = ctrl.buttons & ~prev.buttons;
        prev = ctrl;
        if (f > 20 && (pressed & (SCE_CTRL_CROSS | SCE_CTRL_CIRCLE | SCE_CTRL_START))) break;
        if (vgxm_begin_frame() == VGXM_OK) {
            if (vgxm_begin_pass(nullptr, &clr) == VGXM_OK) {
                vgxm_2d_begin();
                draw_centered(175.0f, 1.25f, vgxm_rgba8(255, 218,  88, 255), "Pok\x7Fmon Channel Vita");
                draw_centered(224.0f, 1.00f, vgxm_rgba8(245, 248, 255, 255), heading);
                vgxm_2d_rect(310.0f, 246.0f, 340.0f, 2.0f, vgxm_rgba8(255, 218, 88, 95));
                draw_centered(294.0f, 0.85f, vgxm_rgba8(195, 204, 218, 255), line1);
                draw_centered(334.0f, 0.92f, vgxm_rgba8(125, 218, 255, 255), line2);
                if (note && note[0]) {
                    draw_centered(370.0f, 0.72f, vgxm_rgba8(135, 145, 162, 255), note);
                }
                draw_centered(448.0f, 0.80f, vgxm_rgba8(175, 184, 200, 255), "Press X, O, or START to exit");
                vgxm_2d_end();
                vgxm_end_pass();
            }
            vgxm_end_frame();
        }
        sceKernelDelayThread(16000);
    }
    if (font_tex) vgxm_texture_destroy(font_tex);
}

}  // namespace gx
