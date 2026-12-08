// src/q4lite/q4_model.cu - see q4_model.hpp
#include "q4_model.hpp"
#include "q4_tier.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace strata::q4lite {

namespace {
constexpr size_t kAlign = 256;
constexpr size_t kStage = 64ull << 20;
inline size_t align_up(size_t n, size_t a = kAlign) { return (n + a - 1) / a * a; }
std::string cuda_err(cudaError_t e, const std::string& what) { return what + ": " + cudaGetErrorString(e); }
}  // namespace

struct LoaderImpl {
    GpuModel& m;
    const Q4File& f;
    const LoadOptions& opt;
    std::string& err;
    bool dry = true;
    size_t cursor = 0;
    uint8_t* stage = nullptr;
    uint8_t* q4_tmp = nullptr;
    size_t max_q4_tmp = 0;
    uint64_t verify_fail = 0;

    LoaderImpl(GpuModel& mm, const Q4File& ff, const LoadOptions& o, std::string& e) : m(mm), f(ff), opt(o), err(e) {}

    size_t slot(size_t bytes) { const size_t at = cursor; cursor += align_up(bytes); return at; }
    const uint8_t* dev(size_t at) const { return dry ? nullptr : m.arena_ + at; }

    bool put_bytes(size_t at, const void* host, size_t n) {
        if (dry) return true;
        cudaError_t e = cudaMemcpy(m.arena_ + at, host, n, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D"); return false; }
        return true;
    }

    bool upload_raw(const TensorInfo& t, int section, size_t at) {
        if (dry) return true;
        const uint64_t base = f.section_offset(section) + t.off;
        for (uint64_t done = 0; done < t.bytes; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, t.bytes - done));
            if (!f.reader().read_at(base + done, stage, n, err)) return false;
            cudaError_t e = cudaMemcpy(m.arena_ + at + done, stage, n, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D"); return false; }
            if (opt.verify_upload) {
                std::vector<uint8_t> back(n);
                cudaMemcpy(back.data(), m.arena_ + at + done, n, cudaMemcpyDeviceToHost);
                if (std::memcmp(back.data(), stage, n) != 0) ++verify_fail;
            }
        }
        return true;
    }

    const TensorInfo* find(const std::string& name, int section = 1) {
        const TensorInfo* t = section == 1 ? f.man().find(name) : f.man().find2(name);
        if (!t) err = "the file has no tensor " + name;
        return t;
    }

    bool shape_is(const TensorInfo& t, std::initializer_list<int64_t> want) {
        bool ok = t.shape.size() == want.size();
        size_t i = 0;
        for (auto w : want) ok = ok && i < t.shape.size() && t.shape[i++] == w;
        if (!ok) {
            std::string a, b;
            for (auto d : t.shape) a += std::to_string(d) + " ";
            for (auto d : want) b += std::to_string(d) + " ";
            err = "tensor " + t.name + " has shape [ " + a + "], expected [ " + b + "]";
        }
        return ok;
    }

    // S_K matrix [rows, cols] (optionally transcoded in-place into planar Q4_g64 when q4_mask & grp_bit)
    bool mat(const std::string& name, int rows, int cols, DevMat& out, uint32_t grp_bit = 0) {
        const TensorInfo* t = find(name);
        if (!t || !shape_is(*t, {rows, cols})) return false;
        if (!ling32::fmt_is_sk(t->fmt)) { err = "tensor " + name + " is not an S_K matrix (" + t->fmt_str + ")"; return false; }
        if (cols % 256) { err = "tensor " + name + ": cols not a multiple of 256"; return false; }
        const int code = ling32::fmt_sk_code(t->fmt);
        if (t->bytes != static_cast<uint64_t>(rows) * (cols / 256) * sk_bytes(code)) { err = "tensor " + name + ": byte count"; return false; }
        const int qb = d_trunk_group_bits(grp_bit);
        if (qb == 8 && code == 8) {
            const size_t q_b = static_cast<size_t>(rows) * cols;
            const size_t e_b = static_cast<size_t>(rows) * (cols / 64) * 4;
            const size_t q_at = slot(q_b);
            const size_t e_at = slot(e_b);
            if (dry) {
                if (t->bytes > max_q4_tmp) max_q4_tmp = static_cast<size_t>(t->bytes);
            } else {
                const uint64_t base = f.section_offset(1) + t->off;
                for (uint64_t done = 0; done < t->bytes; done += kStage) {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, t->bytes - done));
                    if (!f.reader().read_at(base + done, stage, n, err)) return false;
                    cudaError_t ce = cudaMemcpy(q4_tmp + done, stage, n, cudaMemcpyHostToDevice);
                    if (ce != cudaSuccess) { err = cuda_err(ce, "cudaMemcpy H2D (q4_tmp)"); return false; }
                }
                int8_t* qp = reinterpret_cast<int8_t*>(m.arena_ + q_at);
                float* ep = reinterpret_cast<float*>(m.arena_ + e_at);
                ling32::gpu::repack_s8(q4_tmp, rows, cols, qp, ep, 0);
                out.qp = qp;
                out.ep = ep;
            }
            out.p = nullptr;
            out.q_lo = nullptr;
            out.q_hi = nullptr;
            out.q_sc = nullptr;
            out.q_bits = 0;
            out.code = code;
            out.rows = rows;
            out.cols = cols;
            m.trunk_bytes += q_b + e_b;
            return true;
        }
        const bool do_s6 = (qb == 5) || [] { const char* e = std::getenv("STRATA_Q4_TRUNK_S6"); return e && e[0] == '1'; }();
        if ((qb == 5 || qb == 6) && (code == 8 || (code == 6 && do_s6))) {
            const size_t q_lo_b = static_cast<size_t>(rows) * (cols / 2);
            const size_t q_hi_b = static_cast<size_t>(rows) * (cols / (qb == 5 ? 8 : 4));
            const size_t q_sc_b = static_cast<size_t>(rows) * (cols / 64) * 4;
            const size_t lo_at = slot(q_lo_b);
            const size_t hi_at = slot(q_hi_b);
            const size_t sc_at = slot(q_sc_b);
            if (dry) {
                if (t->bytes > max_q4_tmp) max_q4_tmp = static_cast<size_t>(t->bytes);
            } else {
                const uint64_t base = f.section_offset(1) + t->off;
                for (uint64_t done = 0; done < t->bytes; done += kStage) {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, t->bytes - done));
                    if (!f.reader().read_at(base + done, stage, n, err)) return false;
                    cudaError_t ce = cudaMemcpy(q4_tmp + done, stage, n, cudaMemcpyHostToDevice);
                    if (ce != cudaSuccess) { err = cuda_err(ce, "cudaMemcpy H2D (q4_tmp)"); return false; }
                }
                gpu::build_sk_q(q4_tmp, code, qb, rows, cols, m.arena_ + lo_at, m.arena_ + hi_at, reinterpret_cast<float*>(m.arena_ + sc_at), 0);
                out.q_lo = m.arena_ + lo_at;
                out.q_hi = m.arena_ + hi_at;
                out.q_sc = reinterpret_cast<const float*>(m.arena_ + sc_at);
            }
            out.p = nullptr;
            out.qp = nullptr;
            out.ep = nullptr;
            out.q_bits = qb;
            out.code = code;
            out.rows = rows;
            out.cols = cols;
            m.trunk_bytes += q_lo_b + q_hi_b + q_sc_b;
            return true;
        }
        const size_t at = slot(t->bytes);
        if (!upload_raw(*t, 1, at)) return false;
        out.p = dev(at);
        out.qp = nullptr;
        out.ep = nullptr;
        out.q_lo = nullptr;
        out.q_hi = nullptr;
        out.q_sc = nullptr;
        out.q_bits = 0;
        out.code = code;
        out.rows = rows;
        out.cols = cols;
        m.trunk_bytes += t->bytes;
        return true;
    }

    // float32 vector / matrix on the device (F32 as is; BF16 / F16 / S_K widened on the host).  shape (optional): checked when non-empty.
    bool f32(const std::string& name, int64_t numel, const float*& out) {
        const TensorInfo* t = find(name);
        if (!t) return false;
        if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
        const size_t at = slot(static_cast<size_t>(numel) * 4);
        if (!dry) {
            std::vector<float> v;
            if (!f.read_float(*t, 1, v, err) || !put_bytes(at, v.data(), v.size() * 4)) return false;
        }
        out = reinterpret_cast<const float*>(dev(at));
        m.trunk_bytes += static_cast<uint64_t>(numel) * 4;
        return true;
    }

    bool hc(const std::string& p, HcWeights& h, bool inject) {
        const Q4Cfg& c = m.cfg;
        const int hd = c.hcD();
        if (!f32(p + ".hc_norm.weight", hd, h.norm) || !mat(p + ".input_mix_weight_down.weight", c.hc_rank, hd, h.down, 1u) ||
            !mat(p + ".input_mix_weight_up.weight", hd, c.hc_rank, h.up, 1u))
            return false;
        if (inject && !mat(p + ".block_inject_weight.weight", c.hc, hd, h.inject, 1u)) return false;
        return true;
    }

    bool trunk() {
        const Q4Cfg& c = m.cfg;
        const int D = c.D;
        const std::string lm = "model.language_model.";
        const bool host_head = [] { const char* e = std::getenv("STRATA_Q4_HOST_HEAD"); return e && e[0] == '1'; }();
        if (host_head) {
            const TensorInfo* t = find("lm_head.weight");
            if (!t || !shape_is(*t, {c.V, D})) return false;
            if (!ling32::fmt_is_sk(t->fmt) || ling32::fmt_sk_code(t->fmt) != 8 || (D % 256) != 0) { err = "lm_head.weight is not S8_K"; return false; }
            if (t->bytes != static_cast<uint64_t>(c.V) * (D / 256) * sk_bytes(8)) { err = "tensor lm_head.weight: byte count"; return false; }
            if (!dry) {
                void* hp = nullptr;
                cudaError_t e = cudaHostAlloc(&hp, static_cast<size_t>(t->bytes), cudaHostAllocPortable | cudaHostAllocMapped);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaHostAlloc (lm_head)"); return false; }
                m.h_head_buf_ = static_cast<uint8_t*>(hp);
                if (!f.read_tensor(*t, 1, hp, err)) return false;
                void* dp = nullptr;
                e = cudaHostGetDevicePointer(&dp, hp, 0);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaHostGetDevicePointer (lm_head)"); return false; }
                m.h_head = m.h_head_buf_;
                m.head.p = static_cast<const uint8_t*>(dp);
            }
            m.head.code = 8; m.head.rows = c.V; m.head.cols = D;
        } else if (!mat("lm_head.weight", c.V, D, m.head)) {
            return false;
        }
        if (opt.embed_on_host) {
            const TensorInfo* t = find(lm + "embed_tokens.weight");
            if (!t) return false;
            if (!dry) {
                void* hp = nullptr;
                cudaError_t e = cudaMallocHost(&hp, static_cast<size_t>(t->bytes));
                if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (embed_tokens)"); return false; }
                m.h_embed_buf_ = static_cast<uint8_t*>(hp);
                if (!f.read_tensor(*t, 1, hp, err)) return false;
                m.h_embed = m.h_embed_buf_;
            }
            m.embed.code = 8; m.embed.rows = c.V; m.embed.cols = D;
        } else if (!mat(lm + "embed_tokens.weight", c.V, D, m.embed)) {
            return false;
        }
        if (m.embed.code != 8) { err = "embed_tokens is not S8_K"; return false; }
        if (!hc(lm + "hyper_connection_mixer", m.mixer, false)) return false;
        m.layers.assign(c.n_layers, Layer{});
        for (int il = 0; il < c.n_layers; ++il) {
            Layer& L = m.layers[il];
            const std::string p = lm + "layers." + std::to_string(il);
            L.is_full = c.is_full[il] != 0;
            if (!hc(p + ".attn_hyper_connection", L.hc_attn, true) || !hc(p + ".mlp_hyper_connection", L.hc_mlp, true)) return false;
            if (L.is_full) {
                AttnLayer& a = L.attn;
                const std::string pa = p + ".self_attn";
                if (!mat(pa + ".q_proj.weight", c.n_head * 2 * c.head_dim, D, a.q, 16u) || !mat(pa + ".k_proj.weight", c.kv_dim(), D, a.k, 16u) || !mat(pa + ".v_proj.weight", c.kv_dim(), D, a.v, 16u) ||
                    !mat(pa + ".o_proj.weight", D, c.q_dim(), a.o, 16u) || !f32(pa + ".q_norm.weight", c.head_dim, a.q_norm) || !f32(pa + ".k_norm.weight", c.head_dim, a.k_norm) ||
                    !mat(pa + ".indexer.index_qk_proj.weight", (c.ix_heads + c.ix_kv_heads) * c.ix_dim, D, a.ix_qk, 16u) ||
                    !f32(pa + ".indexer.q_layernorm.weight", c.ix_dim, a.ix_q_ln) || !f32(pa + ".indexer.k_layernorm.weight", c.ix_dim, a.ix_k_ln))
                    return false;
            } else {
                GdnLayer& g = L.gdn;
                const std::string pa = p + ".linear_attn";
                if (!mat(pa + ".in_proj_qkv.weight", c.conv_dim(), D, g.qkv, 8u) || !mat(pa + ".in_proj_z.weight", c.val_dim(), D, g.z, 8u) || !mat(pa + ".out_proj.weight", D, c.val_dim(), g.out, 8u) ||
                    !f32(pa + ".in_proj_a.weight", int64_t(c.gdn_vheads) * D, g.a) || !f32(pa + ".in_proj_b.weight", int64_t(c.gdn_vheads) * D, g.b) ||
                    !f32(pa + ".conv1d.weight", int64_t(c.conv_dim()) * c.conv_k, g.conv) || !f32(pa + ".A_log", c.gdn_vheads, g.A_log) ||
                    !f32(pa + ".dt_bias", c.gdn_vheads, g.dt_bias) || !f32(pa + ".norm.weight", c.gdn_vdim, g.norm))
                    return false;
            }
            MoeLayer& e = L.moe;
            const std::string pm = p + ".mlp";
            if (!f32(pm + ".gate.weight", int64_t(c.n_exp) * D, e.gate) || !mat(pm + ".shared_expert.gate_proj.weight", c.I_shared, D, e.sh_gate, 4u) ||
                !mat(pm + ".shared_expert.up_proj.weight", c.I_shared, D, e.sh_up, 4u) || !mat(pm + ".shared_expert.down_proj.weight", D, c.I_shared, e.sh_down, 4u) ||
                !f32(pm + ".shared_expert_gate.weight", D, e.sh_gate_w))
                return false;
            if (c.has_ple(il)) {
                PleLayer& pl = L.ple;
                const std::string pp = p + ".ple";
                pl.present = true;
                if (!f32(pp + ".conv1d.weight", int64_t(c.hcD()) * c.ple_conv_k, pl.conv) || !mat(pp + ".key_proj.weight", c.hcD(), c.ple_dim, pl.key, 2u) ||
                    !mat(pp + ".value_proj.weight", D, c.ple_dim, pl.value, 2u) || !f32(pp + ".norm_key.weight", c.hcD(), pl.norm_key) ||
                    !f32(pp + ".norm_query.weight", c.hcD(), pl.norm_query) || !f32(pp + ".norm_conv.weight", c.hcD(), pl.norm_conv))
                    return false;
            }
        }
        return true;
    }

    // Section 4 -> one device block (chunked reads through the staging buffer)
    bool experts() {
        const uint64_t total = f.section_bytes(4), base = f.section_offset(4);
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&m.sec4_), static_cast<size_t>(total));
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (experts, " + std::to_string(total >> 20) + " MiB)"); return false; }
        for (uint64_t done = 0; done < total; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, total - done));
            if (!f.reader().read_at(base + done, stage, n, err)) return false;
            e = cudaMemcpy(m.sec4_ + done, stage, n, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (experts)"); return false; }
        }
        m.d_sec4 = m.sec4_;
        m.expert_bytes = total;
        return true;
    }
};

std::unordered_set<const uint8_t*>& s8f_skip() { static std::unordered_set<const uint8_t*> s; return s; }

bool GpuModel::load(const Q4File& f, const LoadOptions& opt, std::string& err) {
    release();
    const auto t0 = std::chrono::steady_clock::now();
    cfg = f.cfg();
    if (cudaSetDevice(opt.device) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
    device_ = opt.device;
    LoaderImpl L(*this, f, opt, err);
    // pass 1: size
    L.dry = true;
    if (!L.trunk()) return false;
    arena_size_ = align_up(L.cursor);
    trunk_bytes = 0;
    layers.clear();
    size_t freeb = 0, totalb = 0;
    freeb = static_cast<size_t>(q4_free_device_bytes(device_, nullptr)); (void)totalb;
    const uint64_t need = arena_size_ + (opt.load_experts ? f.section_bytes(4) : 0) + opt.reserve_bytes;
    if (need > freeb) {
        err = "not enough device memory: need " + std::to_string(need >> 20) + " MiB (trunk " + std::to_string(arena_size_ >> 20) + " + experts " +
              std::to_string((opt.load_experts ? f.section_bytes(4) : 0) >> 20) + " + reserve), free " + std::to_string(freeb >> 20) + " MiB";
        return false;
    }
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&arena_), arena_size_);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (trunk arena)"); return false; }
    void* st = nullptr;
    e = cudaMallocHost(&st, kStage);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (stage)"); return false; }
    L.stage = static_cast<uint8_t*>(st);
    if (L.max_q4_tmp > 0) {
        e = cudaMalloc(reinterpret_cast<void**>(&L.q4_tmp), L.max_q4_tmp);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (q4_tmp)"); cudaFreeHost(st); return false; }
    }
    L.dry = false;
    L.cursor = 0;
    const bool tok = L.trunk();
    if (L.q4_tmp) { cudaFree(L.q4_tmp); L.q4_tmp = nullptr; }
    if (!tok) { cudaFreeHost(st); return false; }
    if (L.verify_fail) { err = std::to_string(L.verify_fail) + " tensor chunks differ after upload"; cudaFreeHost(st); return false; }

    if (opt.load_experts) {
        std::string d_err;
        if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; cudaFreeHost(st); return false; }
        if (!L.experts()) { cudaFreeHost(st); return false; }
        const size_t n = static_cast<size_t>(cfg.n_layers) * cfg.n_exp;
        experts.resize(n);
        std::vector<const uint8_t*> slabs(n);
        for (int il = 0; il < cfg.n_layers; ++il)
            for (int eid = 0; eid < cfg.n_exp; ++eid) {
                const auto& en = f.expert(il, eid);
                ExpertDesc d;
                d.off = en.body_offset;
                d.gu_code = en.gu_code_id;
                d.dn_code = en.dn_code_id;
                d.dn_off = static_cast<int>(en.dn_offset);
                d.body_bytes = static_cast<int>(en.body_bytes);
                const size_t k = static_cast<size_t>(il) * cfg.n_exp + eid;
                experts[k] = d;
                slabs[k] = sec4_ + d.off;
                min_code = std::min({min_code, d.gu_code, d.dn_code});
                has_code[d.gu_code & 15] = has_code[d.dn_code & 15] = true;
            }
        e = cudaMalloc(reinterpret_cast<void**>(&d_experts), n * sizeof(ExpertDesc));
        if (e == cudaSuccess) e = cudaMemcpy(d_experts, experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&slab_tab_), n * sizeof(void*));
        if (e == cudaSuccess) e = cudaMemcpy(slab_tab_, slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); cudaFreeHost(st); return false; }
        d_slab_ptrs = slab_tab_;
    }
    for (const Layer& Ly : layers)   // the S8_K matrices that never had a packed copy (build_packed_s8 skips them): the file-form decode GEMV is no better than Ling's generic one there (Ultra GDN in-projections: 0.975), so S8F leaves them alone
        for (const DevMat* dm : {&Ly.gdn.qkv, &Ly.gdn.z, &Ly.moe.sh_gate, &Ly.moe.sh_up}) if (dm->p) s8f_skip().insert(dm->p);
    cudaFreeHost(st);
    cudaDeviceSynchronize();
    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool GpuModel::build_packed_s8(uint64_t keep_free, std::string& err) {
    const char* pm = std::getenv("STRATA_Q4_PACK_MODE");
    const char* np = std::getenv("STRATA_Q4_NO_PACKED");
    const char* np2 = std::getenv("STRATA_Q4_NO_PACK");
    if ((np && np[0] == '1') || (np2 && np2[0] == '1') || (pm && pm[0] == '0')) return true;   // test switch: no packed copies (the file-form kernels run)
    const bool hc_only = pm && pm[0] == '1';
    std::vector<DevMat*> mats;
    auto add = [&](DevMat& m) { if (m.p && !m.qp && m.code == 8 && m.cols % 64 == 0) { mats.push_back(&m); } };
    if (hc_only) {
        add(mixer.down); add(mixer.up);
        for (Layer& L : layers) {
            add(L.hc_attn.down); add(L.hc_attn.up); add(L.hc_attn.inject);
            add(L.hc_mlp.down); add(L.hc_mlp.up); add(L.hc_mlp.inject);
        }
    } else {
        if (!h_head) add(head);
        add(mixer.down); add(mixer.up);
        for (Layer& L : layers) {
            add(L.hc_attn.down); add(L.hc_attn.up); add(L.hc_attn.inject);
            add(L.hc_mlp.down); add(L.hc_mlp.up); add(L.hc_mlp.inject);
            add(L.gdn.out);
            add(L.attn.q); add(L.attn.k); add(L.attn.v); add(L.attn.o); add(L.attn.ix_qk);
            add(L.moe.sh_down);
            add(L.ple.key); add(L.ple.value);
        }
    }
    uint64_t need = 0;
    for (DevMat* m : mats) need += static_cast<uint64_t>(m->rows) * m->cols + static_cast<uint64_t>(m->rows) * (m->cols / 64) * 4;
    size_t freeb = 0, totalb = 0;
    freeb = static_cast<size_t>(q4_free_device_bytes(device_, nullptr)); (void)totalb;
    if (need + keep_free > freeb) return true;   // not enough room: the plain S8_K GEMV stays
    for (DevMat* m : mats) {
        const size_t qb = static_cast<size_t>(m->rows) * m->cols, eb = static_cast<size_t>(m->rows) * (m->cols / 64) * 4;
        void* buf = nullptr;
        cudaError_t e = cudaMalloc(&buf, qb + eb);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (packed S8_K)"); return false; }
        packed_bufs_.push_back(buf);
        int8_t* q = static_cast<int8_t*>(buf);
        float* ep = reinterpret_cast<float*>(static_cast<uint8_t*>(buf) + qb);
        ling32::gpu::repack_s8(m->p, m->rows, m->cols, q, ep, 0);
        m->qp = q;
        m->ep = ep;
        packed_bytes += qb + eb;
    }
    cudaDeviceSynchronize();
    return true;
}

bool GpuModel::build_head_q4(std::string& err) {
    if (!d_head_q4_on() || head_q4_qs || !head.p || head.code != 8 || (head.cols & 255) != 0) return true;
    const size_t qb = static_cast<size_t>(head.rows) * static_cast<size_t>(head.cols / 2);
    const size_t sb = static_cast<size_t>(head.rows) * static_cast<size_t>(head.cols / 64) * 2;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&head_q4_qs), qb);
    if (e != cudaSuccess) { head_q4_qs = nullptr; err = cuda_err(e, "cudaMalloc (head_q4 qs)"); return false; }
    e = cudaMalloc(&head_q4_sc, sb);
    if (e != cudaSuccess) { cudaFree(head_q4_qs); head_q4_qs = nullptr; head_q4_sc = nullptr; err = cuda_err(e, "cudaMalloc (head_q4 sc)"); return false; }
    gpu::build_head_q4(head.p, head.rows, head.cols, head_q4_qs, head_q4_sc, 0);
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { cudaFree(head_q4_qs); cudaFree(head_q4_sc); head_q4_qs = nullptr; head_q4_sc = nullptr; err = cuda_err(e, "build_head_q4 sync"); return false; }
    head_q4_bytes = qb + sb;
    return true;
}

void GpuModel::release() {
    for (void* p : packed_bufs_) cudaFree(p);
    packed_bufs_.clear();
    packed_bytes = 0;
    if (head_q4_qs) cudaFree(head_q4_qs);
    if (head_q4_sc) cudaFree(head_q4_sc);
    head_q4_qs = nullptr;
    head_q4_sc = nullptr;
    head_q4_bytes = 0;
    if (arena_) cudaFree(arena_);
    if (sec4_) cudaFree(sec4_);
    if (d_experts) cudaFree(d_experts);
    if (slab_tab_) cudaFree(const_cast<uint8_t**>(slab_tab_));
    if (h_embed_buf_) cudaFreeHost(h_embed_buf_);
    if (h_head_buf_) cudaFreeHost(h_head_buf_);
    if (h_sec4_) cudaFreeHost(h_sec4_);
    h_sec4_ = nullptr;
    expert_vram_bytes = expert_host_bytes = 0;
    experts_vram = experts_host = 0;
    expert_in_vram.clear();
    arena_ = sec4_ = nullptr;
    d_experts = nullptr;
    slab_tab_ = nullptr;
    h_embed_buf_ = nullptr;
    h_head_buf_ = nullptr;
    h_embed = nullptr;
    h_head = nullptr;
    d_sec4 = nullptr;
    d_slab_ptrs = nullptr;
    layers.clear();
    experts.clear();
}

std::string GpuModel::report() const {
    char b[256];
    std::snprintf(b, sizeof b, "q4lite: trunk %.2f GiB, experts %.2f GiB, %zu layers, load %.1f s", trunk_bytes / 1073741824.0, expert_bytes / 1073741824.0, layers.size(), load_seconds);
    return b;
}

}  // namespace strata::q4lite
