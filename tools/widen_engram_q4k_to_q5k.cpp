// SPDX-License-Identifier: MIT
//
// Standalone lossless 0-ULP widening of GGUF `per_layer_token_embd.weight` from Q4_K (type 12,
// 144 bytes / 256 values) to Q5_K (type 13, 176 bytes / 256 values with qh[32] = 0) so stock
// Basalt binaries (`src/models/deepseek41/engram_rows.hpp`) read the Engram table natively via O_DIRECT.
//
// Includes reference scalar Q4_K and Q5_K dequantizers (adapted from ggml, MIT) to verify bitwise
// 0-ULP float equality on sampled blocks of every streamed batch before atomic replacement.
//
// Build:
//   g++ -O3 -march=native -fopenmp -std=c++17 tools/widen_engram_q4k_to_q5k.cpp -o widen_engram_q4k_to_q5k

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <chrono>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

inline uint16_t read_u16(const uint8_t* p) {
    return (uint16_t)(p[0] | (uint16_t(p[1]) << 8));
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f = 0;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

inline void dequantize_q4_K(const uint8_t* block, float* out) {
    const float d = fp16_to_fp32(read_u16(block));
    const float mn = fp16_to_fp32(read_u16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* q = block + 16;
    float* y = out;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float)sc, m1 = mn * (float)m;
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float)sc, m2 = mn * (float)m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0x0F) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

inline void dequantize_q5_K(const uint8_t* block, float* out) {
    const float d = fp16_to_fp32(read_u16(block));
    const float mn = fp16_to_fp32(read_u16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qh = block + 16;
    const uint8_t* ql = block + 48;
    float* y = out;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float)sc, m1 = mn * (float)m;
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float)sc, m2 = mn * (float)m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = (uint8_t)(u1 << 2);
        u2 = (uint8_t)(u2 << 2);
    }
}

void die(const char* msg) {
    std::fprintf(stderr, "widen_engram_q4k_to_q5k error: %s\n", msg);
    std::exit(1);
}

void read_exact(int fd, uint8_t* buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t r = ::read(fd, buf + off, n - off);
        if (r <= 0) die("short read");
        off += (size_t)r;
    }
}

void write_exact(int fd, const uint8_t* buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t w = ::write(fd, buf + off, n - off);
        if (w <= 0) die("short write");
        off += (size_t)w;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s <engram-shard.gguf>\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    const std::string ok_path = path + ".q5k_widened_ok";
    const std::string tmp_path = path + ".q5k_tmp";

    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) die("cannot stat input file");

    int sfd = ::open(path.c_str(), O_RDONLY);
    if (sfd < 0) die("cannot open input file");

    uint8_t probe[4096];
    ssize_t pn = ::read(sfd, probe, sizeof(probe));
    if (pn < 192 || std::memcmp(probe, "GGUF", 4) != 0) die("not a GGUF file");

    const char* target = "per_layer_token_embd.weight";
    const size_t tlen = std::strlen(target);
    ssize_t name_pos = -1;
    for (ssize_t i = 24; i + (ssize_t)tlen + 32 <= pn; ++i) {
        uint64_t slen = 0;
        std::memcpy(&slen, probe + i - 8, 8);
        if (slen == tlen && std::memcmp(probe + i, target, tlen) == 0) {
            name_pos = i;
            break;
        }
    }
    if (name_pos < 0) die("per_layer_token_embd.weight not found in GGUF header");

    size_t off = (size_t)name_pos + tlen;
    uint32_t nd = 0;
    std::memcpy(&nd, probe + off, 4);
    if (nd != 2) die("expected 2D per_layer_token_embd.weight");
    uint64_t d0 = 0, d1 = 0;
    std::memcpy(&d0, probe + off + 4, 8);
    std::memcpy(&d1, probe + off + 12, 8);
    if (d0 != 256) die("expected dim0 == 256");

    const size_t tt_pos = off + 20;
    uint32_t tt = 0;
    uint64_t rel_off = 0;
    std::memcpy(&tt, probe + tt_pos, 4);
    std::memcpy(&rel_off, probe + tt_pos + 4, 8);
    if (rel_off != 0) die("expected single-tensor shard with rel_off == 0");

    const size_t hdr_end = tt_pos + 12;
    const size_t data_offset = (hdr_end + 31u) & ~size_t(31u);
    const uint64_t n_rows = d1;

    if (tt == 13 && (uint64_t)st.st_size == data_offset + n_rows * 176ULL) {
        std::printf("[widen] %s is already Q5_K (%llu rows, %.2f GiB)\n",
                    path.c_str(), (unsigned long long)n_rows, (double)st.st_size / (1024.0 * 1024.0 * 1024.0));
        ::close(sfd);
        FILE* okf = std::fopen(ok_path.c_str(), "wb");
        if (okf) { std::fprintf(okf, "OK\n"); std::fclose(okf); }
        return 0;
    }
    if (tt != 12) die("expected tensor_type == 12 (Q4_K)");
    if ((uint64_t)st.st_size != data_offset + n_rows * 144ULL) die("unexpected Q4_K file size");

    std::printf("[widen] Losslessly widening %s: Q4_K -> Q5_K (qh=0), rows=%llu, data_offset=%zu (%.2f -> %.2f GiB)\n",
                path.c_str(), (unsigned long long)n_rows, data_offset,
                (double)st.st_size / (1024.0 * 1024.0 * 1024.0),
                (double)(data_offset + n_rows * 176ULL) / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

    if (::lseek(sfd, 0, SEEK_SET) != 0) die("lseek failed");
    std::vector<uint8_t> hdr(data_offset);
    read_exact(sfd, hdr.data(), data_offset);
    const uint32_t new_tt = 13;  // GGML_TYPE_Q5_K
    std::memcpy(hdr.data() + tt_pos, &new_tt, 4);

    int dfd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);
    if (dfd < 0) die("cannot create temporary output file");
    write_exact(dfd, hdr.data(), data_offset);

    constexpr uint64_t BATCH = 262144;  // 36 MiB in -> 44 MiB out
    std::vector<uint8_t> ibuf(BATCH * 144ULL);
    std::vector<uint8_t> obuf(BATCH * 176ULL);

    uint64_t done = 0;
    uint64_t verified_blocks = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (done < n_rows) {
        const uint64_t cur = (n_rows - done < BATCH) ? (n_rows - done) : BATCH;
        read_exact(sfd, ibuf.data(), cur * 144ULL);

#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (uint64_t i = 0; i < cur; ++i) {
            const uint8_t* s = ibuf.data() + i * 144ULL;
            uint8_t* d = obuf.data() + i * 176ULL;
            std::memcpy(d, s, 16);
            std::memset(d + 16, 0, 32);
            std::memcpy(d + 48, s + 16, 128);
        }

        for (uint64_t k = 0; k < 4 && k < cur; ++k) {
            const uint64_t idx = (k * (cur / 4 + 1)) % cur;
            float f4[256], f5[256];
            dequantize_q4_K(ibuf.data() + idx * 144ULL, f4);
            dequantize_q5_K(obuf.data() + idx * 176ULL, f5);
            if (std::memcmp(f4, f5, sizeof(f4)) != 0) die("0-ULP float parity check failed!");
            ++verified_blocks;
        }

        write_exact(dfd, obuf.data(), cur * 176ULL);
        done += cur;
        if ((done / BATCH) % 128 == 0 || done == n_rows) {
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[widen] %llu / %llu rows (%.1f%%) in %.1fs (verified %llu blocks 0-ULP exact)\n",
                        (unsigned long long)done, (unsigned long long)n_rows,
                        100.0 * (double)done / (double)n_rows, dt,
                        (unsigned long long)verified_blocks);
            std::fflush(stdout);
        }
    }

    if (::fsync(dfd) != 0) die("fsync failed");
    ::close(dfd);
    ::close(sfd);

    struct stat dst_st{};
    if (::stat(tmp_path.c_str(), &dst_st) != 0 || (uint64_t)dst_st.st_size != data_offset + n_rows * 176ULL) {
        die("output size mismatch before rename");
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) die("atomic rename failed");

    FILE* okf = std::fopen(ok_path.c_str(), "wb");
    if (okf) { std::fprintf(okf, "OK\n"); std::fclose(okf); }
    std::printf("[widen] DONE %s (%.2f GiB, %llu blocks verified 0-ULP bitwise exact)\n",
                path.c_str(), (double)dst_st.st_size / (1024.0 * 1024.0 * 1024.0),
                (unsigned long long)verified_blocks);
    return 0;
}
