#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <filesystem>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
// Fallback definitions for host compilation / linters when nvcc is unavailable
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
inline float3 make_float3(float x, float y, float z) { float3 r; r.x = x; r.y = y; r.z = z; return r; }
inline float4 make_float4(float x, float y, float z, float w) { float4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }
typedef int cudaError_t;
#define cudaSuccess 0
inline const char* cudaGetErrorString(cudaError_t) { return "CUDA stub"; }
#endif

// CUDA error check macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "[CUDA ERROR] at %s:%d code=%d (%s) \"%s\"\n", \
                    __FILE__, __LINE__, (int)err, cudaGetErrorString(err), #call); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

#define NBOD_MAGIC 0x4E424F4453494D00ULL // "NBODSIMU\0"

// Exact 72-byte packed header as defined in Assignment 8 Section 4.3 & 5.1
#pragma pack(push, 1)
struct NbodHeader {
    uint64_t magic;        // 0x4E424F4453494D00
    uint32_t version;      // 1
    uint32_t N;            // Number of particles
    double   G;            // Gravitational constant
    double   epsilon;      // Softening length
    double   dt;           // Integration timestep
    uint64_t reserved[4];  // Zero-padded
};
#pragma pack(pop)

static_assert(sizeof(NbodHeader) == 72, "NbodHeader size must be exactly 72 bytes");

// Simulation parameters and host arrays
struct Sim {
    int N;
    float G;
    float eps;
    float eps2;
    float dt;
    float half_dt;
    uint64_t step0;
    double t0;

    // Host-side float32 arrays (SoA layout, length N each)
    float *h_xf;
    float *h_yf;
    float *h_zf;
    float *h_vxf;
    float *h_vyf;
    float *h_vzf;
    float *h_mf;
};

// Simulation runtime configuration from command line
struct SimConfig {
    std::string ic_path = "IC_gen/galaxy-16k.dat";
    std::string out_path = "results/sim.nbod";
    int steps = 200;
    int out_freq = 10;
    double dt_override = -1.0;
    int block_size = 256;
    int tile_size = 256;
    bool quiet = false;
    bool no_output = false;
};

// Print usage helper
inline void print_usage(const char* prog_name) {
    printf("Usage: %s [options]\n", prog_name);
    printf("Options:\n");
    printf("  --in, --ic <path>     Path to initial condition file (default: IC_gen/galaxy-16k.dat)\n");
    printf("  --out, -o <path>      Path to output .nbod trajectory file (default: results/sim.nbod)\n");
    printf("  --no-out              Skip writing .nbod trajectory output (useful for sweeps/benchmarks)\n");
    printf("  --steps, -s <int>     Number of timesteps to simulate (default: 200)\n");
    printf("  --dt <float>          Override timestep dt from IC file\n");
    printf("  --freq, -f <int>      Trajectory output frequency in steps (default: 10)\n");
    printf("  --tile, -t <int>      Tile size for v2 (64, 128, 256, 512, default: 256)\n");
    printf("  --block, -b <int>     CUDA block size for v1 (default: 256)\n");
    printf("  --quiet, -q           Suppress per-step progress prints\n");
    printf("  --help, -h            Show this help message\n");
}

// Command-line parser
inline void parse_cli(int argc, char** argv, SimConfig& config) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--in" || arg == "--ic") {
            if (i + 1 < argc) config.ic_path = argv[++i];
        } else if (arg == "--out" || arg == "-o") {
            if (i + 1 < argc) config.out_path = argv[++i];
        } else if (arg == "--no-out") {
            config.no_output = true;
        } else if (arg == "--steps" || arg == "-s" || arg == "-n") {
            if (i + 1 < argc) config.steps = std::atoi(argv[++i]);
        } else if (arg == "--dt") {
            if (i + 1 < argc) config.dt_override = std::atof(argv[++i]);
        } else if (arg == "--freq" || arg == "-f") {
            if (i + 1 < argc) config.out_freq = std::atoi(argv[++i]);
        } else if (arg == "--tile" || arg == "-t") {
            if (i + 1 < argc) config.tile_size = std::atoi(argv[++i]);
        } else if (arg == "--block" || arg == "-b") {
            if (i + 1 < argc) config.block_size = std::atoi(argv[++i]);
        } else if (arg == "--quiet" || arg == "-q") {
            config.quiet = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (arg[0] != '-') {
            // Positional argument interpreted as IC path
            config.ic_path = arg;
        } else {
            fprintf(stderr, "[WARN] Unknown option '%s'\n", arg.c_str());
        }
    }
}

// Read IC data from binary file (matching Assignment 8 Section 4.3)
inline void read_ic(const char *path, Sim *s) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror(path);
        exit(EXIT_FAILURE);
    }

    NbodHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        fprintf(stderr, "Cannot read IC header from %s\n", path);
        fclose(fp);
        exit(EXIT_FAILURE);
    }

    if (hdr.magic != NBOD_MAGIC) {
        fprintf(stderr, "[WARN] Unexpected magic 0x%016llX\n", (unsigned long long)hdr.magic);
    }

    int N = (int)hdr.N;
    s->N = N;
    s->G = (float)hdr.G;
    s->eps = (float)hdr.epsilon;
    s->eps2 = (float)(hdr.epsilon * hdr.epsilon);
    s->dt = (float)hdr.dt;
    s->half_dt = 0.5f * s->dt;

    printf("[IC] Loaded %s\n", path);
    printf("     N=%d  G=%.4f  eps=%.4f  dt=%.4f\n", N, s->G, s->eps, s->dt);

    s->h_xf  = (float*)malloc(N * sizeof(float));
    s->h_yf  = (float*)malloc(N * sizeof(float));
    s->h_zf  = (float*)malloc(N * sizeof(float));
    s->h_vxf = (float*)malloc(N * sizeof(float));
    s->h_vyf = (float*)malloc(N * sizeof(float));
    s->h_vzf = (float*)malloc(N * sizeof(float));
    s->h_mf  = (float*)malloc(N * sizeof(float));

    if (!s->h_xf || !s->h_yf || !s->h_zf || !s->h_vxf || !s->h_vyf || !s->h_vzf || !s->h_mf) {
        fprintf(stderr, "[ERROR] Host memory allocation failed for N=%d\n", N);
        fclose(fp);
        exit(EXIT_FAILURE);
    }

    uint64_t step;
    double t0;
    if (fread(&step, sizeof(uint64_t), 1, fp) != 1 ||
        fread(&t0, sizeof(double), 1, fp) != 1) {
        fprintf(stderr, "[ERROR] Failed to read frame 0 header\n");
        fclose(fp);
        exit(EXIT_FAILURE);
    }
    s->step0 = step;
    s->t0 = t0;

    size_t r = 0;
    r += fread(s->h_xf,  sizeof(float), N, fp);
    r += fread(s->h_yf,  sizeof(float), N, fp);
    r += fread(s->h_zf,  sizeof(float), N, fp);
    r += fread(s->h_vxf, sizeof(float), N, fp);
    r += fread(s->h_vyf, sizeof(float), N, fp);
    r += fread(s->h_vzf, sizeof(float), N, fp);
    r += fread(s->h_mf,  sizeof(float), N, fp);
    fclose(fp);

    if (r != (size_t)7 * N) {
        fprintf(stderr, "[ERROR] Expected to read %zu particle floats, got %zu\n", (size_t)7 * N, r);
        exit(EXIT_FAILURE);
    }
}

// Free allocated host buffers in Sim
inline void free_sim(Sim *s) {
    if (s->h_xf)  { free(s->h_xf);  s->h_xf  = nullptr; }
    if (s->h_yf)  { free(s->h_yf);  s->h_yf  = nullptr; }
    if (s->h_zf)  { free(s->h_zf);  s->h_zf  = nullptr; }
    if (s->h_vxf) { free(s->h_vxf); s->h_vxf = nullptr; }
    if (s->h_vyf) { free(s->h_vyf); s->h_vyf = nullptr; }
    if (s->h_vzf) { free(s->h_vzf); s->h_vzf = nullptr; }
    if (s->h_mf)  { free(s->h_mf);  s->h_mf  = nullptr; }
}

// Trajectory output manager writing .nbod format (Section 5.1)
class TrajectoryWriter {
private:
    FILE *fp = nullptr;
    int N = 0;
    int frames_written = 0;

public:
    TrajectoryWriter() = default;
    ~TrajectoryWriter() { close(); }

    bool open(const char* path, const Sim* s) {
        std::filesystem::path p(path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        fp = fopen(path, "wb");
        if (!fp) {
            perror(path);
            return false;
        }
        N = s->N;
        frames_written = 0;

        NbodHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.magic = NBOD_MAGIC;
        hdr.version = 1;
        hdr.N = (uint32_t)s->N;
        hdr.G = (double)s->G;
        hdr.epsilon = (double)s->eps;
        hdr.dt = (double)s->dt;

        if (fwrite(&hdr, sizeof(hdr), 1, fp) != 1) {
            fprintf(stderr, "[ERROR] Failed to write trajectory header to %s\n", path);
            fclose(fp);
            fp = nullptr;
            return false;
        }
        return true;
    }

    bool write_frame(uint64_t step, double sim_time,
                     const float* x, const float* y, const float* z,
                     const float* vx, const float* vy, const float* vz) {
        if (!fp) return false;

        if (fwrite(&step, sizeof(uint64_t), 1, fp) != 1 ||
            fwrite(&sim_time, sizeof(double), 1, fp) != 1) {
            return false;
        }

        size_t w = 0;
        w += fwrite(x,  sizeof(float), N, fp);
        w += fwrite(y,  sizeof(float), N, fp);
        w += fwrite(z,  sizeof(float), N, fp);
        w += fwrite(vx, sizeof(float), N, fp);
        w += fwrite(vy, sizeof(float), N, fp);
        w += fwrite(vz, sizeof(float), N, fp);

        if (w != (size_t)6 * N) {
            fprintf(stderr, "[ERROR] Failed to write frame data at step %llu\n", (unsigned long long)step);
            return false;
        }
        frames_written++;
        return true;
    }

    void close() {
        if (fp) {
            fclose(fp);
            fp = nullptr;
        }
    }

    int get_frames_written() const { return frames_written; }
};

// Energy metrics structure
struct EnergyMetrics {
    double kinetic_energy;
    double potential_energy;
    double total_energy;
    double momentum_x;
    double momentum_y;
    double momentum_z;
    double momentum_mag;
};

// Leapfrog integration GPU kernels
#ifdef __CUDACC__

// Kick kernel (SoA layout): v += a * half_dt
__global__ void kick_kernel_soa(
    float* __restrict__ vx,
    float* __restrict__ vy,
    float* __restrict__ vz,
    const float* __restrict__ ax,
    const float* __restrict__ ay,
    const float* __restrict__ az,
    float half_dt,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        vx[i] += ax[i] * half_dt;
        vy[i] += ay[i] * half_dt;
        vz[i] += az[i] * half_dt;
    }
}

// Drift kernel (SoA layout): r += v * dt
__global__ void drift_kernel_soa(
    float* __restrict__ x,
    float* __restrict__ y,
    float* __restrict__ z,
    const float* __restrict__ vx,
    const float* __restrict__ vy,
    const float* __restrict__ vz,
    float dt,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
        z[i] += vz[i] * dt;
    }
}

// Kick kernel (AoS float4 layout): vel.xyz += acc.xyz * half_dt
__global__ void kick_kernel_aos(
    float4* __restrict__ vel,
    const float3* __restrict__ acc,
    float half_dt,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float4 v = vel[i];
        float3 a = acc[i];
        v.x += a.x * half_dt;
        v.y += a.y * half_dt;
        v.z += a.z * half_dt;
        vel[i] = v;
    }
}

// Drift kernel (AoS float4 layout): pos.xyz += vel.xyz * dt (mass pos.w unchanged)
__global__ void drift_kernel_aos(
    float4* __restrict__ pos_mass,
    const float4* __restrict__ vel,
    float dt,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float4 p = pos_mass[i];
        float4 v = vel[i];
        p.x += v.x * dt;
        p.y += v.y * dt;
        p.z += v.z * dt;
        pos_mass[i] = p;
    }
}

// Compute kinetic energy and linear momentum on GPU (SoA layout)
__global__ void compute_ke_momentum_soa(
    const float* __restrict__ m,
    const float* __restrict__ vx,
    const float* __restrict__ vy,
    const float* __restrict__ vz,
    double* __restrict__ out_ke,
    double* __restrict__ out_px,
    double* __restrict__ out_py,
    double* __restrict__ out_pz,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double ke_i = 0.0, px_i = 0.0, py_i = 0.0, pz_i = 0.0;
    if (i < N) {
        double mi = (double)m[i];
        double vxi = (double)vx[i], vyi = (double)vy[i], vzi = (double)vz[i];
        ke_i = 0.5 * mi * (vxi * vxi + vyi * vyi + vzi * vzi);
        px_i = mi * vxi;
        py_i = mi * vyi;
        pz_i = mi * vzi;
    }

    __shared__ double s_ke[256];
    __shared__ double s_px[256];
    __shared__ double s_py[256];
    __shared__ double s_pz[256];

    int tid = threadIdx.x;
    s_ke[tid] = ke_i;
    s_px[tid] = px_i;
    s_py[tid] = py_i;
    s_pz[tid] = pz_i;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_ke[tid] += s_ke[tid + s];
            s_px[tid] += s_px[tid + s];
            s_py[tid] += s_py[tid + s];
            s_pz[tid] += s_pz[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out_ke, s_ke[0]);
        atomicAdd(out_px, s_px[0]);
        atomicAdd(out_py, s_py[0]);
        atomicAdd(out_pz, s_pz[0]);
    }
}

// Compute potential energy on GPU (SoA layout)
// PE = -0.5 * G * sum_i sum_{j != i} (m_i * m_j / sqrt(r_ij^2 + eps^2))
__global__ void compute_pe_soa(
    const float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ z,
    const float* __restrict__ m,
    double* __restrict__ out_pe,
    int N, float G, float eps2)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double phi_i = 0.0;
    if (i < N) {
        float xi = x[i], yi = y[i], zi = z[i];
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            float dx = x[j] - xi;
            float dy = y[j] - yi;
            float dz = z[j] - zi;
            float dist2 = dx * dx + dy * dy + dz * dz + eps2;
            phi_i += (double)m[j] * (double)rsqrtf(dist2);
        }
        phi_i *= -0.5 * (double)G * (double)m[i];
    }

    __shared__ double s_pe[256];
    int tid = threadIdx.x;
    s_pe[tid] = phi_i;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_pe[tid] += s_pe[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(out_pe, s_pe[0]);
    }
}

// Compute kinetic energy and linear momentum on GPU (AoS float4 layout)
__global__ void compute_ke_momentum_aos(
    const float4* __restrict__ pos_mass,
    const float4* __restrict__ vel,
    double* __restrict__ out_ke,
    double* __restrict__ out_px,
    double* __restrict__ out_py,
    double* __restrict__ out_pz,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double ke_i = 0.0, px_i = 0.0, py_i = 0.0, pz_i = 0.0;
    if (i < N) {
        double mi = (double)pos_mass[i].w;
        double vxi = (double)vel[i].x, vyi = (double)vel[i].y, vzi = (double)vel[i].z;
        ke_i = 0.5 * mi * (vxi * vxi + vyi * vyi + vzi * vzi);
        px_i = mi * vxi;
        py_i = mi * vyi;
        pz_i = mi * vzi;
    }

    __shared__ double s_ke[256];
    __shared__ double s_px[256];
    __shared__ double s_py[256];
    __shared__ double s_pz[256];

    int tid = threadIdx.x;
    s_ke[tid] = ke_i;
    s_px[tid] = px_i;
    s_py[tid] = py_i;
    s_pz[tid] = pz_i;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_ke[tid] += s_ke[tid + s];
            s_px[tid] += s_px[tid + s];
            s_py[tid] += s_py[tid + s];
            s_pz[tid] += s_pz[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out_ke, s_ke[0]);
        atomicAdd(out_px, s_px[0]);
        atomicAdd(out_py, s_py[0]);
        atomicAdd(out_pz, s_pz[0]);
    }
}

// Compute potential energy on GPU (AoS tiled layout)
template <int TILE>
__global__ void compute_pe_tiled(
    const float4* __restrict__ pos_mass,
    double* __restrict__ out_pe,
    int N, float G, float eps2)
{
    __shared__ float4 tile[TILE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 pi = (i < N) ? pos_mass[i] : make_float4(0, 0, 0, 0);
    double phi_i = 0.0;

    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        int j = t * TILE + threadIdx.x;
        tile[threadIdx.x] = (j < N) ? pos_mass[j] : make_float4(0, 0, 0, 0);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            int global_k = t * TILE + k;
            if (global_k != i && global_k < N) {
                float dx = tile[k].x - pi.x;
                float dy = tile[k].y - pi.y;
                float dz = tile[k].z - pi.z;
                float dist2 = dx * dx + dy * dy + dz * dz + eps2;
                phi_i += (double)tile[k].w * (double)rsqrtf(dist2);
            }
        }
        __syncthreads();
    }

    double pe_val = 0.0;
    if (i < N) {
        pe_val = -0.5 * (double)G * (double)pi.w * phi_i;
    }

    __shared__ double s_pe[TILE];
    int tid = threadIdx.x;
    s_pe[tid] = pe_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_pe[tid] += s_pe[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(out_pe, s_pe[0]);
    }
}

#endif // __CUDACC__
