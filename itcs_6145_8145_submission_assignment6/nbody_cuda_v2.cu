#include "common.cuh"

// ============================================================================
// Listing 2: Skeleton: tiled shared-memory kernel from Assignment 8 Specification
// ============================================================================
template <int TILE>
__global__ void force_tiled(
    const float4 * __restrict__ pos_mass,
    float3 * __restrict__ acc,
    int N, float G, float eps2)
{
    __shared__ float4 tile[TILE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 pi = (i < N) ? pos_mass[i] : make_float4(0, 0, 0, 0);
    float ax = 0.f, ay = 0.f, az = 0.f;

    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        int j = t * TILE + threadIdx.x;
        tile[threadIdx.x] = (j < N) ? pos_mass[j] : make_float4(0, 0, 0, 0);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            float dx = tile[k].x - pi.x;
            float dy = tile[k].y - pi.y;
            float dz = tile[k].z - pi.z;
            float dist2 = dx * dx + dy * dy + dz * dz + eps2;
            float inv_d3 = G * tile[k].w * rsqrtf(dist2) / dist2;
            ax += dx * inv_d3;
            ay += dy * inv_d3;
            az += dz * inv_d3;
        }
        __syncthreads();
    }
    if (i < N) acc[i] = make_float3(ax, ay, az);
}

// Template dispatchers enabling benchmarking T in {64, 128, 256, 512} without recompilation
template <int TILE>
static void launch_force_tiled_instance(const float4* pos_mass, float3* acc, int N, float G, float eps2) {
    dim3 block(TILE);
    dim3 grid((N + TILE - 1) / TILE);
    force_tiled<TILE><<<grid, block>>>(pos_mass, acc, N, G, eps2);
}

static void dispatch_force_tiled(int tile_size, const float4* pos_mass, float3* acc, int N, float G, float eps2) {
    switch (tile_size) {
        case 64:  launch_force_tiled_instance<64>(pos_mass, acc, N, G, eps2); break;
        case 128: launch_force_tiled_instance<128>(pos_mass, acc, N, G, eps2); break;
        case 256: launch_force_tiled_instance<256>(pos_mass, acc, N, G, eps2); break;
        case 512: launch_force_tiled_instance<512>(pos_mass, acc, N, G, eps2); break;
        default:
            fprintf(stderr, "[WARN] Tile size %d not in {64, 128, 256, 512}. Defaulting to 256.\n", tile_size);
            launch_force_tiled_instance<256>(pos_mass, acc, N, G, eps2);
            break;
    }
}

template <int TILE>
static void launch_pe_tiled_instance(const float4* pos_mass, double* pe_out, int N, float G, float eps2) {
    dim3 block(TILE);
    dim3 grid((N + TILE - 1) / TILE);
    compute_pe_tiled<TILE><<<grid, block>>>(pos_mass, pe_out, N, G, eps2);
}

static void dispatch_pe_tiled(int tile_size, const float4* pos_mass, double* pe_out, int N, float G, float eps2) {
    switch (tile_size) {
        case 64:  launch_pe_tiled_instance<64>(pos_mass, pe_out, N, G, eps2); break;
        case 128: launch_pe_tiled_instance<128>(pos_mass, pe_out, N, G, eps2); break;
        case 256: launch_pe_tiled_instance<256>(pos_mass, pe_out, N, G, eps2); break;
        case 512: launch_pe_tiled_instance<512>(pos_mass, pe_out, N, G, eps2); break;
        default:
            launch_pe_tiled_instance<256>(pos_mass, pe_out, N, G, eps2);
            break;
    }
}

static EnergyMetrics compute_energy_momentum_aos(
    const float4* d_pos_mass, const float4* d_vel,
    double* d_ke, double* d_pe, double* d_px, double* d_py, double* d_pz,
    int N, float G, float eps2, int tile_size)
{
    CUDA_CHECK(cudaMemset(d_ke, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_pe, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_px, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_py, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_pz, 0, sizeof(double)));

    dim3 block(256);
    dim3 grid((N + 256 - 1) / 256);

    compute_ke_momentum_aos<<<grid, block>>>(d_pos_mass, d_vel, d_ke, d_px, d_py, d_pz, N);
    CUDA_CHECK(cudaGetLastError());

    dispatch_pe_tiled(tile_size, d_pos_mass, d_pe, N, G, eps2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    EnergyMetrics em;
    CUDA_CHECK(cudaMemcpy(&em.kinetic_energy, d_ke, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&em.potential_energy, d_pe, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&em.momentum_x, d_px, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&em.momentum_y, d_py, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&em.momentum_z, d_pz, sizeof(double), cudaMemcpyDeviceToHost));

    em.total_energy = em.kinetic_energy + em.potential_energy;
    em.momentum_mag = std::sqrt(em.momentum_x * em.momentum_x +
                                em.momentum_y * em.momentum_y +
                                em.momentum_z * em.momentum_z);
    return em;
}

int main(int argc, char** argv) {
    SimConfig config;
    parse_cli(argc, argv, config);

    printf("================================================================\n");
    printf("  ITCS 6145/8145 Assignment 8 — Tiled Shared-Memory CUDA (v2)\n");
    printf("================================================================\n");

    Sim sim;
    read_ic(config.ic_path.c_str(), &sim);

    if (config.dt_override > 0.0) {
        sim.dt = (float)config.dt_override;
        sim.half_dt = 0.5f * sim.dt;
        printf("[CONFIG] Overriding dt = %.6f (half_dt = %.6f)\n", sim.dt, sim.half_dt);
    }

    int N = sim.N;

    // Pack host data into float4 AoS structs for coalesced 16-byte memory transactions
    std::vector<float4> h_pos_mass(N);
    std::vector<float4> h_vel(N);
    for (int i = 0; i < N; ++i) {
        h_pos_mass[i] = make_float4(sim.h_xf[i], sim.h_yf[i], sim.h_zf[i], sim.h_mf[i]);
        h_vel[i]      = make_float4(sim.h_vxf[i], sim.h_vyf[i], sim.h_vzf[i], 0.0f);
    }

    // Allocate device memory
    float4 *d_pos_mass, *d_vel;
    float3 *d_acc;
    double *d_ke, *d_pe, *d_px, *d_py, *d_pz;

    CUDA_CHECK(cudaMalloc(&d_pos_mass, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_vel, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_acc, N * sizeof(float3)));

    CUDA_CHECK(cudaMalloc(&d_ke, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pe, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_px, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_py, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pz, sizeof(double)));

    // Copy packed data to device
    CUDA_CHECK(cudaMemcpy(d_pos_mass, h_pos_mass.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vel, h_vel.data(), N * sizeof(float4), cudaMemcpyHostToDevice));

    printf("[CUDA] Tiled Kernel: Tile Size T = %d threads/block\n", config.tile_size);
    printf("       Shared Memory per block: %zu bytes\n", config.tile_size * sizeof(float4));
    printf("[CONFIG] Total steps: %d, Snapshot frequency: %d, Output: %s\n",
           config.steps, config.out_freq,
           config.no_output ? "(disabled)" : config.out_path.c_str());

    // Initialize Trajectory Writer
    TrajectoryWriter writer;
    if (!config.no_output && !writer.open(config.out_path.c_str(), &sim)) {
        fprintf(stderr, "[ERROR] Could not open %s for writing trajectory\n", config.out_path.c_str());
        exit(EXIT_FAILURE);
    }

    // Step 0: Initial force calculation
    dispatch_force_tiled(config.tile_size, d_pos_mass, d_acc, N, sim.G, sim.eps2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Initial energy and momentum
    EnergyMetrics em0 = compute_energy_momentum_aos(d_pos_mass, d_vel,
                                                    d_ke, d_pe, d_px, d_py, d_pz,
                                                    N, sim.G, sim.eps2, config.tile_size);
    printf("[INIT] E0 = %.6e (KE = %.6e, PE = %.6e)  |P0| = %.6e\n",
           em0.total_energy, em0.kinetic_energy, em0.potential_energy, em0.momentum_mag);

    // Write initial frame (step 0, t = 0)
    if (!config.no_output) {
        writer.write_frame(0, 0.0, sim.h_xf, sim.h_yf, sim.h_zf, sim.h_vxf, sim.h_vyf, sim.h_vzf);
    }

    // Leapfrog integration loop (Störmer-Verlet)
    dim3 block_int(256);
    dim3 grid_int((N + 256 - 1) / 256);

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t_wall_start = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaEventRecord(ev_start));

    double io_time_ms = 0.0;

    for (int step = 0; step < config.steps; ++step) {
        // 1. Kick 1: v += (dt/2) * a
        kick_kernel_aos<<<grid_int, block_int>>>(d_vel, d_acc, sim.half_dt, N);

        // 2. Drift: r += dt * v
        drift_kernel_aos<<<grid_int, block_int>>>(d_pos_mass, d_vel, sim.dt, N);

        // 3. Compute forces at new positions
        dispatch_force_tiled(config.tile_size, d_pos_mass, d_acc, N, sim.G, sim.eps2);

        // 4. Kick 2: v += (dt/2) * a
        kick_kernel_aos<<<grid_int, block_int>>>(d_vel, d_acc, sim.half_dt, N);

        int current_step = step + 1;
        double current_time = current_step * (double)sim.dt;

        // Output trajectory snapshot every out_freq steps
        if (!config.no_output && (current_step % config.out_freq == 0)) {
            auto io_start = std::chrono::high_resolution_clock::now();

            CUDA_CHECK(cudaMemcpy(h_pos_mass.data(), d_pos_mass, N * sizeof(float4), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_vel.data(), d_vel, N * sizeof(float4), cudaMemcpyDeviceToHost));

            // Unpack into SoA layout for standard .nbod writer
            for (int i = 0; i < N; ++i) {
                sim.h_xf[i]  = h_pos_mass[i].x;
                sim.h_yf[i]  = h_pos_mass[i].y;
                sim.h_zf[i]  = h_pos_mass[i].z;
                sim.h_vxf[i] = h_vel[i].x;
                sim.h_vyf[i] = h_vel[i].y;
                sim.h_vzf[i] = h_vel[i].z;
            }

            writer.write_frame((uint64_t)current_step, current_time,
                               sim.h_xf, sim.h_yf, sim.h_zf,
                               sim.h_vxf, sim.h_vyf, sim.h_vzf);

            auto io_end = std::chrono::high_resolution_clock::now();
            io_time_ms += std::chrono::duration<double, std::milli>(io_end - io_start).count();
        }

        if (!config.quiet && (current_step % config.out_freq == 0) &&
            (current_step % (config.out_freq * 5) == 0 || current_step == config.steps)) {
            EnergyMetrics em = compute_energy_momentum_aos(d_pos_mass, d_vel,
                                                           d_ke, d_pe, d_px, d_py, d_pz,
                                                           N, sim.G, sim.eps2, config.tile_size);
            double dE_rel = std::abs((em.total_energy - em0.total_energy) / em0.total_energy);
            printf("  [step %4d/%4d] t=%7.4f  E=%.6e  |dE/E0|=%.4f%%  |P|=%.4e\n",
                   current_step, config.steps, current_time, em.total_energy, dE_rel * 100.0, em.momentum_mag);
        }
    }

    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    auto t_wall_end = std::chrono::high_resolution_clock::now();

    float kernel_time_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_time_ms, ev_start, ev_stop));
    double wall_time_ms = std::chrono::duration<double, std::milli>(t_wall_end - t_wall_start).count();

    // Final energy and momentum check
    EnergyMetrics em_final = compute_energy_momentum_aos(d_pos_mass, d_vel,
                                                         d_ke, d_pe, d_px, d_py, d_pz,
                                                         N, sim.G, sim.eps2, config.tile_size);
    double rel_energy_drift = std::abs((em_final.total_energy - em0.total_energy) / em0.total_energy);
    double rel_momentum_drift = std::abs((em_final.momentum_mag - em0.momentum_mag) / (em0.momentum_mag > 1e-12 ? em0.momentum_mag : 1.0));

    // Performance metrics
    double avg_step_time_ms = kernel_time_ms / config.steps;
    double pairs_per_step = (double)N * (double)N;
    double total_interactions = pairs_per_step * config.steps;
    double interactions_per_sec = total_interactions / (kernel_time_ms / 1000.0);
    // 20 FLOPs per particle pair interaction (GPU Gems 3 standard convention)
    double gflops = (20.0 * pairs_per_step) / (avg_step_time_ms * 1e6);

    printf("\n================================================================\n");
    printf("  Simulation Performance Summary — nbody-cuda-v2 (TILE=%d)\n", config.tile_size);
    printf("================================================================\n");
    printf("  Particles (N)             : %d\n", N);
    printf("  Timesteps                 : %d\n", config.steps);
    printf("  Tile size (T)             : %d\n", config.tile_size);
    printf("  Total GPU time            : %.2f ms (%.3f s)\n", kernel_time_ms, kernel_time_ms / 1000.0);
    printf("  Total Wall-clock time     : %.2f ms (%.3f s)\n", wall_time_ms, wall_time_ms / 1000.0);
    printf("  I/O Snapshot time         : %.2f ms (%.3f s)\n", io_time_ms, io_time_ms / 1000.0);
    printf("  Avg time per step         : %.3f ms\n", avg_step_time_ms);
    printf("  Interaction Rate          : %.3f billion pairs/sec\n", interactions_per_sec / 1e9);
    printf("  Performance               : %.2f GFLOP/s\n", gflops);
    printf("----------------------------------------------------------------\n");
    printf("  Initial Energy (E0)       : %.8e\n", em0.total_energy);
    printf("  Final Energy (E_end)      : %.8e\n", em_final.total_energy);
    printf("  Relative Energy Error     : %.4f%% (%s <= 1.0%%)\n",
           rel_energy_drift * 100.0,
           (rel_energy_drift <= 0.01) ? "PASSED" : "FAILED");
    printf("  Relative Momentum Drift   : %.4e\n", rel_momentum_drift);
    printf("  Frames saved to file      : %d -> %s\n", writer.get_frames_written(),
           config.no_output ? "(disabled)" : config.out_path.c_str());
    printf("================================================================\n");

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    CUDA_CHECK(cudaFree(d_pos_mass));
    CUDA_CHECK(cudaFree(d_vel));
    CUDA_CHECK(cudaFree(d_acc));
    CUDA_CHECK(cudaFree(d_ke));
    CUDA_CHECK(cudaFree(d_pe));
    CUDA_CHECK(cudaFree(d_px));
    CUDA_CHECK(cudaFree(d_py));
    CUDA_CHECK(cudaFree(d_pz));

    writer.close();
    free_sim(&sim);

    return 0;
}
