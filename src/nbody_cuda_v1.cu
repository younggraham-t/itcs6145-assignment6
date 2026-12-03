#include "common.cuh"

// ============================================================================
// Listing 1: Skeleton: naïve force kernel from Assignment 8 Specification
// ============================================================================
__global__ void force_naive(
    const float * __restrict__ x,
    const float * __restrict__ y,
    const float * __restrict__ z,
    const float * __restrict__ m,
    float * __restrict__ fx,
    float * __restrict__ fy,
    float * __restrict__ fz,
    int N, float G, float eps2)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float xi = x[i], yi = y[i], zi = z[i];
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int j = 0; j < N; ++j) {
        float dx = x[j] - xi;
        float dy = y[j] - yi;
        float dz = z[j] - zi;
        float dist2 = dx * dx + dy * dy + dz * dz + eps2;
        float inv_dist3 = G * m[j] * rsqrtf(dist2 * dist2 * dist2);
        ax += dx * inv_dist3;
        ay += dy * inv_dist3;
        az += dz * inv_dist3;
    }
    fx[i] = ax; fy[i] = ay; fz[i] = az;
}

// Compute total energy and linear momentum on GPU
static EnergyMetrics compute_energy_momentum(
    const float* d_x, const float* d_y, const float* d_z, const float* d_m,
    const float* d_vx, const float* d_vy, const float* d_vz,
    double* d_ke, double* d_pe, double* d_px, double* d_py, double* d_pz,
    int N, float G, float eps2, int block_size)
{
    CUDA_CHECK(cudaMemset(d_ke, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_pe, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_px, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_py, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_pz, 0, sizeof(double)));

    dim3 block(256);
    dim3 grid((N + 256 - 1) / 256);

    compute_ke_momentum_soa<<<grid, block>>>(d_m, d_vx, d_vy, d_vz, d_ke, d_px, d_py, d_pz, N);
    CUDA_CHECK(cudaGetLastError());

    compute_pe_soa<<<grid, block>>>(d_x, d_y, d_z, d_m, d_pe, N, G, eps2);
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
    printf("  ITCS 6145/8145 Assignment 8 — Naive CUDA Baseline (v1)\n");
    printf("================================================================\n");

    Sim sim;
    read_ic(config.ic_path.c_str(), &sim);

    if (config.dt_override > 0.0) {
        sim.dt = (float)config.dt_override;
        sim.half_dt = 0.5f * sim.dt;
        printf("[CONFIG] Overriding dt = %.6f (half_dt = %.6f)\n", sim.dt, sim.half_dt);
    }

    int N = sim.N;
    size_t bytes = N * sizeof(float);

    // Device memory allocation
    float *d_x, *d_y, *d_z, *d_m;
    float *d_vx, *d_vy, *d_vz;
    float *d_ax, *d_ay, *d_az;
    double *d_ke, *d_pe, *d_px, *d_py, *d_pz;

    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_z, bytes));
    CUDA_CHECK(cudaMalloc(&d_m, bytes));

    CUDA_CHECK(cudaMalloc(&d_vx, bytes));
    CUDA_CHECK(cudaMalloc(&d_vy, bytes));
    CUDA_CHECK(cudaMalloc(&d_vz, bytes));

    CUDA_CHECK(cudaMalloc(&d_ax, bytes));
    CUDA_CHECK(cudaMalloc(&d_ay, bytes));
    CUDA_CHECK(cudaMalloc(&d_az, bytes));

    CUDA_CHECK(cudaMalloc(&d_ke, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pe, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_px, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_py, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pz, sizeof(double)));

    // Copy initial conditions to device
    CUDA_CHECK(cudaMemcpy(d_x, sim.h_xf, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, sim.h_yf, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, sim.h_zf, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_m, sim.h_mf, bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_vx, sim.h_vxf, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vy, sim.h_vyf, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vz, sim.h_vzf, bytes, cudaMemcpyHostToDevice));

    dim3 block(config.block_size);
    dim3 grid((N + config.block_size - 1) / config.block_size);

    printf("[CUDA] Grid: %d blocks, Block: %d threads\n", grid.x, block.x);
    printf("[CONFIG] Total steps: %d, Snapshot frequency: %d, Output: %s\n",
           config.steps, config.out_freq,
           config.no_output ? "(disabled)" : config.out_path.c_str());

    // Initialize Trajectory Writer
    TrajectoryWriter writer;
    if (!config.no_output && !writer.open(config.out_path.c_str(), &sim)) {
        fprintf(stderr, "[ERROR] Could not open %s for writing trajectory\n", config.out_path.c_str());
        exit(EXIT_FAILURE);
    }

    // Step 0: Compute initial forces/accelerations a^0
    force_naive<<<grid, block>>>(d_x, d_y, d_z, d_m, d_ax, d_ay, d_az, N, sim.G, sim.eps2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Initial energy and momentum
    EnergyMetrics em0 = compute_energy_momentum(d_x, d_y, d_z, d_m, d_vx, d_vy, d_vz,
                                                d_ke, d_pe, d_px, d_py, d_pz,
                                                N, sim.G, sim.eps2, config.block_size);
    printf("[INIT] E0 = %.6e (KE = %.6e, PE = %.6e)  |P0| = %.6e\n",
           em0.total_energy, em0.kinetic_energy, em0.potential_energy, em0.momentum_mag);

    // Write initial frame (step 0, t = 0)
    if (!config.no_output) {
        writer.write_frame(0, 0.0, sim.h_xf, sim.h_yf, sim.h_zf, sim.h_vxf, sim.h_vyf, sim.h_vzf);
    }

    // Leapfrog integration loop (Störmer-Verlet):
    // 1. Kick:  v^{n+1/2} = v^n + (dt/2) * a^n
    // 2. Drift: r^{n+1}   = r^n + dt * v^{n+1/2}
    // 3. Force: a^{n+1}   = force(r^{n+1})
    // 4. Kick:  v^{n+1}   = v^{n+1/2} + (dt/2) * a^{n+1}
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t_wall_start = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaEventRecord(ev_start));

    double io_time_ms = 0.0;

    for (int step = 0; step < config.steps; ++step) {
        // 1. Kick 1
        kick_kernel_soa<<<grid, block>>>(d_vx, d_vy, d_vz, d_ax, d_ay, d_az, sim.half_dt, N);

        // 2. Drift
        drift_kernel_soa<<<grid, block>>>(d_x, d_y, d_z, d_vx, d_vy, d_vz, sim.dt, N);

        // 3. Compute force at new positions
        force_naive<<<grid, block>>>(d_x, d_y, d_z, d_m, d_ax, d_ay, d_az, N, sim.G, sim.eps2);

        // 4. Kick 2
        kick_kernel_soa<<<grid, block>>>(d_vx, d_vy, d_vz, d_ax, d_ay, d_az, sim.half_dt, N);

        int current_step = step + 1;
        double current_time = current_step * (double)sim.dt;

        // Output trajectory snapshot every out_freq steps
        if (!config.no_output && (current_step % config.out_freq == 0)) {
            auto io_start = std::chrono::high_resolution_clock::now();

            CUDA_CHECK(cudaMemcpy(sim.h_xf,  d_x,  bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sim.h_yf,  d_y,  bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sim.h_zf,  d_z,  bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sim.h_vxf, d_vx, bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sim.h_vyf, d_vy, bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sim.h_vzf, d_vz, bytes, cudaMemcpyDeviceToHost));

            writer.write_frame((uint64_t)current_step, current_time,
                               sim.h_xf, sim.h_yf, sim.h_zf,
                               sim.h_vxf, sim.h_vyf, sim.h_vzf);

            auto io_end = std::chrono::high_resolution_clock::now();
            io_time_ms += std::chrono::duration<double, std::milli>(io_end - io_start).count();
        }

        if (!config.quiet && (current_step % config.out_freq == 0) &&
            (current_step % (config.out_freq * 5) == 0 || current_step == config.steps)) {
            EnergyMetrics em = compute_energy_momentum(d_x, d_y, d_z, d_m, d_vx, d_vy, d_vz,
                                                       d_ke, d_pe, d_px, d_py, d_pz,
                                                       N, sim.G, sim.eps2, config.block_size);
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
    EnergyMetrics em_final = compute_energy_momentum(d_x, d_y, d_z, d_m, d_vx, d_vy, d_vz,
                                                     d_ke, d_pe, d_px, d_py, d_pz,
                                                     N, sim.G, sim.eps2, config.block_size);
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
    printf("  Simulation Performance Summary — nbody-cuda-v1\n");
    printf("================================================================\n");
    printf("  Particles (N)             : %d\n", N);
    printf("  Timesteps                 : %d\n", config.steps);
    printf("  Block size                : %d\n", config.block_size);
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

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_m));
    CUDA_CHECK(cudaFree(d_vx));
    CUDA_CHECK(cudaFree(d_vy));
    CUDA_CHECK(cudaFree(d_vz));
    CUDA_CHECK(cudaFree(d_ax));
    CUDA_CHECK(cudaFree(d_ay));
    CUDA_CHECK(cudaFree(d_az));
    CUDA_CHECK(cudaFree(d_ke));
    CUDA_CHECK(cudaFree(d_pe));
    CUDA_CHECK(cudaFree(d_px));
    CUDA_CHECK(cudaFree(d_py));
    CUDA_CHECK(cudaFree(d_pz));

    writer.close();
    free_sim(&sim);

    return 0;
}
