#include "common.cuh"

// ============================================================================
// ITCS 6145/8145 Assignment 8 — Mini-Competition: JetStream2 GPU Gauntlet
// Base implementation for nbody-opt incorporating optimizations:
//  - Launch bounds (__launch_bounds__) to control register pressure and occupancy
//  - Read-only cache / __ldg loads for texture/read-only cache throughput
//  - Fused multiply-add (fmaf) and fast reciprocal square root
//  - Loop unrolling
//  - Newton's 3rd Law Symmetry to halve total FLOPs 
//  - __shfl_xor_sync to decrease shared memory write back
// ============================================================================


//optimized kick kernel using SoA 
__global__ void kick_kernel_opt(
	float4* vel,
	const float* __restrict__ ax,
	const float* __restrict__ ay,
	const float* __restrict__ az,
	float half_dt, int N)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < N) {
		float4 v = vel[i];
		v.x += ax[i] * half_dt;
		v.y += ay[i] * half_dt;
		v.z += az[i] * half_dt;
		vel[i] = v;
	}

}



template <int TILE, int C>
__launch_bounds__(TILE, (1024 / TILE > 16) ? 16 : (1024 / TILE))
__global__ void force_opt(
    const float4* __restrict__ pos_mass,
    float* __restrict__ ax_out,
    float* __restrict__ ay_out,
    float* __restrict__ az_out,
    int N, float G, float eps2)
{
	constexpr int B = C * TILE;
    __shared__ float4 tile_pos[B];
    __shared__ float3 tile_acc[B];
    constexpr int WARPS = TILE / 32;
    __shared__ float warp_rx[WARPS][32];
    __shared__ float warp_ry[WARPS][32];
    __shared__ float warp_rz[WARPS][32];

	int tid = threadIdx.x;
	int warp_id = tid >> 5;
	int lane = tid & 31;
	int b = blockIdx.x;
    int num_tiles = (N + B - 1) / B;



    float4 pi[C]; 
	float ax[C], ay[C], az[C];
	#pragma unroll
    for (int c = 0; c < C; ++c) {
        int loc = c * TILE + tid;
        int i_c = b * B + loc;
		pi[c] = (i_c < N) ? __ldg(&pos_mass[i_c]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
		tile_pos[loc] = pi[c];
        tile_acc[loc] = make_float3(0.0f, 0.0f, 0.0f);
		ax[c] = ay[c] = az[c] = 0.0f;
    }

	// diagonal tile
	__syncthreads();

	#pragma unroll
	for (int c = 0; c < C; ++c) {
		int loc = c * TILE + tid;
		for (int k = loc + 1; k < B; ++k) {
			float4 pj = tile_pos[k];
			float dx = pj.x - pi[c].x;
			float dy = pj.y - pi[c].y;
			float dz = pj.z - pi[c].z;

			float dist2 = eps2;
			dist2 = fmaf(dx, dx, dist2);
			dist2 = fmaf(dy, dy, dist2);
			dist2 = fmaf(dz, dz, dist2);
			float inv_d3_no_m = G * (rsqrtf(dist2) / dist2);

			//forces for i
			float f_i = pj.w * inv_d3_no_m;
			ax[c] = fmaf(dx, f_i, ax[c]);
			ay[c] = fmaf(dy, f_i, ay[c]);
			az[c] = fmaf(dz, f_i, az[c]);
			
			//equal and opposite forces for j
			float f_j = -pi[c].w * inv_d3_no_m;
			atomicAdd(&tile_acc[k].x, dx * f_j);
			atomicAdd(&tile_acc[k].y, dy * f_j);
			atomicAdd(&tile_acc[k].z, dz * f_j);

		}

	}
	__syncthreads();
	
	
	#pragma unroll
	for (int c = 0; c < C; ++c) {
		int loc = c * TILE + tid;
		ax[c] += tile_acc[loc].x;
		ay[c] += tile_acc[loc].y;
		az[c] += tile_acc[loc].z;
	}
	
    __syncthreads();

	
	
    // 2) Off-diagonal tiles
    int max_d = (num_tiles - 1) / 2;
    if ((num_tiles & 1) == 0 && b < num_tiles / 2) {
        max_d += 1;
    }

    for (int d = 1; d <= max_d; ++d) {
		int col = b + d;
		if (col >= num_tiles) col -= num_tiles;
		#pragma unroll
		for (int c = 0; c < C; ++c) {
			int loc = c * TILE + tid;
			int j_c = col * B + loc;
			tile_pos[loc] = (j_c < N) ? __ldg(&pos_mass[j_c]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

		}
        __syncthreads();

		for (int s = 0; s < B; s+=32) {
			float rx = 0.0f, ry = 0.0f, rz = 0.0f;


			#pragma unroll 16
			for (int step = 0; step < 32; ++step) {
				int k = lane ^ step;
				float4 pj = tile_pos[s+k];
				float r_x = 0.0f, r_y = 0.0f, r_z = 0.0f;


				#pragma unroll
				for (int c = 0; c < C; ++c) {
					float dx = pj.x - pi[c].x;
					float dy = pj.y - pi[c].y;
					float dz = pj.z - pi[c].z;

					float dist2 = fmaf(dz, dz, fmaf(dy, dy, fmaf(dx, dx, eps2)));
					float inv_d3_no_m = G * (rsqrtf(dist2) / dist2);

					//forces for i
					float f_i = pj.w * inv_d3_no_m;
					ax[c] = fmaf(dx, f_i, ax[c]);
					ay[c] = fmaf(dy, f_i, ay[c]);
					az[c] = fmaf(dz, f_i, az[c]);

					//equal and opposite forces for j
					float f_j = -pi[c].w * inv_d3_no_m;
					r_x = fmaf(dx, f_j, r_x);
					r_y = fmaf(dy, f_j, r_y);
					r_z = fmaf(dz, f_j, r_z);
					
				}

				
				rx += __shfl_xor_sync(0xffffffff, r_x, step);
				ry += __shfl_xor_sync(0xffffffff, r_y, step);
				rz += __shfl_xor_sync(0xffffffff, r_z, step);
			}

			if constexpr (WARPS != 1) {
				warp_rx[warp_id][lane] = rx;
				warp_ry[warp_id][lane] = ry;
				warp_rz[warp_id][lane] = rz;
				__syncthreads();
				if (warp_id == 0) {
					float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f;
					#pragma unroll
					for (int w = 0; w < WARPS; ++w) {
						sum_x += warp_rx[w][lane];
					   sum_y += warp_ry[w][lane];
						sum_z += warp_rz[w][lane];
					}
					int j_sub = col * B + s + lane;
					if (j_sub < N) {
						atomicAdd(&ax_out[j_sub], sum_x);
						atomicAdd(&ay_out[j_sub], sum_y);
						atomicAdd(&az_out[j_sub], sum_z);
					}
				}
				__syncthreads(); 

			}
			else {
				int j_sub = col * B + s + lane;
				if (j_sub < N) {
					atomicAdd(&ax_out[j_sub], rx);
					atomicAdd(&ay_out[j_sub], ry);
					atomicAdd(&az_out[j_sub], rz);
				}
			}

		}

    }

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int i_c = b * B + c * TILE + tid;
        if (i_c < N) {
	   atomicAdd(&ax_out[i_c], ax[c]);
	   atomicAdd(&ay_out[i_c], ay[c]);
            atomicAdd(&az_out[i_c], az[c]);
        }
    }
}


template <int TILE, int C>
static void launch_force_opt_instance(const float4* pos_mass, float* ax, float* ay, float* az, int N, float G, float eps2) {
    dim3 block(TILE);
    dim3 grid((N + C * TILE - 1) / (C * TILE));
    force_opt<TILE, C><<<grid, block>>>(pos_mass, ax, ay, az, N, G, eps2);
}

#ifndef OPT_COARSE
#define OPT_COARSE 4
#endif

static void dispatch_force_opt(int tile_size, const float4* pos_mass, float* ax, float* ay, float* az, int N, float G, float eps2) {
    constexpr int C_TILE = (OPT_COARSE == 1 || OPT_COARSE == 2 || OPT_COARSE == 4) ? OPT_COARSE : 4;
    constexpr int C_512  = (C_TILE <= 2) ? C_TILE : 2;
    switch (tile_size) {
        case 32:  launch_force_opt_instance<32, C_TILE>(pos_mass, ax, ay, az, N, G, eps2); break;
        case 64:  launch_force_opt_instance<64, C_TILE>(pos_mass, ax, ay, az, N, G, eps2); break;
        case 128: launch_force_opt_instance<128, C_TILE>(pos_mass, ax, ay, az, N, G, eps2); break;
        case 256: launch_force_opt_instance<256, C_TILE>(pos_mass, ax, ay, az, N, G, eps2); break;
        case 512: launch_force_opt_instance<512, C_512>(pos_mass, ax, ay, az, N, G, eps2); break;
        default:
            launch_force_opt_instance<256, C_TILE>(pos_mass, ax, ay, az, N, G, eps2);
            break;
    }
}

template <int TILE>
static void launch_pe_tiled_opt(const float4* pos_mass, double* pe_out, int N, float G, float eps2) {
    dim3 block(TILE);
    dim3 grid((N + TILE - 1) / TILE);
    compute_pe_tiled<TILE><<<grid, block>>>(pos_mass, pe_out, N, G, eps2);
}

static void dispatch_pe_tiled_opt(int tile_size, const float4* pos_mass, double* pe_out, int N, float G, float eps2) {
    switch (tile_size) {
        case 64:  launch_pe_tiled_opt<64>(pos_mass, pe_out, N, G, eps2); break;
        case 128: launch_pe_tiled_opt<128>(pos_mass, pe_out, N, G, eps2); break;
        case 256: launch_pe_tiled_opt<256>(pos_mass, pe_out, N, G, eps2); break;
        case 512: launch_pe_tiled_opt<512>(pos_mass, pe_out, N, G, eps2); break;
        default:
            launch_pe_tiled_opt<256>(pos_mass, pe_out, N, G, eps2);
            break;
    }
}

static EnergyMetrics compute_energy_momentum_opt(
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

    dispatch_pe_tiled_opt(tile_size, d_pos_mass, d_pe, N, G, eps2);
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
    printf("  ITCS 6145/8145 Assignment 8 — Optimized CUDA Kernel (nbody-opt)\n");
    printf("================================================================\n");

    Sim sim;
    read_ic(config.ic_path.c_str(), &sim);

    if (config.dt_override > 0.0) {
        sim.dt = (float)config.dt_override;
        sim.half_dt = 0.5f * sim.dt;
    }

    int N = sim.N;

    std::vector<float4> h_pos_mass(N);
    std::vector<float4> h_vel(N);
    for (int i = 0; i < N; ++i) {
        h_pos_mass[i] = make_float4(sim.h_xf[i], sim.h_yf[i], sim.h_zf[i], sim.h_mf[i]);
        h_vel[i]      = make_float4(sim.h_vxf[i], sim.h_vyf[i], sim.h_vzf[i], 0.0f);
    }

    float4 *d_pos_mass, *d_vel;
    CUDA_CHECK(cudaMalloc(&d_pos_mass, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_vel, N * sizeof(float4)));
	
    float *d_ax, *d_ay, *d_az;
    double *d_ke, *d_pe, *d_px, *d_py, *d_pz;
    CUDA_CHECK(cudaMalloc(&d_ax, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ay, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_az, N * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_ke, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pe, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_px, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_py, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pz, sizeof(double)));
	
    CUDA_CHECK(cudaMemcpy(d_pos_mass, h_pos_mass.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vel, h_vel.data(), N * sizeof(float4), cudaMemcpyHostToDevice));

    TrajectoryWriter writer;
    if (!config.no_output && !writer.open(config.out_path.c_str(), &sim)) {
        fprintf(stderr, "[ERROR] Could not open %s\n", config.out_path.c_str());
        exit(EXIT_FAILURE);
    }

	//clear d_ax,a_ay,d_az to prevent accumulation from Newton's 3rd Law Symmetry
	CUDA_CHECK(cudaMemsetAsync(d_ax, 0, N * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_ay, 0, N * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_az, 0, N * sizeof(float)));
    dispatch_force_opt(config.tile_size, d_pos_mass, d_ax, d_ay, d_az, N, sim.G, sim.eps2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Initial energy and momentum
    EnergyMetrics em0 = compute_energy_momentum_opt(d_pos_mass, d_vel,
                                                    d_ke, d_pe, d_px, d_py, d_pz,
                                                    N, sim.G, sim.eps2, config.tile_size);
    printf("[INIT] E0 = %.6e (KE = %.6e, PE = %.6e)  |P0| = %.6e\n",
           em0.total_energy, em0.kinetic_energy, em0.potential_energy, em0.momentum_mag);

    if (!config.no_output) {
        writer.write_frame(0, 0.0, sim.h_xf, sim.h_yf, sim.h_zf, sim.h_vxf, sim.h_vyf, sim.h_vzf);
    }

    dim3 block_int(256);
    dim3 grid_int((N + 256 - 1) / 256);

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t_wall_start = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaEventRecord(ev_start));

    for (int step = 0; step < config.steps; ++step) {
        kick_kernel_opt<<<grid_int, block_int>>>(d_vel, d_ax, d_ay, d_az, sim.half_dt, N);
        drift_kernel_aos<<<grid_int, block_int>>>(d_pos_mass, d_vel, sim.dt, N);
		//clear d_ax,a_ay,d_az to prevent accumulation from Newton's 3rd Law Symmetry
		CUDA_CHECK(cudaMemsetAsync(d_ax, 0, N * sizeof(float)));
		CUDA_CHECK(cudaMemsetAsync(d_ay, 0, N * sizeof(float)));
		CUDA_CHECK(cudaMemsetAsync(d_az, 0, N * sizeof(float)));
        dispatch_force_opt(config.tile_size, d_pos_mass, d_ax, d_ay, d_az, N, sim.G, sim.eps2);
        kick_kernel_opt<<<grid_int, block_int>>>(d_vel, d_ax, d_ay, d_az, sim.half_dt, N);

        int current_step = step + 1;
        double current_time = current_step * (double)sim.dt;

        if (!config.no_output && (current_step % config.out_freq == 0)) {
            CUDA_CHECK(cudaMemcpy(h_pos_mass.data(), d_pos_mass, N * sizeof(float4), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_vel.data(), d_vel, N * sizeof(float4), cudaMemcpyDeviceToHost));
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
        }

        if (!config.quiet && (current_step % config.out_freq == 0) &&
            (current_step % (config.out_freq * 5) == 0 || current_step == config.steps)) {
            EnergyMetrics em = compute_energy_momentum_opt(d_pos_mass, d_vel,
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
    EnergyMetrics em_final = compute_energy_momentum_opt(d_pos_mass, d_vel,
                                                         d_ke, d_pe, d_px, d_py, d_pz,
                                                         N, sim.G, sim.eps2, config.tile_size);
    double rel_energy_drift = std::abs((em_final.total_energy - em0.total_energy) / em0.total_energy);
    double rel_momentum_drift = std::abs((em_final.momentum_mag - em0.momentum_mag) / (em0.momentum_mag > 1e-12 ? em0.momentum_mag : 1.0));

    double avg_step_time_ms = kernel_time_ms / config.steps;
    double pairs_per_step = (double)N * (double)N;
    double total_interactions = pairs_per_step * config.steps;
    double interactions_per_sec = total_interactions / (kernel_time_ms / 1000.0);
    double gflops = (20.0 * pairs_per_step) / (avg_step_time_ms * 1e6);

    printf("\n================================================================\n");
    printf("  Performance Summary — nbody-opt\n");
    printf("================================================================\n");
    printf("  Particles (N)             : %d\n", N);
    printf("  Timesteps                 : %d\n", config.steps);
    printf("  Tile size (T)             : %d\n", config.tile_size);
    printf("  Total GPU time            : %.2f ms (%.3f s)\n", kernel_time_ms, kernel_time_ms / 1000.0);
    printf("  Total Wall-clock time     : %.2f ms (%.3f s)\n", wall_time_ms, wall_time_ms / 1000.0);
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

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_pos_mass));
    CUDA_CHECK(cudaFree(d_vel));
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
