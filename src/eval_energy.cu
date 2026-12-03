#include "common.cuh"

// ============================================================================
// eval_energy.cu — Fast GPU energy & momentum evaluator for saved .nbod files
// Reads particle masses from the IC .dat file and evaluates KE(t), PE(t),
// E(t), and |dE/E0| across all frames of one or more .nbod trajectories,
// writing results to a CSV for vis_tools/plot_energy.py --from-csv.
// ============================================================================

static void print_eval_usage(const char* prog) {
    printf("Usage: %s [--ic <path>] [--csv <path>] [--stride <int>] [<traj1.nbod> ...]\n", prog);
    printf("Defaults:\n");
    printf("  --ic     IC_gen/galaxy-256k.dat\n");
    printf("  --csv    results/energy_timeseries.csv\n");
    printf("  --stride 1 (evaluate every saved frame)\n");
    printf("  files    results/v1-sim.nbod results/v2-sim.nbod results/opt-sim.nbod (existing)\n");
}

static std::string base_name(const std::string& p) {
    size_t pos = p.find_last_of("/\\");
    return (pos == std::string::npos) ? p : p.substr(pos + 1);
}

int main(int argc, char** argv) {
    std::string ic_path = "IC_gen/galaxy-256k.dat";
    std::string csv_path = "results/energy_timeseries.csv";
    int stride = 1;
    std::vector<std::string> nbod_files;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--ic" || arg == "--in") && i + 1 < argc) {
            ic_path = argv[++i];
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--stride" && i + 1 < argc) {
            stride = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--help" || arg == "-h") {
            print_eval_usage(argv[0]);
            return 0;
        } else if (arg[0] != '-') {
            nbod_files.push_back(arg);
        }
    }

    if (nbod_files.empty()) {
        const char* defaults[] = {
            "results/v1-sim.nbod",
            "results/v2-sim.nbod",
            "results/opt-sim.nbod"
        };
        for (const char* cand : defaults) {
            if (std::filesystem::exists(cand)) {
                nbod_files.emplace_back(cand);
            }
        }
    }

    if (nbod_files.empty()) {
        fprintf(stderr, "[ERROR] No .nbod files specified or found in results/.\n");
        return EXIT_FAILURE;
    }

    Sim sim;
    read_ic(ic_path.c_str(), &sim);
    int N = sim.N;

    std::vector<float> buf(6 * (size_t)N);
    std::vector<float4> h_pos_mass(N);
    std::vector<float4> h_vel(N);

    float4 *d_pos_mass, *d_vel;
    double *d_ke, *d_pe, *d_px, *d_py, *d_pz;
    CUDA_CHECK(cudaMalloc(&d_pos_mass, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_vel, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_ke, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pe, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_px, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_py, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pz, sizeof(double)));

    std::filesystem::path cp(csv_path);
    if (cp.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(cp.parent_path(), ec);
    }
    FILE* csv_fp = fopen(csv_path.c_str(), "w");
    if (!csv_fp) {
        perror(csv_path.c_str());
        return EXIT_FAILURE;
    }
    fprintf(csv_fp, "file,step,t,ke,pe,total_e,rel_err_pct\n");

    const int TILE = 256;
    dim3 block_ke(256);
    dim3 grid_ke((N + 256 - 1) / 256);
    dim3 block_pe(TILE);
    dim3 grid_pe((N + TILE - 1) / TILE);

    auto t_all_start = std::chrono::high_resolution_clock::now();

    for (const std::string& path : nbod_files) {
        FILE* fp = fopen(path.c_str(), "rb");
        if (!fp) {
            perror(path.c_str());
            continue;
        }

        NbodHeader hdr;
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1) {
            fprintf(stderr, "[ERROR] Failed to read header from %s\n", path.c_str());
            fclose(fp);
            continue;
        }
        if ((int)hdr.N != N) {
            fprintf(stderr, "[ERROR] %s has N=%u, expected %d from %s\n",
                    path.c_str(), hdr.N, N, ic_path.c_str());
            fclose(fp);
            continue;
        }

        float G = (float)hdr.G;
        float eps2 = (float)(hdr.epsilon * hdr.epsilon);
        size_t frame_floats = 6 * (size_t)N;
        size_t frame_bytes = frame_floats * sizeof(float);

        // Compute total frames in file so final frame is always included
        fseeko(fp, 0, SEEK_END);
        off_t file_bytes = ftello(fp);
        fseeko(fp, sizeof(NbodHeader), SEEK_SET);
        long total_frames = (long)((file_bytes - (off_t)sizeof(NbodHeader)) / (off_t)(16 + frame_bytes));

        printf("\n[eval-gpu] %s (%ld frames, stride=%d)\n", path.c_str(), total_frames, stride);
        std::string fname = base_name(path);
        double e0 = 0.0;
        bool has_e0 = false;
        long evaluated = 0;

        for (long idx = 0; idx < total_frames; ++idx) {
            uint64_t step = 0;
            double sim_t = 0.0;
            if (fread(&step, sizeof(uint64_t), 1, fp) != 1 ||
                fread(&sim_t, sizeof(double), 1, fp) != 1) {
                break;
            }

            bool take = (idx % stride == 0) || (idx == total_frames - 1);
            if (!take) {
                fseeko(fp, (off_t)frame_bytes, SEEK_CUR);
                continue;
            }

            if (fread(buf.data(), sizeof(float), frame_floats, fp) != frame_floats) {
                break;
            }

            const float* x  = buf.data() + 0 * (size_t)N;
            const float* y  = buf.data() + 1 * (size_t)N;
            const float* z  = buf.data() + 2 * (size_t)N;
            const float* vx = buf.data() + 3 * (size_t)N;
            const float* vy = buf.data() + 4 * (size_t)N;
            const float* vz = buf.data() + 5 * (size_t)N;

            for (int i = 0; i < N; ++i) {
                h_pos_mass[i] = make_float4(x[i], y[i], z[i], sim.h_mf[i]);
                h_vel[i]      = make_float4(vx[i], vy[i], vz[i], 0.0f);
            }

            CUDA_CHECK(cudaMemcpy(d_pos_mass, h_pos_mass.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vel, h_vel.data(), N * sizeof(float4), cudaMemcpyHostToDevice));

            CUDA_CHECK(cudaMemsetAsync(d_ke, 0, sizeof(double)));
            CUDA_CHECK(cudaMemsetAsync(d_pe, 0, sizeof(double)));
            CUDA_CHECK(cudaMemsetAsync(d_px, 0, sizeof(double)));
            CUDA_CHECK(cudaMemsetAsync(d_py, 0, sizeof(double)));
            CUDA_CHECK(cudaMemsetAsync(d_pz, 0, sizeof(double)));

            compute_ke_momentum_aos<<<grid_ke, block_ke>>>(d_pos_mass, d_vel, d_ke, d_px, d_py, d_pz, N);
            compute_pe_tiled<TILE><<<grid_pe, block_pe>>>(d_pos_mass, d_pe, N, G, eps2);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            double ke = 0.0, pe = 0.0;
            CUDA_CHECK(cudaMemcpy(&ke, d_ke, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&pe, d_pe, sizeof(double), cudaMemcpyDeviceToHost));

            double tot = ke + pe;
            if (!has_e0) {
                e0 = tot;
                has_e0 = true;
            }
            double rel_err_pct = std::abs((tot - e0) / e0) * 100.0;

            fprintf(csv_fp, "%s,%llu,%.8f,%.10e,%.10e,%.10e,%.6f\n",
                    fname.c_str(), (unsigned long long)step, sim_t, ke, pe, tot, rel_err_pct);

            if (evaluated % 10 == 0 || idx == total_frames - 1) {
                printf("  step=%4llu  t=%6.3f  KE=% .6e  PE=% .6e  E=% .6e  |dE/E0|=%.4f%%\n",
                       (unsigned long long)step, sim_t, ke, pe, tot, rel_err_pct);
            }
            evaluated++;
        }
        fclose(fp);
    }

    fclose(csv_fp);
    auto t_all_end = std::chrono::high_resolution_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_all_end - t_all_start).count();
    printf("\nSaved CSV -> %s (elapsed %.2f s)\n", csv_path.c_str(), elapsed_s);

    CUDA_CHECK(cudaFree(d_pos_mass));
    CUDA_CHECK(cudaFree(d_vel));
    CUDA_CHECK(cudaFree(d_ke));
    CUDA_CHECK(cudaFree(d_pe));
    CUDA_CHECK(cudaFree(d_px));
    CUDA_CHECK(cudaFree(d_py));
    CUDA_CHECK(cudaFree(d_pz));
    free_sim(&sim);

    return 0;
}
