# ==============================================================================
# ITCS 6145/8145 - Assignment 8: Parallel N-body Simulation
# Makefile for CUDA Implementations: v1 (naive), v2 (tiled), opt (competition)
# ==============================================================================

NVCC        ?= nvcc
CUDA_ARCH   ?= auto

ifeq ($(CUDA_ARCH),auto)
  ARCH_FLAGS := \
    -gencode arch=compute_60,code=sm_60 \
    -gencode arch=compute_70,code=sm_70 \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_80,code=compute_80
else
  ARCH_FLAGS := -arch=$(CUDA_ARCH)
endif

NVCC_FLAGS  := -O3 -std=c++17 $(ARCH_FLAGS) --use_fast_math -lineinfo -Xcompiler -Wall,-Wextra
OPT_COARSE  ?= 4

SRC_DIR     := src
TARGETS     := nbody-cuda-v1 nbody-cuda-v2 nbody-opt

# Output and benchmark sweep configuration
RESULTS_DIR   ?= results
SWEEP_IC      ?= IC_gen/galaxy-256k.dat
SWEEP_STEPS   ?= 200
SWEEP_FREQ    ?= 10
V1_BLOCKS     ?= 256
TILES         ?= 64 128 256 512
SAVE_V1_BLOCK ?= $(if $(filter 256,$(V1_BLOCKS)),256,$(firstword $(V1_BLOCKS)))
SAVE_TILE     ?= $(if $(filter 256,$(TILES)),256,$(firstword $(TILES)))

.PHONY: all sweep sweep-v1 sweep-v2 sweep-opt energy clean clean-results help

all: $(TARGETS)

nbody-cuda-v1: $(SRC_DIR)/nbody_cuda_v1.cu $(SRC_DIR)/common.cuh
	$(NVCC) $(NVCC_FLAGS) -I$(SRC_DIR) $< -o $@

nbody-cuda-v2: $(SRC_DIR)/nbody_cuda_v2.cu $(SRC_DIR)/common.cuh
	$(NVCC) $(NVCC_FLAGS) -I$(SRC_DIR) $< -o $@

nbody-opt: $(SRC_DIR)/nbody_cuda_opt.cu $(SRC_DIR)/common.cuh
	$(NVCC) $(NVCC_FLAGS) -DOPT_COARSE=$(OPT_COARSE) -I$(SRC_DIR) $< -o $@

eval-energy: $(SRC_DIR)/eval_energy.cu $(SRC_DIR)/common.cuh
	$(NVCC) $(NVCC_FLAGS) -I$(SRC_DIR) $< -o $@

sweep: sweep-v1 sweep-v2 sweep-opt
	@echo ""
	@echo "================================================================"
	@echo "  All sweep benchmarks complete. Logs and .nbod saved to $(RESULTS_DIR)/"
	@echo "================================================================"

sweep-v1: nbody-cuda-v1
	@mkdir -p $(RESULTS_DIR)
	@echo "================================================================"
	@echo "  Baseline Benchmark: nbody-cuda-v1 (BLOCK in {$(V1_BLOCKS)})"
	@echo "  IC=$(SWEEP_IC)  STEPS=$(SWEEP_STEPS)  SAVE_BLOCK=$(SAVE_V1_BLOCK) -> $(RESULTS_DIR)/v1-sim.nbod"
	@echo "================================================================"
	@for b in $(V1_BLOCKS); do \
		echo ""; \
		echo "--- Running nbody-cuda-v1 with BLOCK=$$b ---"; \
		if [ "$$b" = "$(SAVE_V1_BLOCK)" ]; then \
			out_args="--freq $(SWEEP_FREQ) --out $(RESULTS_DIR)/v1-sim.nbod"; \
		else \
			out_args="--no-out"; \
		fi; \
		./nbody-cuda-v1 --in $(SWEEP_IC) --steps $(SWEEP_STEPS) \
			--block $$b $$out_args --quiet > $(RESULTS_DIR)/sweep_v1_B$$b.log || exit 1; \
		cat $(RESULTS_DIR)/sweep_v1_B$$b.log; \
	done

sweep-v2: nbody-cuda-v2
	@mkdir -p $(RESULTS_DIR)
	@echo "================================================================"
	@echo "  Tile Size Sweep: nbody-cuda-v2 (T in {$(TILES)})"
	@echo "  IC=$(SWEEP_IC)  STEPS=$(SWEEP_STEPS)  SAVE_TILE=$(SAVE_TILE) -> $(RESULTS_DIR)/v2-sim.nbod"
	@echo "================================================================"
	@for t in $(TILES); do \
		echo ""; \
		echo "--- Running nbody-cuda-v2 with TILE=$$t ---"; \
		if [ "$$t" = "$(SAVE_TILE)" ]; then \
			out_args="--freq $(SWEEP_FREQ) --out $(RESULTS_DIR)/v2-sim.nbod"; \
		else \
			out_args="--no-out"; \
		fi; \
		./nbody-cuda-v2 --in $(SWEEP_IC) --steps $(SWEEP_STEPS) \
			--tile $$t $$out_args --quiet > $(RESULTS_DIR)/sweep_v2_T$$t.log || exit 1; \
		cat $(RESULTS_DIR)/sweep_v2_T$$t.log; \
	done

sweep-opt: nbody-opt
	@mkdir -p $(RESULTS_DIR)
	@echo "================================================================"
	@echo "  Tile Size Sweep: nbody-opt (T in {$(TILES)})"
	@echo "  IC=$(SWEEP_IC)  STEPS=$(SWEEP_STEPS)  SAVE_TILE=$(SAVE_TILE) -> $(RESULTS_DIR)/opt-sim.nbod"
	@echo "================================================================"
	@for t in 32 64 128 256 512; do \
		echo ""; \
		echo "--- Running nbody-opt with TILE=$$t ---"; \
		if [ "$$t" = "$(SAVE_TILE)" ]; then \
			out_args="--freq $(SWEEP_FREQ) --out $(RESULTS_DIR)/opt-sim.nbod"; \
		else \
			out_args="--no-out"; \
		fi; \
		./nbody-opt --in $(SWEEP_IC) --steps $(SWEEP_STEPS) \
			--tile $$t $$out_args --quiet > $(RESULTS_DIR)/sweep_opt_T$$t.log || exit 1; \
		cat $(RESULTS_DIR)/sweep_opt_T$$t.log; \
	done

clean:
	rm -f $(TARGETS) eval-energy *.o sim.nbod sim256.nbod

energy: eval-energy
	./eval-energy --ic $(SWEEP_IC) --csv $(RESULTS_DIR)/energy_timeseries.csv
	@if [ -x vis_tools/bin/python ]; then \
		vis_tools/bin/python vis_tools/plot_energy.py --from-csv --csv $(RESULTS_DIR)/energy_timeseries.csv --out $(RESULTS_DIR)/energy_timeseries.png; \
	else \
		echo "[INFO] vis_tools/bin/python not found on this host; pull $(RESULTS_DIR)/energy_timeseries.csv and run plot_energy.py --from-csv locally."; \
	fi

clean-results:
	rm -rf $(RESULTS_DIR)

help:
	@echo "Available build & benchmark targets:"
	@echo "  make all           - Build all three binaries: nbody-cuda-v1, nbody-cuda-v2, nbody-opt"
	@echo "  make nbody-cuda-v1 - Build naive baseline (v1)"
	@echo "  make nbody-cuda-v2 - Build tiled shared-memory kernel (v2)"
	@echo "  make nbody-opt     - Build competition optimized entry"
	@echo "  make sweep         - Run full comparison sweep (v1, v2, opt) -> $(RESULTS_DIR)/ (saves *-sim.nbod for one config each)"
	@echo "  make sweep-v1      - Run nbody-cuda-v1 baseline"
	@echo "  make sweep-v2      - Sweep nbody-cuda-v2 across T in {64, 128, 256, 512}"
	@echo "  make sweep-opt     - Sweep nbody-opt across T in {64, 128, 256, 512}"
	@echo "  make energy        - Evaluate exact KE/PE/E on GPU from saved .nbod files & plot"
	@echo "  make clean         - Remove binaries"
	@echo "  make clean-results - Remove $(RESULTS_DIR)/ directory"
	@echo ""
	@echo "Examples:"
	@echo "  make                                       # Multi-arch build (P100/V100/T4/A100 + PTX)"
	@echo "  make CUDA_ARCH=sm_80                       # Target specific SM (e.g., A100)"
	@echo "  make sweep                                 # Full v1 + v2 + opt comparison on galaxy-256k.dat"
	@echo "  make sweep SWEEP_STEPS=600                 # Run full comparison over 600 steps"
	@echo "  make sweep SWEEP_IC=IC_gen/galaxy-16k.dat  # Quick dev sweep on 16k dataset"
