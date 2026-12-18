# Build on the Linux GPU node:
#   make                     # all binaries for the default arch
#   make GPU_ARCH=sm_86      # pick your GPU (nvidia-smi --query-gpu=compute_cap --format=csv)
#   make NCCL_HOME=/opt/nccl # if NCCL is not in the default search path
#   make clean

NVCC      ?= nvcc
GPU_ARCH  ?= sm_80
NCCL_HOME ?=

NVCCFLAGS := -O3 -std=c++17 -arch=$(GPU_ARCH) -lineinfo -Iinclude -Xcompiler -Wall,-pthread
LDFLAGS   :=
LDLIBS    := -lcublas -lcurand -lnccl -lpthread

ifneq ($(NCCL_HOME),)
  NVCCFLAGS += -I$(NCCL_HOME)/include
  LDFLAGS   += -L$(NCCL_HOME)/lib
endif

BUILD   := build
HEADERS := $(wildcard include/*.h include/*.cuh)

# Everything except main.cu: linked into the engine and the tests.
ENGINE_SRC := src/weights.cu src/model.cu src/kv_cache.cu src/distributed.cu \
              $(wildcard src/kernels/*.cu)
ENGINE_OBJ := $(patsubst %.cu,$(BUILD)/obj/%.o,$(ENGINE_SRC))

BINARIES := $(BUILD)/gpt2 $(BUILD)/test_kernels $(BUILD)/nccl_smoke

.PHONY: all clean test
all: $(BINARIES)

$(BUILD)/obj/%.o: %.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/gpt2: $(BUILD)/obj/src/main.o $(ENGINE_OBJ)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/test_kernels: $(BUILD)/obj/tests/test_kernels.o $(ENGINE_OBJ)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/nccl_smoke: $(BUILD)/obj/tests/nccl_smoke.o $(ENGINE_OBJ)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS) $(LDLIBS)

test: $(BUILD)/test_kernels
	./$(BUILD)/test_kernels

clean:
	rm -rf $(BUILD)
