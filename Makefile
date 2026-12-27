BLOOD := .tools/blood-0.0.25/blood
MODEL ?= $(HOME)/.cache/huggingface/hub/models--TensorFold--Qwen4-35B-A3B-TFQ-Ultra-4.50bpw/snapshots/ecc9af014a43f7fe9d2774f008dae816544dfce4
CORE := src/graph.blood src/embedding.blood src/policy.blood src/state.blood
BF := build/bin/bloodflow-server
REF := build/bin/tensorfold-native

.PHONY: all bootstrap test check server reference serve data bench paired
all: check server
bootstrap: $(BLOOD)
$(BLOOD):
	tools/bootstrap.sh

build/bin/lookup.metallib: native/lookup.metal
	mkdir -p build/bin
	xcrun metal -fno-fast-math -c $< -o build/lookup.air
	xcrun metallib build/lookup.air -o $@

build/bin/bloodflow: package.blood $(wildcard src/*.blood) native/metal.m $(BLOOD) build/bin/lookup.metallib
	$(BLOOD) build --release -o $@

build/libbloodflow.a: $(CORE) tools/library.sh $(BLOOD)
	tools/library.sh $(CORE)

build/.assets: tools/assets.sh
	tools/assets.sh
	touch $@

$(REF): tools/native.sh build/.assets
	tools/native.sh reference
	cp build/reference/zig-out/native/bin/tensorfold-native $@

$(BF): tools/native.sh build/libbloodflow.a native/forward.zig $(wildcard patches/*.patch) build/.assets
	tools/native.sh bloodflow
	cp build/bloodflow/zig-out/native/bin/tensorfold-native $@

server: $(BF)
reference: $(REF)
check: build/bin/bloodflow
	$< check "$(MODEL)"

test: build/bin/bloodflow build/libbloodflow.a
	$(BLOOD) check
	$(BLOOD) lint
	$(BLOOD) test
	python3 -m unittest discover -s bench

serve: check server
	TF_WO_SPLIT=1 TF_QWEN4_EXPERT_BLOCKS=1 TF_QWEN4_WIDE_PROMPT=1 $(BF) serve "$(MODEL)" --host 127.0.0.1 --name bloodflow --context 8192 --parallel 2 --mtp-drafts 4

data:
	python3 bench/quality.py --prepare

bench: all reference data
	python3 bench/run.py --model "$(MODEL)"

paired: all reference
	python3 bench/paired.py --model "$(MODEL)"
