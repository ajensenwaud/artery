BLOOD := .tools/blood-0.0.25/blood
MODEL ?= $(HOME)/.cache/huggingface/hub/models--TensorFold--Qwen4-35B-A3B-TFQ-Ultra-4.50bpw/snapshots/ecc9af014a43f7fe9d2774f008dae816544dfce4
PORT ?= 8080
MODE ?=
ARTERY := build/bin/artery
REF := build/bin/tensorfold-native
AIR := $(patsubst native/%.metal,build/air/%.air,$(wildcard native/*.metal))
# TensorFold's CompileOptions.mlx(): safe arithmetic with fast FP32 functions.
METAL_MATH := -fmetal-math-mode=safe -fmetal-math-fp32-functions=fast
SOURCES := package.blood $(wildcard src/*.blood native/*.m) $(BLOOD) build/bin/artery.metallib
NATIVE := BLOOD_CPU=native $(BLOOD) build --release --opt 3 --lto thin
BASELINE ?= build/host-perf/baseline/artery

.PHONY: all bootstrap test check integration server reference serve data bench paired profile progress
all: $(ARTERY)
bootstrap: $(BLOOD)
$(BLOOD):
	tools/bootstrap.sh

build/air/%.air: native/%.metal Makefile
	mkdir -p build/air
	xcrun metal $(METAL_MATH) -c $< -o $@

build/bin/artery.metallib: $(AIR)
	mkdir -p build/bin
	xcrun metallib $^ -o $@

$(ARTERY): $(SOURCES)
	$(BLOOD) build --release -o $@

# Keep machine-specific artifacts separate from the portable release.
.PHONY: native pgo host-profile host-bench
native: build/native/artery
build/native/artery: $(SOURCES) Makefile
	mkdir -p $(@D)
	cp build/bin/artery.metallib $(@D)/
	$(NATIVE) -o $@

pgo: build/pgo/artery
build/pgo/artery: $(SOURCES) Makefile
	mkdir -p $(@D)/raw
	rm -f $(@D)/raw/*.profraw
	cp build/bin/artery.metallib $(@D)/
	$(NATIVE) --pgo generate=$(abspath $(@D))/raw -o $(@D)/train
	LLVM_PROFILE_FILE="$(abspath $(@D))/raw/%p.profraw" $(@D)/train check "$(MODEL)"
	LLVM_PROFILE_FILE="$(abspath $(@D))/raw/%p.profraw" $(@D)/train generate "$(MODEL)" \
		"Explain how a dictionary differs from a list. Implement a Python frequency counter for a paragraph, ignoring punctuation and case. Show three examples and explain the time and space complexity." 64 mtp
	xcrun llvm-profdata merge -o $(@D)/merged.profdata $(@D)/raw/*.profraw
	$(NATIVE) --pgo use=$(abspath $(@D))/merged.profdata -o $@

host-profile: $(ARTERY)
	$(ARTERY) host "$(MODEL)" "The first ten prime numbers are" 65 $(MODE)

host-bench: $(ARTERY) native pgo
	python3 bench/host.py --model "$(MODEL)" --baseline "$(BASELINE)"

server: $(ARTERY)
check: $(ARTERY)
	$(ARTERY) check "$(MODEL)"

integration: check
	python3 bench/integration.py --model "$(MODEL)" --sparse

test: $(ARTERY)
	$(BLOOD) check
	$(BLOOD) lint
	$(BLOOD) test --release
	python3 -m unittest discover -s bench

serve: $(ARTERY)
	$(ARTERY) serve "$(MODEL)" $(PORT) $(MODE)

profile: $(ARTERY)
	$(ARTERY) profile "$(MODEL)" "The first ten prime numbers are" 17

# Isolated external comparison. Neither the engine nor its tests depend on this.
build/.assets: tools/assets.sh
	tools/assets.sh
	touch $@

$(REF).revision: tools/native.sh build/.assets
	tools/native.sh reference

$(REF): $(REF).revision
	@test -x $@ || tools/native.sh reference

reference: $(REF)

.PHONY: parity operator-check contexts context-results
operator-check: build/bin/artery.metallib reference
	bash tools/operator-check.sh build/reference/$$(cut -d' ' -f1 $(REF).revision)

parity: all operator-check
	python3 bench/parity.py --model "$(MODEL)" --sparse

contexts: all reference
	python3 -u bench/contexts.py --model "$(MODEL)"

context-results:
	@python3 bench/context_results.py

.PHONY: reference-status
reference-status:
	tools/native.sh status

# Controlled graph comparison. No TensorFold dependency in the normal release.
.PHONY: matched matched-bench
matched: build/matched/ready
build/matched/ready: $(SOURCES) $(wildcard shared/*) tools/native.sh tools/matched.sh Makefile
	bash tools/matched.sh $(METAL_MATH)
	touch $@

matched-bench: matched $(ARTERY)
	python3 bench/matched.py --model "$(MODEL)"

data:
	python3 bench/quality.py --prepare

bench: all reference data
	python3 bench/run.py --model "$(MODEL)" --full --resume

progress:
	@cat build/standalone-runs/full/receipts/*/progress.json

paired: all reference
	python3 bench/paired.py --model "$(MODEL)"
