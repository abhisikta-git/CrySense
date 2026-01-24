# --------------------------------------------------
# CrySense - Baby Cry Classifier Makefile
# --------------------------------------------------

# Accept FILE via FILE=, file=, or f=
FILE := $(FILE)
FILE := $(file)
FILE := $(f)

PY := python
SRC := ./src

.PHONY: help augment train train-kfold \
        benchmark benchmark-kfold \
        preprocess pp pp1 pp2 \
        predict convert visualize vis v clean all
.PHONY: combine-default combine-fine combine-medium combine-coarse combine-binary combine-all


# --------------------------------------------------
# Default target
# --------------------------------------------------
help:
	@echo "CrySense - Baby Cry Classifier"
	@echo ""
	@echo "Available commands:"
	@echo "  make combine-<stratergy>       - Combine the 2 datsets using multiple stratergies"
	@echo "		strategy: [default, fine, medium, coarse, binary]"
	@echo ""
	@echo "  make train                     - Train the model"
	@echo "  make train-kfold               - Train the model using K-Fold CV"
	@echo "  make benchmark                 - Run benchmark (regular split)"
	@echo "  make benchmark-kfold           - Run benchmark with K-Fold CV"

	@echo "  make augment                   - Augment dataset"
	@echo "  make preprocess FILE=audio.wav - Clean a raw audio file"
	@echo "  make pp                        - Preprocess full raw dataset"
	@echo "  make pp1                       - Preprocess dataset1"
	@echo "  make pp2                       - Preprocess dataset2"
	@echo "  make predict FILE=audio.wav    - Predict audio classification"
	@echo "  make convert FILE=audio.wav    - Convert audio to WAV"
	@echo "  make visualize FILE=audio.wav  - Visualize audio (alias: vis, v)"
	@echo "  make clean                     - Remove models & outputs"
	@echo ""
	@echo "Parameter aliases:"
	@echo "  FILE=audio.wav | file=audio.wav | f=audio.wav"
	@echo ""
	@echo "Examples:"
	@echo "  make preprocess FILE=audio.wav"
	@echo "  make predict f=audio.wav"
	@echo ""

# --------------------------------------------------
# Dataset combination
# --------------------------------------------------
combine-default:
	python src/combine_datasets.py

combine-fine:
	python src/combine_datasets.py --strategy fine

combine-medium:
	python src/combine_datasets.py --strategy medium

combine-coarse:
	python src/combine_datasets.py --strategy coarse

combine-binary:
	python src/combine_datasets.py --strategy binary

combine-all:
	python src/combine_datasets.py --all

# --------------------------------------------------
# Dataset operations
# --------------------------------------------------

# ===============================
# Audio augmentation
# ===============================

augment:
	$(PY) $(SRC)/augment.py

augment-dataset:
	python src/augment.py $(DATASET)

augment1:
	$(PY) $(SRC)/augment.py dataset1_donateacry

augment2:
	$(PY) $(SRC)/augment.py dataset2_baby_crying

train:
	$(PY) $(SRC)/train.py

train-kfold:
	$(PY) $(SRC)/train.py --kfold

benchmark:
	$(PY) $(SRC)/benchmark.py

benchmark-kfold:
	$(PY) $(SRC)/benchmark.py --kfold

benchmark-save-benchmark:
	python src/benchmark.py --save-artifacts

benchmark-kfold-save-artifacts:
	python src/benchmark.py --kfold --save-artifacts

# --------------------------------------------------
# Audio utilities
# --------------------------------------------------
convert:
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make convert FILE=path/to/audio.wav"; \
		exit 1; \
	fi
	$(PY) $(SRC)/convert_to_wav.py $(FILE)

preprocess:
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make preprocess FILE=path/to/audio.wav"; \
		exit 1; \
	fi
	$(PY) $(SRC)/preprocess.py $(FILE)

pp:
	$(PY) $(SRC)/preprocess.py data/01_raw_original

pp1:
	$(PY) $(SRC)/preprocess.py data/01_raw_original/dataset1_donateacry

pp2:
	$(PY) $(SRC)/preprocess.py data/01_raw_original/dataset2_baby_crying

# --------------------------------------------------
# Inference & visualization
# --------------------------------------------------
predict:
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make predict FILE=path/to/audio.wav"; \
		exit 1; \
	fi
	$(PY) $(SRC)/predict.py $(FILE)

visualize:
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make visualize FILE=path/to/audio.wav"; \
		exit 1; \
	fi
	$(PY) $(SRC)/visualize.py $(FILE)

# --------------------------------------------------
# Aliases
# --------------------------------------------------

tk: train-kfold

bench: benchmark
benchk: benchmark-kfold
bench-a: benchmark-save-benchmark
benchk-a: benchmark-kfold-save-artifacts

vis: visualize
v: visualize

aug: augment
aug1: augment1
aug2: augment2'

# --------------------------------------------------
# Cleanup
# --------------------------------------------------
clean:
	trash -f \
	./models \
	./outputs
