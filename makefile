# file := $(FILE)
FILE := $(file)
FILE := $(f)

.PHONY: help train preprocess predict convert visualize vis v clean

# Default target
help:
	@echo "CrySense - Baby Cry Classifier"
	@echo ""
	@echo "Available commands:"
	@echo "  make train                    - Train the model"
	@echo "  make preprocess FILE=audio.wav- Clean the raw/recorded audio"
	@echo "  make predict FILE=audio.wav   - Predict audio classification"
	@echo "  make visualize FILE=audio.wav - Visualize audio (alias: vis, v)"
	@echo "  make clean                    - Remove 'outputs' and 'models' folder"
	@echo ""
	@echo "Note: FILE, file, and f work as parameter names"
	@echo ""
	@echo "example:" 
	@echo "make preprocess FILE=audio.wav"
	@echo "make preprocess file=audio.wav"
	@echo "make preprocess f=audio.wav"
	@echo ""
	@echo "all 3 works the same"
	@echo ""


augment:
	python ./src/augment.py
train:
	python ./src/train.py
predict:
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make predict FILE=path/to/audio.wav"; \
	else \
		python ./src/predict.py $(FILE); \
	fi

convert:
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make convert FILE=path/to/audio.wav"; \
	else \
		python ./src/convert_to_wav.py $(FILE); \
	fi

# preprocess:
# 	@if [ -z "$(FILE)" ]; then \
# 		echo "Usage: make preprocess FILE=path/to/audio.wav"; \
# 	else \
# 		python ./src/preprocess.py $(FILE); \
# 	fi

pp:
	python src/preprocess.py data/01_raw_original

preprocess1:
	python src/preprocess.py data/01_raw_original/dataset1_donateacry
preprocess2:
	python src/preprocess.py data/01_raw_original/dataset2_baby_crying

visualize:
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make visualize FILE=path/to/audio.wav"; \
	else \
		python ./src/visualize.py $(FILE); \
	fi

# aliases
pp1: preprocess1
pp2: preprocess2
vis: visualize
v: visualize
aug: augment

# all:

clean:
	trash -f \
	./models/baby_cry_model.keras \
	./models/label_encoder.pkl \
	./outputs/visualizations