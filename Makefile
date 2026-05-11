.PHONY: install clean train test augment preprocess all help tensorboard download-duke setup-dirs

# Variables
SYS_PYTHON=python3
SYS_PIP=pip3
VENV=.venv
SRC=src
DATASET=dataset
MODELS=models
RESULTS=results

ifeq ($(OS),Windows_NT)
	VENV_PYTHON := $(VENV)/Scripts/python.exe
	VENV_PIP := $(VENV)/Scripts/pip.exe
	ACTIVATE := $(VENV)/Scripts/activate
else
	VENV_PYTHON := $(VENV)/bin/python3
	VENV_PIP := $(VENV)/bin/pip
	ACTIVATE := source $(VENV)/bin/activate
endif

# Default target
.DEFAULT_GOAL := help

# Help target
help:
	@echo "-----------------------------------------------------------------"
	@echo "  Breast Cancer MRI Detection - Swin3D Models | Makefile"
	@echo "-----------------------------------------------------------------"
	@echo ""
	@echo "Available targets:"
	@echo ""
	@echo "  SETUP & INSTALLATION"
	@echo "    install         - Install all dependencies"
	@echo "    setup-dirs      - Create directory structure"
	@echo "    clean           - Remove generated files and cache"
	@echo ""
	@echo "  DATA PREPARATION"
	@echo "    augment         - Generate augmented dataset (10,000 samples)"
	@echo "    preprocess      - Preprocess all datasets"
	@echo "    download-duke   - Instructions for downloading Duke dataset"
	@echo ""
	@echo "  TRAINING"
	@echo "    train           - Train all three models"
	@echo "    train-cfn       - Train Swin3D-CFN encoder only"
	@echo "    train-decoder   - Train Swin3D-CFN-Decoder"
	@echo "    train-dafu      - Train Swin3D-DAFU (best model)"
	@echo ""
	@echo "  TESTING"
	@echo "    test            - Test all models"
	@echo "    test-cfn        - Test Swin3D-CFN"
	@echo "    test-decoder    - Test Swin3D-CFN-Decoder"
	@echo "    test-dafu       - Test Swin3D-DAFU"
	@echo ""
	@echo "  MONITORING & VISUALIZATION"
	@echo "    tensorboard     - Launch TensorBoard"
	@echo "    visualize       - Generate result visualizations"
	@echo ""
	@echo "  COMPLETE PIPELINE"
	@echo "    all             - Run complete pipeline"
	@echo "    verify          - Verify installation"
	@echo ""
	@echo "-----------------------------------------------------------------"

# Installation
install:
	@echo "-----------------------------------------------------------------"
	@echo "Installing Dependencies..."
	@echo "-----------------------------------------------------------------"
	@echo "Creating virtual environment..."
	$(SYS_PYTHON) -m venv $(VENV)
	@echo "Upgrading pip..."
	$(VENV_PYTHON) install --upgrade pip
	@echo "Installing requirements..."
	$(VENV_PYTHON) install -r requirements.txt
	@echo ""
	@echo "✓ Installation complete!"
	@echo "Activate virtual environment with: source $(VENV)/bin/activate"
	@echo "-----------------------------------------------------------------"

# Setup directory structure
setup-dirs:
	@echo "Creating directory structure..."
	@mkdir -p $(DATASET)/raw
	@mkdir -p $(DATASET)/augmented
	@mkdir -p $(DATASET)/duke
	@mkdir -p $(DATASET)/preprocessed/raw
	@mkdir -p $(DATASET)/preprocessed/duke
	@mkdir -p $(DATASET)/preprocessed/augmented
	@mkdir -p $(MODELS)
	@mkdir -p $(RESULTS)/logs
	@mkdir -p $(RESULTS)/checkpoints/msf_swin3d_cfn
	@mkdir -p $(RESULTS)/checkpoints/swin3d_cfn_decoder
	@mkdir -p $(RESULTS)/checkpoints/swin3d_dafu
	@mkdir -p $(RESULTS)/plots
	@mkdir -p configs
	@echo "✓ Directory structure created!"

# Clean
clean:
	@echo "Cleaning up..."
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@find . -type f -name "*.pyo" -delete
	@find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
	@rm -rf build/ dist/
	@echo "✓ Cleanup complete!"

# Verify installation
verify:
	@echo "Verifying installation..."
	$(VENV_PYTHON) $(SRC)/main.py --mode verify

# Data preparation
augment:
	@echo "-----------------------------------------------------------------"
	@echo "Generating Augmented Dataset (10,000 samples)..."
	@echo "-----------------------------------------------------------------"
	$(VENV_PYTHON) $(SRC)/main.py --mode augment \
		--input $(DATASET)/raw \
		--output $(DATASET)/augmented \
		--samples 10000
	@echo "✓ Augmentation complete!"

preprocess:
	@echo "-----------------------------------------------------------------"
	@echo "Preprocessing Datasets..."
	@echo "-----------------------------------------------------------------"
	$(VENV_PYTHON) $(SRC)/main.py --mode preprocess --dataset all
	@echo "✓ Preprocessing complete!"

download-duke:
	@echo "-----------------------------------------------------------------"
	@echo "Duke Dataset Download Instructions"
	@echo "-----------------------------------------------------------------"
	@echo ""
	@echo "Please download the Duke-Breast-Cancer-MRI dataset from:"
	@echo "  https://www.cancerimagingarchive.net/collection/duke-breast-cancer-mri/"
	@echo ""
	@echo "Steps:"
	@echo "  1. Visit the URL above"
	@echo "  2. Download using NBIA Data Retriever or direct download"
	@echo "  3. Extract to: $(DATASET)/duke/"
	@echo ""
	@echo "Dataset info:"
	@echo "  - 922 patients"
	@echo "  - MRI scans in DICOM/NIfTI format"
	@echo ""
	@echo "-----------------------------------------------------------------"

# Training targets
train: train-cfn train-decoder train-dafu
	@echo "-----------------------------------------------------------------"
	@echo "✓ All models trained successfully!"
	@echo "-----------------------------------------------------------------"

train-cfn:
	@echo "-----------------------------------------------------------------"
	@echo "Training Swin3D-CFN (Encoder Only) - Model 1"
	@echo "-----------------------------------------------------------------"
	$(VENV_PYTHON) $(SRC)/train/train_all.py \
		--model msf_swin3d_cfn \
		--config configs/msf_swin3d_cfn.yaml
	@echo "✓ Swin3D-CFN training complete!"

train-decoder:
	@echo "-----------------------------------------------------------------"
	@echo "Training Swin3D-CFN-Decoder - Model 2"
	@echo "-----------------------------------------------------------------"
	$(VENV_PYTHON) $(SRC)/train/train_all.py \
		--model swin3d_cfn_decoder \
		--config configs/swin3d_cfn_decoder.yaml
	@echo "✓ Swin3D-CFN-Decoder training complete!"

train-dafu:
	@echo "-----------------------------------------------------------------"
	@echo "Training Swin3D-DAFU (Best Model) - Model 3"
	@echo "-----------------------------------------------------------------"
	$(VENV_PYTHON) $(SRC)/train/train_all.py \
		--model swin3d_dafu \
		--config configs/swin3d_dafu.yaml
	@echo "✓ Swin3D-DAFU training complete!"

# Quick training for testing (fewer epochs)
train-quick:
	@echo "Quick training (10 epochs for testing)..."
	$(VENV_PYTHON) $(SRC)/train/train_all.py \
		--model swin3d_dafu \
		--epochs 10 \
		--batch-size 4

# Testing targets
test: test-cfn test-decoder test-dafu
	@echo "-----------------------------------------------------------------"
	@echo "✓ All models tested successfully!"
	@echo "-----------------------------------------------------------------"

test-cfn:
	@echo "-----------------------------------------------------------------"
	@echo "Testing Swin3D-CFN on Duke Dataset"
	@echo "-----------------------------------------------------------------"
	$(VENV_PYTHON) $(SRC)/test/test_all.py \
		--model msf_swin3d_cfn \
		--dataset duke
	@echo ""
	@echo "Testing Swin3D-CFN on Augmented Dataset"
	$(VENV_PYTHON) $(SRC)/test/test_all.py \
		--model msf_swin3d_cfn \
		--dataset augmented
	@echo "✓ Swin3D-CFN testing complete!"

test-decoder:
	@echo "-----------------------------------------------------------------"
	@echo "Testing Swin3D-CFN-Decoder on Duke Dataset"
	@echo "-----------------------------------------------------------------"
	$(VENV_PYTHON) $(SRC)/test/test_all.py \
		--model swin3d_cfn_decoder \
		--dataset duke
	@echo ""
	@echo "Testing Swin3D-CFN-Decoder on Augmented Dataset"
	$(VENV_PYTHON) $(SRC)/test/test_all.py \
		--model swin3d_cfn_decoder \
		--dataset augmented
	@echo "✓ Swin3D-CFN-Decoder testing complete!"

test-dafu:
	@echo "-----------------------------------------------------------------"
	@echo "Testing Swin3D-DAFU on Duke Dataset"
	@echo "-----------------------------------------------------------------"
	$(VENV_PYTHON) $(SRC)/test/test_all.py \
		--model swin3d_dafu \
		--dataset duke
	@echo ""
	@echo "Testing Swin3D-DAFU on Augmented Dataset"
	$(VENV_PYTHON) $(SRC)/test/test_all.py \
		--model swin3d_dafu \
		--dataset augmented
	@echo "✓ Swin3D-DAFU testing complete!"

# Visualization
tensorboard:
	@echo "-----------------------------------------------------------------"
	@echo "Launching TensorBoard..."
	@echo "Open your browser at: http://localhost:6006"
	@echo "Press Ctrl+C to stop"
	@echo "-----------------------------------------------------------------"
	$(VENV)/bin/tensorboard --logdir $(RESULTS)/logs

visualize:
	@echo "Generating visualizations..."
	$(VENV_PYTHON) -c "from src.utils.visualization import create_result_plots; create_result_plots('$(RESULTS)')"
	@echo "✓ Visualizations generated in $(RESULTS)/plots/"

# Complete pipeline
all:
	@echo "-----------------------------------------------------------------"
	@echo "Running Complete Pipeline"
	@echo "-----------------------------------------------------------------"
	@$(MAKE) verify
	@$(MAKE) setup-dirs
	@$(MAKE) augment
	@$(MAKE) preprocess
	@$(MAKE) train
	@$(MAKE) test
	@$(MAKE) visualize
	@echo ""
	@echo "-----------------------------------------------------------------"
	@echo "✓✓✓ COMPLETE PIPELINE FINISHED ✓✓✓"
	@echo "-----------------------------------------------------------------"
	@echo "Results are in:"
	@echo "  - Logs: $(RESULTS)/logs/"
	@echo "  - Checkpoints: $(RESULTS)/checkpoints/"
	@echo "  - Plots: $(RESULTS)/plots/"
	@echo "-----------------------------------------------------------------"

# Development targets
dev-install: install
	@echo "Installing development dependencies..."
	$(VENV_PYTHON) install pytest pytest-cov black flake8 ipython jupyter
	@echo "✓ Development dependencies installed!"

format:
	@echo "Formatting code with black..."
	$(VENV)/bin/black $(SRC)
	@echo "✓ Code formatted!"

lint:
	@echo "Linting code with flake8..."
	$(VENV)/bin/flake8 $(SRC) --max-line-length=100 --ignore=E203,W503
	@echo "✓ Linting complete!"

test-unit:
	@echo "Running unit tests..."
	$(VENV)/bin/pytest tests/ -v --cov=$(SRC)
	@echo "✓ Unit tests complete!"

# Model info
model-info:
	@echo "-----------------------------------------------------------------"
	@echo "Model Information"
	@echo "-----------------------------------------------------------------"
	@echo ""
	@echo "Model 1: Swin3D-CFN (Encoder Only)"
	@echo "  Parameters: 87.2M (84.6M trainable)"
	@echo "  Duke F1-Score: 0.857"
	@echo ""
	@echo "Model 2: Swin3D-CFN-Decoder"
	@echo "  Parameters: 87.2M (84.6M trainable)"
	@echo "  Duke F1-Score: 0.955"
	@echo "  Dice: 0.931"
	@echo ""
	@echo "Model 3: Swin3D-DAFU"
	@echo "  Parameters: 168.5M (165.2M trainable)"
	@echo "  Duke Accuracy: 0.979"
	@echo "  Duke F1-Score: 0.975"
	@echo "  Dice: 0.944"
	@echo ""
	@echo "-----------------------------------------------------------------"

# System check
check-gpu:
	@echo "Checking GPU availability..."
	@nvidia-smi 2>/dev/null || echo "❌ No NVIDIA GPU found"
	@$(VENV_PYTHON) -c "import torch; print(f'PyTorch CUDA available: {torch.cuda.is_available()}')" 2>/dev/null || echo "❌ PyTorch not installed"

check-disk:
	@echo "Checking disk space..."
	@df -h $(DATASET) $(MODELS) $(RESULTS) 2>/dev/null || df -h .

status:
	@echo "-----------------------------------------------------------------"
	@echo "Project Status"
	@echo "-----------------------------------------------------------------"
	@$(MAKE) check-gpu
	@echo ""
	@$(MAKE) check-disk
	@echo ""
	@echo "Dataset Status:"
	@echo "  Raw:        $$(find $(DATASET)/raw -name "*.nii*" 2>/dev/null | wc -l) files"
	@echo "  Augmented:  $$(find $(DATASET)/augmented -name "*.nii*" 2>/dev/null | wc -l) files"
	@echo "  Duke:       $$(find $(DATASET)/duke -name "*.nii*" 2>/dev/null | wc -l) files"
	@echo ""
	@echo "Models:"
	@ls -lh $(MODELS)/*.pth 2>/dev/null || echo "  No trained models found"
	@echo ""
	@echo "-----------------------------------------------------------------"

# Backup
backup:
	@echo "Creating backup..."
	@tar -czf backup_$$(date +%Y%m%d_%H%M%S).tar.gz \
		$(SRC) configs $(MODELS) --exclude="$(VENV)" --exclude="*.pyc"
	@echo "✓ Backup created!"

# Clean results but keep models
clean-results:
	@echo "Cleaning results (keeping trained models)..."
	@rm -rf $(RESULTS)/logs/*
	@rm -rf $(RESULTS)/plots/*
	@echo "✓ Results cleaned!"

# Full clean including models
clean-all: clean clean-results
	@echo "Removing trained models..."
	@rm -rf $(MODELS)/*.pth
	@rm -rf $(RESULTS)/checkpoints/*
	@echo "✓ Full cleanup complete!"

# Uninstall
uninstall:
	@echo "Removing virtual environment..."
	@rm -rf $(VENV)
	@echo "✓ Virtual environment removed!"
	@echo "To remove all generated data, run: make clean-all"