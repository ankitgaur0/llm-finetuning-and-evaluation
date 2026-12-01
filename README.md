# LLM Fine-tuning and Evaluation Framework

A comprehensive, modular framework for fine-tuning various Large Language Models using different techniques (LoRA, SFT, QLoRA, DPO) and systematically benchmarking them.

## 🎯 Project Objectives

- **Multi-technique Fine-tuning**: Compare LoRA, SFT, QLoRA, and other approaches
- **Flexible Training**: Support small to large LLMs with configurable hyperparameters
- **Systematic Benchmarking**: Evaluate models on reasoning, retrieval, classification tasks
- **Full Reproducibility**: Track configs, git commits, metrics, and experiments automatically
- **Easy Experimentation**: Create new projects with templates and shared utilities

## 📁 Complete Project Structure

```
ankitproject_workbench/llm_finetuning/
│
├── common/                        # Shared utilities (importable)
│   ├── __init__.py
│   ├── config.py                 # Config loading + CLI overrides
│   ├── seed.py                   # Reproducibility (numpy, torch, random)
│   ├── io.py                     # JSONL read/write, counting
│   └── tracking.py               # RunTracker for experiment logging
│
├── llm_finetuning/               # Main package
│   ├── core/                     # Training implementations
│   │   ├── base.py              # BaseTrainer (abstract)
│   │   ├── lora.py              # LoRA with PEFT
│   │   ├── sft.py               # Supervised fine-tuning
│   │   └── generate.py          # Batch inference & generation
│   │
│   ├── data/
│   │   └── splits.py            # Train/val/test splitting
│   │
│   ├── rewards/
│   │   └── base.py              # BaseReward interface
│   │
│   └── projects/                # Project directory
│       └── example_project/     # Template project
│           ├── config.yaml      # Project config
│           ├── README.md        # Project guide
│           └── __init__.py
│
├── benchmarking/                 # Evaluation suite
│   ├── harness/                 # Benchmark runner
│   │   ├── runner.py            # BenchmarkRunner
│   │   └── metrics.py           # Metric computations
│   │
│   ├── suites/                  # Benchmark definitions
│   │   ├── reasoning.yaml       # Logic, arithmetic, common sense
│   │   └── retrieval.yaml       # QA, NER, summarization
│   │
│   └── results/                 # Benchmark results (gitignored)
│
├── configs/
│   └── models.yaml              # Model registry (optional)
│
├── notebooks/
│   ├── __init__.py
│   └── 00_getting_started.ipynb # Quick start example
│
├── reports/                      # Report templates
│   ├── templates/
│   │   ├── model_card.md        # Model documentation
│   │   └── experiment_report.md # Experiment results
│   └── __init__.py
│
├── tests/                        # Test suite
│   ├── test_io.py               # I/O utilities tests
│   └── test_seed.py             # Reproducibility tests
│
├── Makefile                      # Development commands
├── pyproject.toml               # Package config + dependencies
├── .env.example                 # Environment template
├── .gitignore                   # Git ignore patterns
└── runs/                        # Experiment outputs (gitignored)
    └── PROJECT_NAME/
        └── 20240101_120000/     # Timestamp-based run folder
            ├── config.json      # Training config snapshot
            ├── metrics.json     # Training metrics
            └── git_commit.txt   # Git hash
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone and setup using uv (recommended)
uv sync

# Install development dependencies
make install

# Or manually with pip
pip install -e ".[dev]"
```

### 2. Environment Setup

```bash
# Copy and configure environment
cp .env.example .env

# Edit with your credentials (HuggingFace token, etc.)
# export HF_TOKEN=your_token_here
```

### 3. Verify Installation

```bash
# Run tests to ensure everything works
make test

# Check code quality
make lint

# Format code
make format
```

## 🛠️ Common Tasks

### 1. Create a New Project

```bash
# Create project directory
mkdir -p llm_finetuning/projects/my_project

# Copy template files
cp llm_finetuning/projects/example_project/* \
   llm_finetuning/projects/my_project/

# Edit config
nano llm_finetuning/projects/my_project/config.yaml
```

### 2. Prepare Training Data

```python
from common import write_jsonl, read_jsonl, set_seed

# Set seed for reproducibility
set_seed(42)

# Format data as JSONL
data = [
    {"instruction": "Explain AI", "text": "AI is..."},
    {"instruction": "What is ML?", "text": "ML is..."},
]

write_jsonl("data/train.jsonl", data)

# Read and verify
for i, item in enumerate(read_jsonl("data/train.jsonl")):
    if i < 2:
        print(item)
```

### 3. Train with LoRA

```python
from llm_finetuning.core import LoRATrainer
from common import load_config, RunTracker
from datasets import load_dataset

# Load configuration
config = load_config("llm_finetuning/projects/my_project/config.yaml")

# Initialize experiment tracker
tracker = RunTracker(base_dir="./runs", project_name="my_project")
tracker.save_config(config.to_dict())
tracker.save_git_info()

# Create trainer
trainer = LoRATrainer(
    model_name_or_path=config.model,
    output_dir=str(tracker.run_dir),
    num_train_epochs=config.num_epochs,
    per_device_train_batch_size=config.batch_size,
    learning_rate=config.learning_rate,
    lora_r=config.lora_r,
    lora_alpha=config.lora_alpha,
)

# Load dataset
dataset = load_dataset("json", data_files="data/train.jsonl")

# Train
trainer.train(dataset["train"])

# Log final metrics
tracker.log_metric("final_loss", 0.45)
print(f"Experiment saved to: {tracker.run_dir}")
```

### 4. Batch Inference

```python
from llm_finetuning.core import generate_batch

prompts = [
    "What is artificial intelligence?",
    "Explain machine learning",
    "Define deep learning"
]

outputs = generate_batch(
    model_name_or_path="HuggingFaceTB/SmolLM-135M",
    prompts=prompts,
    max_length=256,
    temperature=0.7,
    top_p=0.9,
)

for prompt, output in zip(prompts, outputs):
    print(f"Q: {prompt}")
    print(f"A: {output}\n")
```

### 5. Split and Manage Data

```python
from common import read_jsonl, write_jsonl
from llm_finetuning.data import split_dataset
from datasets import Dataset

# Load from JSONL
data = list(read_jsonl("data/raw.jsonl"))

# Create HF Dataset
dataset = Dataset.from_dict({
    "text": [d["text"] for d in data],
    "instruction": [d.get("instruction", "") for d in data]
})

# Split data
train_set, val_set, test_set = split_dataset(
    dataset, 
    train_ratio=0.8, 
    val_ratio=0.1,
    seed=42
)

print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")
```

### 6. Configuration with CLI Overrides

```python
from common import load_config

# Load from YAML with CLI overrides
config = load_config(
    yaml_path="config.yaml",
    cli_overrides=[
        "learning_rate=1e-4",
        "batch_size=16",
        "num_epochs=5",
    ]
)

print(f"LR: {config.learning_rate}")
print(f"Batch Size: {config.batch_size}")
print(f"Epochs: {config.num_epochs}")

# Save updated config
config.to_yaml("config_used.yaml")
```

## 📊 Experiment Tracking

Automatic tracking for every experiment with configs, git info, and metrics:

```
runs/
└── my_project/
    └── 20240101_120000/        # Timestamp-based folder
        ├── config.json         # Training config snapshot
        ├── git_commit.txt      # Git commit hash
        └── metrics.json        # Training metrics over time
```

**Tracking API:**

```python
from common import RunTracker

# Initialize tracker
tracker = RunTracker(base_dir="./runs", project_name="my_project")

# Save configuration snapshot
tracker.save_config({
    "model": "SmolLM-135M",
    "lr": 2e-4,
    "batch_size": 8,
})

# Save git information
tracker.save_git_info()

# Log metrics during training
for epoch in range(3):
    for step in range(100):
        loss = 0.5 - (epoch * step * 0.0001)
        tracker.log_metric("train_loss", loss, step=epoch*100 + step)

# View results
print(f"Run saved to: {tracker.run_dir}")
print(f"Metrics: {tracker.metrics_file}")
```

## 🧪 Testing & Development

```bash
# Run all tests
make test

# Run with coverage
uv run pytest tests/ --cov=common --cov=llm_finetuning

# Lint code (ruff)
make lint

# Auto-format code
make format

# Clean build artifacts
make clean
```

**Test Examples:**
- `tests/test_io.py` - JSONL read/write
- `tests/test_seed.py` - Reproducibility

## 📚 Supported Models

Starting with small models for quick iteration:

| Model | Size | Use Case | Link |
|-------|------|----------|------|
| SmolLM-135M | 135M | Quick prototyping | [HF Hub](https://huggingface.co/HuggingFaceTB/SmolLM-135M) |
| Llama 2 7B | 7B | General purpose | [HF Hub](https://huggingface.co/meta-llama/Llama-2-7b) |
| Mistral 7B | 7B | Efficient inference | [HF Hub](https://huggingface.co/mistralai/Mistral-7B-v0.1) |
| ModernBERT | 149M | Classification | [HF Hub](https://huggingface.co/answerdotai/ModernBERT-base) |

## 📖 Implemented Fine-tuning Methods

| Method | Status | Description |
|--------|--------|-------------|
| **LoRA** | ✅ Ready | Low-Rank Adaptation via PEFT |
| **SFT** | ✅ Ready | Supervised Fine-Tuning |
| **QLoRA** | 🔄 Coming | 4-bit quantized LoRA |
| **DPO** | 🔄 Coming | Direct Preference Optimization |

## 🔧 Architecture & Core Modules

### Common Utilities (`common/`)
- **config.py**: YAML configuration + dotted CLI overrides
- **seed.py**: Reproducible random state across numpy/torch/random
- **io.py**: JSONL read/write with batch operations
- **tracking.py**: Experiment tracking with auto run folders

### Core Trainers (`llm_finetuning/core/`)
- **base.py**: Abstract BaseTrainer with common functionality
- **lora.py**: LoRA implementation using PEFT library
- **sft.py**: SFT with optional LoRA support
- **generate.py**: Batch inference and text generation

### Data & Evaluation
- **data/splits.py**: Train/val/test splitting utilities
- **benchmarking/harness/**: Runner and metric computation
- **benchmarking/suites/**: Benchmark definitions (reasoning, retrieval)

## 📝 Documentation & Templates

- [Getting Started Notebook](notebooks/00_getting_started.ipynb) - Quick walkthrough
- [Model Card Template](reports/templates/model_card.md) - Document your models
- [Experiment Report Template](reports/templates/experiment_report.md) - Track results
- [Example Project](llm_finetuning/projects/example_project/) - Reference structure

## 📋 Makefile Commands

```bash
make help              # Show all available commands
make install           # Install project dependencies
make dev               # Setup development environment
make test              # Run test suite
make lint              # Check code with ruff
make format            # Auto-format code
make clean             # Remove build artifacts
```

## 🏗️ Project Organization Best Practices

### Creating New Projects

1. **Create project directory**: `llm_finetuning/projects/PROJECT_NAME/`
2. **Copy template files** from `example_project/`
3. **Configure**: Edit `config.yaml` with training parameters
4. **Prepare data**: Format as JSONL in `data/` subdirectory
5. **Track results**: Use `RunTracker` for automatic logging

### Dataset Format

Standard JSONL format with text and optional instruction fields:

```jsonl
{"text": "Raw text content here", "instruction": "Task description"}
{"text": "More content", "instruction": "Another task"}
```

### Output Structure

Each training run creates timestamped folder:
```
runs/PROJECT_NAME/YYYYMMDD_HHMMSS/
├── config.json        # Training configuration
├── metrics.json       # Training curves (loss, accuracy, etc.)
├── git_commit.txt     # Git commit for reproducibility
└── final_model/       # Trained model checkpoint
```

## 🔍 Troubleshooting

**CUDA out of memory?**
- Reduce `batch_size` in config
- Enable 4-bit quantization: `use_4bit: true`
- Use gradient accumulation: `gradient_accumulation_steps: 2`

**Slow training?**
- Check GPU utilization: `nvidia-smi`
- Increase batch size if memory allows
- Use mixed precision (enabled by default)

**Non-reproducible results?**
- Ensure `set_seed()` is called early
- Check `seed` value in config
- Use same `torch.backends.cudnn.deterministic` settings

## 📚 Additional Resources

- [Hugging Face Transformers Docs](https://huggingface.co/docs/transformers)
- [PEFT Library Guide](https://huggingface.co/docs/peft)
- [Datasets Documentation](https://huggingface.co/docs/datasets)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)

## 🤝 Contributing

Contributions are welcome! Please ensure:
1. Code passes linting: `make lint`
2. Code is formatted: `make format`
3. All tests pass: `make test`
4. Documentation is updated

## 📄 License

MIT License - see LICENSE file for details

## 👤 Author

Ankit Gaur - [GitHub](https://github.com/ankitgaur0)

## 🙏 Acknowledgments

This framework leverages excellent libraries:
- [Hugging Face Transformers](https://huggingface.co/transformers/) - LLM models & training
- [PEFT](https://github.com/huggingface/peft) - Efficient fine-tuning adapters
- [Datasets](https://huggingface.co/datasets/) - Data loading & processing
- [PyTorch](https://pytorch.org/) - Deep learning framework

---

**Status**: 🟢 Active Development  
**Last Updated**: 2026-12-01

For issues or questions, open an issue on GitHub.
