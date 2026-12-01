# Example Project Template

This is a template for creating a new fine-tuning project.

## Project Structure

```
example_project/
├── README.md           # Project description
├── config.yaml         # Project-specific config
├── data/
│   ├── train.jsonl     # Training data
│   ├── val.jsonl       # Validation data
│   └── test.jsonl      # Test data
├── train.py            # Training script
├── evaluate.py         # Evaluation script
└── generate.py         # Generation script
```

## Quick Start

1. **Prepare Data**: Format your data as JSONL with `text` and `instruction` fields
2. **Configure**: Edit `config.yaml` with your settings
3. **Train**: Run `python train.py --config config.yaml`
4. **Evaluate**: Run `python evaluate.py --model_path ./checkpoint`

## Configuration Template

```yaml
model_name: "HuggingFaceTB/SmolLM-135M"
method: "lora"  # lora, sft, qlora
learning_rate: 2e-4
batch_size: 8
num_epochs: 3
output_dir: "./runs/example"
```

## Notes

- Replace example filenames with your project name
- Keep data in JSONL format for compatibility
- Use `common` utilities for reproducibility
