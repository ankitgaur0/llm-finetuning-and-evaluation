"""Configuration loading with YAML and CLI overrides."""

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class Config:
    """Base configuration class with dotted CLI override support."""

    model: str = "smol_llm"
    output_dir: str = "./runs"
    seed: int = 42
    learning_rate: float = 2e-4
    batch_size: int = 8
    num_epochs: int = 3
    max_seq_len: int = 2048
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 500
    use_4bit: bool = False
    use_8bit: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load config from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        """Create config from dictionary."""
        return cls(**data)

    def apply_cli_overrides(self, overrides: list[str]) -> None:
        """Apply CLI overrides in dotted notation: key=value."""
        for override in overrides or []:
            if "=" not in override:
                continue
            key, value = override.split("=", 1)
            if key in self.__dataclass_fields__:
                # Type convert
                field_type = self.__dataclass_fields__[key].type
                if field_type == int:
                    setattr(self, key, int(value))
                elif field_type == float:
                    setattr(self, key, float(value))
                elif field_type == bool:
                    setattr(self, key, value.lower() in ("true", "1", "yes"))
                else:
                    setattr(self, key, value)
            else:
                self.extra[key] = value

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)

    def to_json(self, path: str) -> None:
        """Save config to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def to_yaml(self, path: str) -> None:
        """Save config to YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)


def load_config(
    yaml_path: Optional[str] = None,
    cli_overrides: Optional[list[str]] = None,
) -> Config:
    """Load config from YAML and apply CLI overrides."""
    if yaml_path and Path(yaml_path).exists():
        config = Config.from_yaml(yaml_path)
    else:
        config = Config()

    if cli_overrides:
        config.apply_cli_overrides(cli_overrides)

    return config
