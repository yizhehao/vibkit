"""Configuration management with YAML support."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    """VibKit global configuration.

    Attributes:
        random_seed: Random seed for reproducibility.
        sample_rate: Default sampling rate in Hz.
        data_root: Root directory for datasets.
        log_level: Logging level (DEBUG/INFO/WARNING/ERROR).
        output_dir: Directory for outputs.
        dataset_paths: Mapping of dataset name to path.
        model_params: Model hyperparameters.
    """

    random_seed: int = 42
    sample_rate: int = 12000
    data_root: str = "./data"
    log_level: str = "INFO"
    output_dir: str = "./outputs"
    dataset_paths: dict[str, str] = field(default_factory=dict)
    model_params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML config file.

        Returns:
            A Config instance populated from the YAML file.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        # Only keep keys that are valid Config fields.
        valid_keys = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    def save(self, path: str | Path) -> None:
        """Save configuration to a YAML file.

        Args:
            path: Destination YAML file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f, allow_unicode=True, sort_keys=False)

    def get(self, key: str, default: Any = None) -> Any:
        """Get a config value by key.

        Args:
            key: Field name.
            default: Default value if key not found.

        Returns:
            The field value, or default if not present.
        """
        return getattr(self, key, default)

    def set(self, key: str, value: Any) -> None:
        """Set a config value by key.

        Args:
            key: Field name.
            value: New value.

        Raises:
            AttributeError: If the key is not a valid config field.
        """
        if key not in self.__dataclass_fields__:
            raise AttributeError(f"Invalid config key: {key}")
        setattr(self, key, value)

    def to_dict(self) -> dict[str, Any]:
        """Convert config to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        """Create config from a dictionary (only valid keys)."""
        valid_keys = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)
