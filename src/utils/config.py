"""Configuration management utilities."""

import os
import yaml
from typing import Any, Dict, Optional
from pathlib import Path


class Config:
    """Centralized configuration manager with YAML loading."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__), "..", "..", "config", "default.yaml"
            )
        self._config = self._load_yaml(config_path)
        self._override_from_env()

    @staticmethod
    def _load_yaml(path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _override_from_env(self):
        """Allow environment variable overrides (STOCK_FORECAST__SECTION__KEY)."""
        prefix = "STOCK_FORECAST__"
        for key, value in os.environ.items():
            if key.startswith(prefix):
                parts = key[len(prefix):].lower().split("__")
                target = self._config
                for part in parts[:-1]:
                    target = target.setdefault(part, {})
                # Attempt type inference
                try:
                    value = int(value)
                except ValueError:
                    try:
                        value = float(value)
                    except ValueError:
                        if value.lower() in ("true", "false"):
                            value = value.lower() == "true"
                target[parts[-1]] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Dot-notation access: config.get('models.lstm.units')."""
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def set(self, key: str, value: Any):
        """Dot-notation setting."""
        keys = key.split(".")
        target = self._config
        for k in keys[:-1]:
            target = target.setdefault(k, {})
        target[keys[-1]] = value

    def section(self, name: str) -> Dict[str, Any]:
        """Get a configuration section."""
        return self._config.get(name, {})

    def to_dict(self) -> Dict[str, Any]:
        return self._config.copy()

    def __repr__(self) -> str:
        return f"Config(project={self._config.get('project', {}).get('name')})"
