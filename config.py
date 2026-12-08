"""Read API mappings and local model checkpoint paths from config.json."""
import json
from pathlib import Path
from urllib.parse import urlsplit


CONFIG_PATH = Path(__file__).resolve().with_name("config.json")


def _read_config(config_path: str | Path | None) -> tuple[Path, object]:
    """Read JSON once without requiring credentials for local-only workflows."""
    path = Path(config_path) if config_path is not None else CONFIG_PATH
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            data = json.load(stream)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Missing configuration: {path}. Copy config.example.json to config.json.") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in configuration: {path} (line {error.lineno})") from error
    return path, data


def load_api_config(service: str, *, base_url_name: str | None = None,
                    config_path: str | Path | None = None) -> dict[str, str]:
    """Load one key/URL mapping without reading environment variables.

    A different base_url_name can reuse a service key with another API style,
    e.g. openrouter + openrouter_anthropic. Never include secret values in errors.
    An explicit relative config_path is relative to the caller's working directory.
    """
    path, data = _read_config(config_path)
    if not isinstance(data, dict) or not all(isinstance(data.get(name), dict) for name in ("api_key", "base_url")):
        raise ValueError(f"{path} must contain api_key and base_url objects")
    url_name = base_url_name or service
    key = data["api_key"].get(service)
    url = data["base_url"].get(url_name)
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"Fill api_key.{service} in {path}")
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"Fill base_url.{url_name} in {path}")
    try:
        parsed = urlsplit(url.strip())
    except ValueError as error:
        raise ValueError(f"Invalid base_url.{url_name} in {path}") from error
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"base_url.{url_name} must be an http(s) URL in {path}")
    return {"api_key": key.strip(), "base_url": url.strip()}


def load_model_path(model_name: str, *, config_path: str | Path | None = None) -> str:
    """Look up only the selected model; relative checkpoints are beside config."""
    path, data = _read_config(config_path)
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Select a nonempty model name in MODEL_LIST")
    if not isinstance(data, dict) or not isinstance(data.get("local_models"), dict):
        raise ValueError(f"{path} must contain a local_models object mapping model names to paths")
    model_path = data["local_models"].get(model_name)
    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError(f"Fill local_models.{model_name} in {path} with a local checkpoint directory")
    checkpoint = Path(model_path.strip())
    if not checkpoint.is_absolute():
        checkpoint = path.resolve().parent / checkpoint
    return str(checkpoint.resolve())
