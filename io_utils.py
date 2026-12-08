"""Small JSON checkpoint helpers. Use one writer per output file."""
import json
import os
from pathlib import Path
import tempfile


def load_results(path: str | Path) -> list[dict]:
    """A missing checkpoint is empty; a corrupt checkpoint must be preserved."""
    path = Path(path)
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            data = json.load(stream)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid result JSON: {path}; original file preserved") from error
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError(f"Results must be a JSON list of objects: {path}; original file preserved")
    return data


def save_results(path: str | Path, records: list[dict]) -> None:
    """Flush a complete temporary JSON file, then atomically replace the target."""
    if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
        raise ValueError("Results must be a list of objects")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         prefix=f".{path.name}.", suffix=".tmp",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(records, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def append_result(path: str | Path, entry: dict) -> None:
    records = load_results(path)
    records.append(entry)
    save_results(path, records)
