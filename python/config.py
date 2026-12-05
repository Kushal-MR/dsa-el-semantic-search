"""Read the optional notes_config.json so ingest and the server use the same notes folder.

Example notes_config.json in the project root:

    {
      "notes_dir": "G:/Other computers/My Laptop/College Work/@@@ENGINEERING@@@/SEM 3",
      "subjects": ["ADLD", "DSA", "Math", "OS", "QCE", "BioInspired"],
      "exclude": ["DSA/EL"],
      "watch_seconds": 3
    }

subjects: only these top-level folders are read (leave out to read every folder).
exclude:  folders or files, relative to notes_dir, that are skipped.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "notes_config.json"

# Folders that hold code or tool data, never notes.
SKIP_DIRS = {"node_modules", ".git", "__pycache__", "venv", ".venv", "dist", "build"}


@dataclass
class NotesConfig:
    notes_dir: Path = PROJECT_ROOT / "Notes"
    subjects: list = None          # None means every top-level folder
    exclude: list = field(default_factory=list)
    watch_seconds: float = 3.0

    def allows(self, relative):
        """True if a path relative to notes_dir should be read."""
        parts = relative.parts
        if any(part in SKIP_DIRS or part.startswith((".", "~$")) for part in parts):
            return False
        if self.subjects is not None and (len(parts) < 2 or parts[0] not in self.subjects):
            return False
        text = relative.as_posix().lower()
        return not any(text == e or text.startswith(e + "/") for e in self._exclude)

    @property
    def _exclude(self):
        return [e.strip("/").lower() for e in self.exclude]


def load_config(path=CONFIG_PATH):
    if not Path(path).exists():
        return NotesConfig()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    config = NotesConfig()
    if data.get("notes_dir"):
        config.notes_dir = Path(data["notes_dir"])
    if data.get("subjects"):
        config.subjects = list(data["subjects"])
    config.exclude = list(data.get("exclude", []))
    config.watch_seconds = float(data.get("watch_seconds", 3))
    return config
