import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("RIA_DATA_DIR", ROOT / "data")).resolve())
    model_dir: Path = field(default_factory=lambda: Path(os.getenv("RIA_MODEL_DIR", ROOT / "models")).resolve())
    token: str = field(default_factory=lambda: os.getenv("RIA_ADMIN_TOKEN", ""))
    youtube_key: str = field(default_factory=lambda: os.getenv("YOUTUBE_API_KEY", ""))
    secure_cookie: bool = field(default_factory=lambda: os.getenv("RIA_SECURE_COOKIE", "true").lower() == "true")
    max_texts: int = field(default_factory=lambda: int(os.getenv("RIA_MAX_TEXTS", "2000")))
    max_queue: int = field(default_factory=lambda: int(os.getenv("RIA_MAX_QUEUE", "50")))
    youtube_budget: int = field(default_factory=lambda: int(os.getenv("RIA_YOUTUBE_DAILY_BUDGET", "8000")))
    threads: int = field(default_factory=lambda: int(os.getenv("RIA_CPU_THREADS", "3")))
    job_stall_seconds: int = field(default_factory=lambda: int(os.getenv("RIA_JOB_STALL_MINUTES", "10")) * 60)

    def __post_init__(self):
        if not 1 <= self.max_texts <= 100000 or not 1 <= self.max_queue <= 1000:
            raise ValueError("Invalid resource limits")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    @property
    def database(self):
        return self.data_dir / "reviewai.sqlite3"
