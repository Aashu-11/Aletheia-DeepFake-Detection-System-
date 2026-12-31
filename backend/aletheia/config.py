"""Runtime settings. Every value can be overridden with an ALETHEIA_ environment variable."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALETHEIA_", env_file=ROOT / ".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    model_dir: Path = ROOT / "models"
    web_dir: Path = ROOT.parent / "web" / "dist"
    database_url: str | None = None
    device: str = "auto"
    host: str = "127.0.0.1"
    port: int = 8420
    secure_cookies: bool = False

    session_hours: int = 10
    max_failed_logins: int = 5
    lockout_minutes: int = 15

    max_upload_mb: int = 500
    max_media_seconds: int = 600
    max_image_pixels: int = 60_000_000
    max_text_chars: int = 200_000

    run_timeout_seconds: int = 900
    heartbeat_seconds: int = 5
    worker_lost_seconds: int = 60
    max_infrastructure_retries: int = 1

    whisper_model: str = "whisper"
    llm_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3.5:4b"
    llm_enabled: bool = True
    llm_timeout_seconds: int = 120

    @property
    def db_url(self) -> str:
        return self.database_url or f"sqlite:///{(self.data_dir / 'aletheia.db').as_posix()}"

    @property
    def evidence_dir(self) -> Path:
        return self.data_dir / "evidence"

    @property
    def artifact_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def report_dir(self) -> Path:
        return self.data_dir / "reports"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.evidence_dir, self.artifact_dir, self.report_dir, self.data_dir / "quarantine"):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
