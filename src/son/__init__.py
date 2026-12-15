"""Clean-room dual-mode medical companion & closed-loop synthesis core."""

from son.config import RuntimeMode, SonConfig, load_config
from son.paths import (
    approvals_path,
    cache_dir,
    cron_store_path,
    ephemeral_case_home,
    get_son_home,
    memories_dir,
    scoped_home,
    set_son_home,
    skills_dir,
    state_db_path,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RuntimeMode",
    "SonConfig",
    "load_config",
    "get_son_home",
    "set_son_home",
    "scoped_home",
    "ephemeral_case_home",
    "state_db_path",
    "memories_dir",
    "skills_dir",
    "approvals_path",
    "cron_store_path",
    "cache_dir",
]
