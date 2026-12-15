"""File operations package."""

from son.tools.file_ops.fuzzy_match import MatchResult, find_best_match
from son.tools.file_ops.patch import apply_patch, post_write_lint
from son.tools.file_ops.paths import BINARY_EXTENSIONS, ReadTracker, is_binary_file, resolve_workspace_path
from son.tools.file_ops.search import read_file_lines, search_files_structured
from son.tools.file_ops.tool import register_file_tools

__all__ = [
    "BINARY_EXTENSIONS",
    "ReadTracker",
    "is_binary_file",
    "resolve_workspace_path",
    "MatchResult",
    "find_best_match",
    "apply_patch",
    "post_write_lint",
    "read_file_lines",
    "search_files_structured",
    "register_file_tools",
]
