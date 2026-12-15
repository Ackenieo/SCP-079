"""Module entrypoint so ``python -m son`` invokes the CLI."""

from __future__ import annotations

from son.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
