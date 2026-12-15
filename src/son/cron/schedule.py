"""Pure-Python 5-field cron expression parser and matcher."""

from __future__ import annotations

from datetime import datetime


def _parse_field(expr: str, min_val: int, max_val: int, *, sunday_seven: bool = False) -> set[int]:
    values: set[int] = set()
    for part in expr.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty cron field token in {expr!r}")
        step = 1
        if "/" in token:
            base, step_str = token.split("/", 1)
            step = int(step_str)
            if step <= 0:
                raise ValueError(f"Cron step must be > 0, got {step}")
        else:
            base = token

        if base == "*":
            start, end = min_val, max_val
        elif "-" in base:
            s_str, e_str = base.split("-", 1)
            start, end = int(s_str), int(e_str)
        else:
            single = int(base)
            start, end = single, single

        if start < min_val or end > max_val or start > end:
            raise ValueError(f"Cron value out of range [{min_val},{max_val}]: {token!r}")
        raw_vals = range(start, end + 1, step)
        if sunday_seven:
            values.update(0 if v == 7 else v for v in raw_vals)
        else:
            values.update(raw_vals)
    return values


def matches_cron(expr: str, dt: datetime) -> bool:
    """Return True if *dt* matches standard 5-field cron expression ``m h dom mon dow``."""
    fields = expr.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Expected 5 cron fields, got {len(fields)}: {expr!r}")
    mins = _parse_field(fields[0], 0, 59)
    hours = _parse_field(fields[1], 0, 23)
    doms = _parse_field(fields[2], 1, 31)
    months = _parse_field(fields[3], 1, 12)
    dows = _parse_field(fields[4], 0, 7, sunday_seven=True)

    cron_dow = (dt.weekday() + 1) % 7  # 0=Sunday, 1=Monday..6=Saturday
    return (
        dt.minute in mins
        and dt.hour in hours
        and dt.day in doms
        and dt.month in months
        and cron_dow in dows
    )
