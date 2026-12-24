"""Export and reporting (Module 7)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def export_dataframe(df: pd.DataFrame, path: str | Path) -> Path:
    """Export *df* to CSV (creating parent directories)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Exported %d rows to %s", len(df), path)
    return path


def generate_summary_report(stats: dict, findings: list[str],
                            charts: list[Path] | list[str],
                            output_path: str | Path) -> Path:
    """Write a Markdown summary report with stats, findings and chart list."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Amazon Review Intelligence - Summary Report", "",
             "## Overall statistics", ""]
    for key, value in stats.items():
        lines.append(f"- **{key}**: {value}")
    lines += ["", "## Key findings", ""]
    lines += [f"- {f}" for f in findings]
    lines += ["", "## Generated visualisations", ""]
    lines += [f"- `{Path(c).name}`" for c in charts]
    lines += ["", "_Generated automatically by `src/report_generator.py`. "
              "All figures are computed from the processed dataset._", ""]
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Summary report written to %s", output_path)
    return output_path
