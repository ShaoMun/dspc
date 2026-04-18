#!/usr/bin/env python3
"""
Analyze benchmark_results.csv and generate:
  - enriched summary CSV with repeat statistics, speedup, efficiency, and WCSS drift
  - self-contained HTML dashboard with a summary table and SVG bar charts

Usage:
  scripts/analyze_benchmarks.py benchmark_results.csv results
"""

from __future__ import annotations

import csv
import html
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value else 0.0


def as_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    return int(value) if value else 0


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return [row for row in reader if row.get("implementation")]


def detail_label(row: dict[str, object]) -> str:
    parts = [str(row["implementation"])]
    if row.get("schedule_mode"):
        parts.append(str(row["schedule_mode"]))
    if row.get("partition_mode"):
        parts.append(str(row["partition_mode"]))
    if row.get("sync_mode"):
        parts.append(str(row["sync_mode"]))
    if row.get("centroid_cache_mode"):
        parts.append(str(row["centroid_cache_mode"]))
    workers = int(row["workers"])
    if workers:
        parts.append(f"{workers}w")
    return "-".join(parts)


def aggregate(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (
            row["implementation"],
            row["label"],
            row["dataset_mode"],
            as_int(row, "points"),
            as_int(row, "dims"),
            as_int(row, "clusters"),
            as_int(row, "max_iterations"),
            as_int(row, "workers"),
            row.get("init_mode", ""),
            row.get("schedule_mode", ""),
            row.get("partition_mode", ""),
            row.get("sync_mode", ""),
            row.get("centroid_cache_mode", ""),
            as_int(row, "block_size"),
            as_int(row, "points_per_thread"),
        )
        grouped[key].append(row)

    baseline_by_problem: dict[tuple[object, ...], dict[str, float]] = {}
    sequential_groups: dict[tuple[object, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["implementation"] == "sequential":
            problem_key = (
                row["dataset_mode"],
                as_int(row, "points"),
                as_int(row, "dims"),
                as_int(row, "clusters"),
                as_int(row, "max_iterations"),
                row.get("init_mode", ""),
            )
            sequential_groups[problem_key].append(row)

    for key, group in sequential_groups.items():
        baseline_by_problem[key] = {
            "elapsed_mean": mean([as_float(row, "elapsed_seconds") for row in group]),
            "wcss_mean": mean([as_float(row, "wcss") for row in group]),
        }

    summaries: list[dict[str, object]] = []
    for key, group in grouped.items():
        (
            implementation,
            label,
            dataset_mode,
            points,
            dims,
            clusters,
            max_iterations,
            workers,
            init_mode,
            schedule_mode,
            partition_mode,
            sync_mode,
            centroid_cache_mode,
            block_size,
            points_per_thread,
        ) = key

        elapsed_values = [as_float(row, "elapsed_seconds") for row in group]
        compute_values = [as_float(row, "compute_seconds") for row in group]
        comm_values = [as_float(row, "comm_seconds") for row in group]
        throughput_values = [as_float(row, "points_per_second") for row in group]
        wcss_values = [as_float(row, "wcss") for row in group]
        shift_values = [as_float(row, "centroid_shift") for row in group]
        iteration_values = [as_float(row, "actual_iterations") for row in group]

        elapsed_mean = mean(elapsed_values)
        problem_key = (dataset_mode, points, dims, clusters, max_iterations, init_mode)
        baseline = baseline_by_problem.get(problem_key, {"elapsed_mean": 0.0, "wcss_mean": 0.0})
        if implementation == "sequential":
            speedup = 1.0
        else:
            speedup = baseline["elapsed_mean"] / elapsed_mean if elapsed_mean > 0.0 else 0.0
        efficiency = speedup / workers if workers > 0 else 0.0

        row: dict[str, object] = {
            "implementation": implementation,
            "label": label,
            "implementation_detail": "",
            "dataset_mode": dataset_mode,
            "points": points,
            "dims": dims,
            "clusters": clusters,
            "max_iterations": max_iterations,
            "workers": workers,
            "repeat_count": len(group),
            "actual_iterations_mean": mean(iteration_values),
            "elapsed_mean": elapsed_mean,
            "elapsed_stdev": stdev(elapsed_values),
            "compute_mean": mean(compute_values),
            "comm_mean": mean(comm_values),
            "points_per_second_mean": mean(throughput_values),
            "wcss_mean": mean(wcss_values),
            "centroid_shift_mean": mean(shift_values),
            "speedup_vs_sequential": speedup,
            "efficiency": efficiency,
            "wcss_delta_vs_sequential": mean(wcss_values) - baseline["wcss_mean"],
            "init_mode": init_mode,
            "schedule_mode": schedule_mode,
            "partition_mode": partition_mode,
            "sync_mode": sync_mode,
            "centroid_cache_mode": centroid_cache_mode,
            "block_size": block_size,
            "points_per_thread": points_per_thread,
        }
        row["implementation_detail"] = detail_label(row)
        summaries.append(row)

    return sorted(
        summaries,
        key=lambda item: (
            int(item["points"]),
            str(item["implementation"]),
            str(item["label"]),
        ),
    )


def write_summary_csv(path: Path, summaries: list[dict[str, object]]) -> None:
    fieldnames = [
        "implementation",
        "label",
        "implementation_detail",
        "dataset_mode",
        "points",
        "dims",
        "clusters",
        "max_iterations",
        "workers",
        "repeat_count",
        "actual_iterations_mean",
        "elapsed_mean",
        "elapsed_stdev",
        "compute_mean",
        "comm_mean",
        "points_per_second_mean",
        "wcss_mean",
        "centroid_shift_mean",
        "speedup_vs_sequential",
        "efficiency",
        "wcss_delta_vs_sequential",
        "init_mode",
        "schedule_mode",
        "partition_mode",
        "sync_mode",
        "centroid_cache_mode",
        "block_size",
        "points_per_thread",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)


def fmt(value: object, digits: int = 3) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def svg_bar_chart(title: str, rows: list[dict[str, object]], metric: str, unit: str = "") -> str:
    if not rows:
        return "<p>No data available.</p>"

    width = 920
    row_h = 30
    left = 280
    right = 24
    top = 44
    height = top + row_h * len(rows) + 24
    max_value = max(float(row[metric]) for row in rows) or 1.0

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<text x="0" y="22" class="chart-title">{html.escape(title)}</text>',
    ]
    for index, row in enumerate(rows):
        y = top + index * row_h
        value = float(row[metric])
        bar_w = (width - left - right) * value / max_value
        label = f'{row["implementation_detail"]} | {row["points"]} points'
        parts.append(f'<text x="0" y="{y + 18}" class="axis-label">{html.escape(label)}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bar_w:.2f}" height="20" rx="4" class="bar"></rect>')
        parts.append(f'<text x="{left + bar_w + 8:.2f}" y="{y + 16}" class="value-label">{fmt(value)}{unit}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def write_dashboard(path: Path, summaries: list[dict[str, object]]) -> None:
    if summaries:
        largest_points = max(int(row["points"]) for row in summaries)
        display_rows = [row for row in summaries if int(row["points"]) == largest_points]
    else:
        display_rows = []

    speedup_rows = sorted(
        display_rows,
        key=lambda row: float(row["speedup_vs_sequential"]),
        reverse=True,
    )[:12]
    throughput_rows = sorted(
        display_rows,
        key=lambda row: float(row["points_per_second_mean"]),
        reverse=True,
    )[:12]

    table_rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(str(row['implementation_detail']))}</td>"
        f"<td>{row['points']}</td>"
        f"<td>{row['workers']}</td>"
        f"<td>{row['repeat_count']}</td>"
        f"<td>{fmt(row['elapsed_mean'], 6)}</td>"
        f"<td>{fmt(row['elapsed_stdev'], 6)}</td>"
        f"<td>{fmt(row['points_per_second_mean'], 0)}</td>"
        f"<td>{fmt(row['wcss_mean'], 3)}</td>"
        f"<td>{fmt(row['speedup_vs_sequential'], 2)}x</td>"
        f"<td>{fmt(row['efficiency'], 2)}</td>"
        f"<td>{fmt(row['wcss_delta_vs_sequential'], 3)}</td>"
        "</tr>"
        for row in summaries
    )

    content = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>K-Means Benchmark Dashboard</title>
  <style>
    :root {{
      --bg: #f5f2ea;
      --panel: #ffffff;
      --ink: #1f2328;
      --muted: #586069;
      --line: #d0d7de;
      --accent: #0f766e;
      --accent-2: #b45309;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
    }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px 18px 44px; }}
    section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 20px;
      margin-bottom: 20px;
      box-shadow: 0 14px 30px rgba(15, 23, 42, 0.06);
    }}
    h1, h2 {{ margin: 0 0 12px; }}
    p {{ color: var(--muted); max-width: 860px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      text-align: left;
    }}
    th {{ color: var(--muted); font-weight: 600; }}
    .chart-title {{ fill: var(--ink); font-size: 16px; font-weight: 700; }}
    .axis-label {{ fill: var(--muted); font-size: 12px; }}
    .value-label {{ fill: var(--ink); font-size: 12px; }}
    .bar {{ fill: var(--accent); }}
  </style>
</head>
<body>
  <main>
    <section>
      <h1>K-Means Benchmark Summary</h1>
      <p>
        This dashboard summarizes repeated benchmark runs across sequential, OpenMP, MPI, and CUDA implementations.
        Speedup is calculated relative to the sequential baseline with the same dataset size, dimensionality, cluster count,
        iteration cap, and initialization mode.
      </p>
    </section>
    <section>
      <h2>Largest Workload Speedup</h2>
      {svg_bar_chart("Speedup vs Sequential", speedup_rows, "speedup_vs_sequential", "x")}
    </section>
    <section>
      <h2>Largest Workload Throughput</h2>
      {svg_bar_chart("Points per Second", throughput_rows, "points_per_second_mean")}
    </section>
    <section>
      <h2>Detailed Summary</h2>
      <table>
        <thead>
          <tr>
            <th>Implementation</th>
            <th>Points</th>
            <th>Workers</th>
            <th>Repeats</th>
            <th>Elapsed Mean (s)</th>
            <th>Elapsed Stdev (s)</th>
            <th>Points/s</th>
            <th>WCSS</th>
            <th>Speedup</th>
            <th>Efficiency</th>
            <th>WCSS Delta</th>
          </tr>
        </thead>
        <tbody>
          {table_rows}
        </tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""

    path.write_text(content)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("Usage: analyze_benchmarks.py <benchmark_results.csv> <output_dir>", file=sys.stderr)
        return 1

    input_path = Path(argv[1])
    output_dir = Path(argv[2])
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(input_path)
    summaries = aggregate(rows)

    summary_path = output_dir / "benchmark_summary.csv"
    dashboard_path = output_dir / "benchmark_dashboard.html"

    write_summary_csv(summary_path, summaries)
    write_dashboard(dashboard_path, summaries)

    print(f"wrote {summary_path}")
    print(f"wrote {dashboard_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
