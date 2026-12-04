"""Pure-Python SVG chart generator for evaluation reports (headless & dependency-free)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import html


PALETTE = [
    "#0f766e",  # teal
    "#2563eb",  # blue
    "#d97706",  # amber
    "#dc2626",  # red
    "#7c3aed",  # violet
    "#059669",  # emerald
]


def _svg_header(width: int, height: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{html.escape(title)}">',
        '  <style>text { font-family: system-ui, -apple-system, sans-serif; fill: #1f2937; } .axis { stroke: #9ca3af; stroke-width: 1; } .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; } .title { font-size: 15px; font-weight: 600; } .label { font-size: 11px; fill: #4b5563; } .legend { font-size: 11px; }</style>',
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="24" y="28" class="title">{html.escape(title)}</text>',
    ]


def write_line_chart_svg(
    out_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    series: Sequence[Tuple[str, Sequence[Tuple[float, float]]]],
    x_range: Tuple[float, float] = (0.0, 1.0),
    y_range: Tuple[float, float] = (0.0, 1.0),
    diagonal: bool = False,
) -> None:
    width, height = 760, 440
    left, top, right, bottom = 68, 52, 230, 56
    pw = width - left - right
    ph = height - top - bottom

    x0, x1 = x_range
    y0, y1 = y_range
    sx = lambda v: left + ((v - x0) / max(1e-9, x1 - x0)) * pw
    sy = lambda v: top + ph - ((v - y0) / max(1e-9, y1 - y0)) * ph

    lines = _svg_header(width, height, title)
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gx = left + tick * pw
        gy = top + (1.0 - tick) * ph
        lines.append(f'  <line x1="{left}" y1="{gy:.1f}" x2="{left + pw}" y2="{gy:.1f}" class="grid"/>')
        lines.append(f'  <line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + ph}" class="grid"/>')
        xv = x0 + tick * (x1 - x0)
        yv = y0 + tick * (y1 - y0)
        lines.append(f'  <text x="{gx:.1f}" y="{top + ph + 18}" text-anchor="middle" class="label">{xv:.2f}</text>')
        lines.append(f'  <text x="{left - 8}" y="{gy + 4:.1f}" text-anchor="end" class="label">{yv:.2f}</text>')

    lines.append(f'  <rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" class="axis"/>')
    lines.append(f'  <text x="{left + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" class="label">{html.escape(x_label)}</text>')
    lines.append(f'  <text x="18" y="{top + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {top + ph / 2:.1f})" class="label">{html.escape(y_label)}</text>')

    if diagonal:
        lines.append(
            f'  <line x1="{sx(x0):.1f}" y1="{sy(y0):.1f}" x2="{sx(x1):.1f}" y2="{sy(y1):.1f}" '
            'stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="5,4"/>'
        )

    for idx, (name, pts) in enumerate(series):
        if not pts:
            continue
        color = PALETTE[idx % len(PALETTE)]
        path_pts = " ".join(f"{sx(float(px)):.1f},{sy(float(py)):.1f}" for px, py in pts)
        lines.append(f'  <polyline fill="none" stroke="{color}" stroke-width="2.2" points="{path_pts}"/>')
        ly = top + 14 + idx * 22
        lx = left + pw + 16
        lines.append(f'  <line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{color}" stroke-width="2.5"/>')
        lines.append(f'  <text x="{lx + 24}" y="{ly}" class="legend">{html.escape(name)}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_score_histograms_svg(
    out_path: Path,
    histograms: Dict[str, List[Dict[str, Any]]],
) -> None:
    width, height = 760, 440
    left, top, right, bottom = 68, 52, 230, 62
    pw = width - left - right
    ph = height - top - bottom

    max_count = max(
        1,
        *(int(bin_item["count"]) for bins in histograms.values() for bin_item in bins),
    )
    n_bins = 10
    n_series = max(1, len(histograms))
    group_w = pw / n_bins
    bar_w = max(3.0, (group_w - 6.0) / n_series)

    lines = _svg_header(width, height, "Test Set Probability Score Histograms (0.0 - 1.0)")
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gy = top + (1.0 - frac) * ph
        lines.append(f'  <line x1="{left}" y1="{gy:.1f}" x2="{left + pw}" y2="{gy:.1f}" class="grid"/>')
        lines.append(f'  <text x="{left - 8}" y="{gy + 4:.1f}" text-anchor="end" class="label">{int(round(frac * max_count))}</text>')

    for b_idx in range(n_bins):
        bx = left + b_idx * group_w + group_w / 2.0
        lines.append(f'  <text x="{bx:.1f}" y="{top + ph + 18}" text-anchor="middle" class="label">0.{b_idx}</text>')

    for s_idx, (name, bins) in enumerate(histograms.items()):
        color = PALETTE[s_idx % len(PALETTE)]
        for b_idx, b in enumerate(bins[:n_bins]):
            cnt = int(b["count"])
            bh = (cnt / max_count) * ph
            x = left + b_idx * group_w + 3.0 + s_idx * bar_w
            y = top + ph - bh
            lines.append(f'  <rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 1:.1f}" height="{bh:.1f}" fill="{color}" opacity="0.88"/>')
        ly = top + 14 + s_idx * 22
        lx = left + pw + 16
        lines.append(f'  <rect x="{lx}" y="{ly - 10}" width="12" height="10" fill="{color}"/>')
        lines.append(f'  <text x="{lx + 18}" y="{ly}" class="legend">{html.escape(name)}</text>')

    lines.append(f'  <rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" class="axis"/>')
    lines.append(f'  <text x="{left + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" class="label">Predicted Probability Bin</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_depth_ablation_svg(out_path: Path, depth_rows: Sequence[Dict[str, Any]]) -> None:
    pts_roc = [(float(r["num_layers"]), float(r["roc_auc"])) for r in depth_rows]
    pts_pr = [(float(r["num_layers"]), float(r["pr_auc"])) for r in depth_rows]
    pts_f1 = [(float(r["num_layers"]), float(r["f1"])) for r in depth_rows]
    min_y = max(0.4, min(min(p[1] for p in pts_roc + pts_pr + pts_f1) - 0.05, 0.9))
    write_line_chart_svg(
        out_path=out_path,
        title="GNN Depth Ablation (1 vs 2 vs 3 vs 4 Message-Passing Layers)",
        x_label="Number of Message-Passing Layers (hops)",
        y_label="Held-Out Test Metric",
        series=[
            ("ROC-AUC", pts_roc),
            ("PR-AUC", pts_pr),
            ("F1 Score", pts_f1),
        ],
        x_range=(1.0, 4.0),
        y_range=(round(min_y, 2), 1.0),
        diagonal=False,
    )
