#!/usr/bin/env python3
"""Stage-3 report tooling: collect results from Spark, render plan §9 rows + plots.

Grounded contracts (verified against the harness writer, experiments/scale_parity.py):
  <tag>/scale_parity_results.json  keys: arm, seed, steps, group_size, parameters,
      param_pin{count,target,deviation,within_tolerance}, intermediate_size,
      vocab_size, block_bytes, batch_size, grad_accum, bytes_per_step,
      learning_rate, weight_decay, warmup_steps, optimizer, elapsed_seconds,
      seconds_per_step, bytes_per_second, peak_memory_gib,
      heldout{fineweb{bpb,windows,scored_bytes}, suffix{suffix_correct,
      suffix_total,suffix_accuracy}, [c4{...}]},
      trajectory, device, python, torch, transformers, output_dir
  <tag>/trajectory.jsonl           one {"step","bpb","scored_bytes"} per line
  <tag>/scale_parity_samples.json  greedy report samples (--sample mode; optional)
  gate_a.json                      Gate A verdict (winning_g, gate_a_pass, phase_c)
  s3-summary.log                   "[s3] <ISO> START <tag> ..." / "END <tag> rc=N"

Run tags (launch_s3_full.sh / launch_s3_merged.sh):
  Phase A (superseded first pass, 2,000 steps):
    pixel-g3 pixel-g4 pixel-g6 pixel-g8 pixel-g12 byte bpe
  Phase B (superseded first pass, 12,000 steps):
    pb-pixel-g3 pb-pixel-g{4,6,8,12} pb-byte pb-bpe
  Phase E1 (merged 1-epoch sweep, 38,744 steps — reuses the Phase A tags):
    pixel-g3 pixel-g4 pixel-g6 pixel-g8 pixel-g12 byte bpe
  Phase C (operator-triggered): pc-* tags, if launched

The merged sweep renders into a FRESH output dir so the first-pass staged
artifacts stay intact as an audit trail:
  python experiments/stage3_report.py all --out experiments/stage3_e1

trajectory.jsonl is an append-only audit trail (never truncated by the
harness), so a restarted arm carries stale records from killed attempts
prepended to the current run's curve. render() dedupes by keeping the LAST
record per step (see dedupe_trajectory) — files are never truncated mid-run.

Usage:
  python experiments/stage3_report.py collect          # scp artifacts from Spark
  python experiments/stage3_report.py render           # parse staged -> rows/plots
  python experiments/stage3_report.py all              # collect + render

No credentials: Spark uses key auth. Checkpoints/model weights are NEVER pulled.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_HOST = "seanbailey@192.168.0.53"
DEFAULT_REMOTE = "~/pixel-runs/group-size"
DEFAULT_OUT = Path(__file__).resolve().parent / "stage3"

PHASE_A_TAGS = ["pixel-g3", "pixel-g4", "pixel-g6", "pixel-g8",
                "pixel-g12", "byte", "bpe"]
PHASE_B_TAGS = ["pb-pixel-g3", "pb-pixel-g4", "pb-pixel-g6", "pb-pixel-g8",
                "pb-pixel-g12", "pb-byte", "pb-bpe"]
# Merged 1-epoch sweep: 1 epoch = ceil(309,951 train windows / 8 windows
# per step) = 38,744 steps. The sweep reuses the Phase A tags, so rows are
# labelled 'E1' by step count, not by tag prefix.
MERGED_SWEEP_STEPS = 38744
# Per-arm files worth pulling (checkpoints deliberately excluded).
ARM_FILES = ["scale_parity_results.json", "trajectory.jsonl",
             "scale_parity_samples.json"]
ROOT_FILES = ["gate_a.json", "s3-summary.log"]

SUMMARY_RE = re.compile(
    r"^\[s3\] (?P<ts>\S+) (?P<event>START|END|SKIP|ABORT:?) (?P<tag>\S+)")
END_RC_RE = re.compile(r"rc=(\d+)")


# --------------------------------------------------------------------- collect

def scp_file(host: str, remote: str, local: Path) -> bool:
    """Pull one file; True on success, False when absent/unreachable."""
    local.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
           f"{host}:{remote}", str(local)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=120)
    except subprocess.TimeoutExpired:
        return False
    if result.returncode != 0:
        local.unlink(missing_ok=True)  # never leave a truncated file behind
        return False
    return True


def collect(host: str, remote: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    landed, missing = [], []
    for tag in PHASE_A_TAGS + PHASE_B_TAGS:
        for name in ARM_FILES:
            ok = scp_file(host, f"{remote}/{tag}/{name}", out / tag / name)
            (landed if ok else missing).append(f"{tag}/{name}")
    for name in ROOT_FILES:
        ok = scp_file(host, f"{remote}/{name}", out / name)
        (landed if ok else missing).append(name)
    print(f"collected {len(landed)} file(s), {len(missing)} absent/not-yet:")
    for item in landed:
        print(f"  + {item}")
    for item in missing:
        print(f"  - {item}")


# ---------------------------------------------------------------------- parse

def parse_summary_log(path: Path) -> dict:
    """tag -> {started, ended, rc} from s3-summary.log (audit trail)."""
    events: dict = {}
    if not path.exists():
        return events
    for line in path.read_text(errors="replace").splitlines():
        match = SUMMARY_RE.match(line.strip())
        if not match:
            continue
        tag = match.group("tag")
        entry = events.setdefault(tag, {})
        if match.group("event") == "START":
            entry["started"] = match.group("ts")
        elif match.group("event") == "END":
            entry["ended"] = match.group("ts")
            rc = END_RC_RE.search(line)
            entry["rc"] = int(rc.group(1)) if rc else None
    return events


def phase_of(tag: str, steps: int | None = None) -> str:
    if tag.startswith("pb-"):
        return "B"
    if tag.startswith("pc-"):
        return "C"
    if steps == MERGED_SWEEP_STEPS:
        return "E1"  # merged 1-epoch sweep (reuses Phase A tags)
    return "A"


def dedupe_trajectory(points: list[dict]) -> list[dict]:
    """Keep the LAST record per step; return points sorted by step.

    trajectory.jsonl is an append-only audit trail (the harness never
    truncates it), so a restarted arm carries stale records from killed
    attempts prepended to the current run's curve. Every run restarts from
    step 0 with strictly increasing steps, and the final successful run
    reaches the furthest step, so the last record at any step always belongs
    to the final run. Dedupe at read time; never truncate the file mid-run.
    """
    last: dict[int, dict] = {}
    for point in points:
        last[int(point["step"])] = point
    return [last[step] for step in sorted(last)]


def fmt_started(iso: str | None, fallback_mtime: datetime) -> str:
    if iso:
        try:
            return datetime.fromisoformat(iso).strftime("%b %d %H:%M")
        except ValueError:
            pass
    return "~" + fallback_mtime.strftime("%b %d %H:%M")


def build_row(tag: str, report: dict, events: dict) -> dict:
    heldout = report.get("heldout") or {}
    fineweb = heldout.get("fineweb") or {}
    c4 = heldout.get("c4") or {}
    suffix = heldout.get("suffix") or {}
    pin = report.get("param_pin") or {}
    event = events.get(tag, {})
    row = {
        "phase": phase_of(tag, report.get("steps")),
        "run": tag,
        "arm": report.get("arm", "?"),
        "G": report.get("group_size", "?"),
        "seed": report.get("seed", "?"),
        "steps": report.get("steps", "?"),
        "params": report.get("parameters"),
        "bpb_fw": fineweb.get("bpb"),
        "bpb_c4": c4.get("bpb"),
        "suffix": suffix.get("suffix_accuracy"),
        "s_per_step": report.get("seconds_per_step"),
        "peak_mem_gib": report.get("peak_memory_gib"),
        "bytes_per_second": report.get("bytes_per_second"),
        "intermediate": report.get("intermediate_size"),
        "vocab": report.get("vocab_size"),
        "elapsed_seconds": report.get("elapsed_seconds"),
        "pin_ok": bool(pin.get("within_tolerance", True)),
        "pin_deviation": pin.get("deviation"),
        "started": event.get("started"),
        "rc": event.get("rc", 0),
    }
    return row


def markdown_row(row: dict, started_str: str) -> str:
    params = f"{row['params']:,}" if row["params"] is not None else "—"
    if not row["pin_ok"]:
        params += " ⚠PIN"
    bpb_fw = f"{row['bpb_fw']:.3f}" if row["bpb_fw"] is not None else "—"
    bpb_c4 = f"{row['bpb_c4']:.3f}" if row["bpb_c4"] is not None else "—"
    suffix = (f"{100 * row['suffix']:.2f}%"
              if row["suffix"] is not None else "—")
    s_step = (f"{row['s_per_step']:.2f}"
              if row["s_per_step"] is not None else "—")
    rc = row["rc"] if row["rc"] is not None else "?"
    return (f"| {row['phase']} | {row['run']} | {row['arm']} | {row['G']} "
            f"| {row['seed']} | {row['steps']} | {params} | {bpb_fw} "
            f"| {bpb_c4} | {suffix} | {s_step} | {started_str} | {rc} |")


def render(out: Path) -> None:
    events = parse_summary_log(out / "s3-summary.log")
    rows: list[dict] = []
    trajectories: dict = {}
    order = {tag: i for i, tag in enumerate(PHASE_A_TAGS + PHASE_B_TAGS)}
    for tag_dir in sorted(out.iterdir(),
                          key=lambda p: order.get(p.name, 999)):
        results = tag_dir / "scale_parity_results.json"
        if not tag_dir.is_dir() or not results.exists():
            continue
        try:
            report = json.loads(results.read_text())
        except json.JSONDecodeError as exc:
            print(f"WARN: {results} unparseable: {exc}", file=sys.stderr)
            continue
        row = build_row(tag_dir.name, report, events)
        if not row["pin_ok"]:
            print(f"WARN: PIN VIOLATION {tag_dir.name}: {report.get('param_pin')}",
                  file=sys.stderr)
        rows.append(row)
        traj = tag_dir / "trajectory.jsonl"
        if traj.exists():
            points = [json.loads(line)
                      for line in traj.read_text().splitlines()
                      if line.strip()]
            trajectories[tag_dir.name] = dedupe_trajectory(points)
    gate_a = None
    gate_path = out / "gate_a.json"
    if gate_path.exists():
        gate_a = json.loads(gate_path.read_text())

    # ---- §9 markdown rows -------------------------------------------------
    header = ("| phase | run | arm | G | seed | steps | params | bpb FW "
              "| bpb C4 | suffix | s/step | started | rc |")
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for row in rows:
        started_str = fmt_started(row["started"],
                                  datetime.fromtimestamp(
                                      (out / row["run"] / "scale_parity_results.json")
                                      .stat().st_mtime))
        lines.append(markdown_row(row, started_str))
    body = "\n".join(lines) if rows else (
        f"{header}\n{sep}\n| — | — | — | — | — | — | — | — | — | — | — | — | — |")
    (out / "section9_rows.md").write_text(body + "\n")
    print(body)

    # ---- machine-readable summary -----------------------------------------
    summary = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "gate_a": gate_a,
        "arms": {row["run"]: row for row in rows},
        "trajectories": trajectories,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(f"\nrendered {len(rows)} arm(s), {len(trajectories)} trajectory file(s)")
    if gate_a:
        print(f"gate_a: winning_g={gate_a.get('winning_g')} "
              f"gate_a_pass={gate_a.get('gate_a_pass')} "
              f"phase_c={gate_a.get('phase_c')}")

    # ---- plots (optional dependency) ---------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable — plots skipped", file=sys.stderr)
        return

    # Bar chart: FineWeb bpb per arm (group-size sweep). Includes 'E1' rows
    # (merged 1-epoch sweep) alongside any first-pass rows; title reflects
    # the actual step count present in the staged results.
    bar_rows = [r for r in rows
                if r["phase"] in ("A", "E1") and r["bpb_fw"] is not None]
    if bar_rows:
        max_steps = max((r["steps"] for r in bar_rows
                         if isinstance(r["steps"], int)), default="?")
        phases = sorted({r["phase"] for r in bar_rows})
        fig, ax = plt.subplots(figsize=(9, 4.5))
        labels = [r["run"] for r in bar_rows]
        values = [r["bpb_fw"] for r in bar_rows]
        colors = ["#d62728" if r["run"] == "pixel-g3" else "#1f77b4"
                  for r in bar_rows]
        bars = ax.bar(labels, values, color=colors)
        ax.bar_label(bars, fmt="%.3f", padding=2)
        ax.set_ylabel("held-out bits/byte (FineWeb)")
        ax.set_title(f"Stage-3 {'/'.join(phases)} — group-size sweep @ 1B, "
                     f"{max_steps:,} steps (seed 42)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "phaseA_bpb.png", dpi=150)
        plt.close(fig)
        print(f"wrote {out / 'phaseA_bpb.png'}")

    # Trajectory overlay: bpb vs step for every arm with trajectories
    # (merged sweep evaluates all arms every 2,000 steps; no pb-* filter).
    traj_rows = {name: pts for name, pts in trajectories.items() if pts}
    if traj_rows:
        fig, ax = plt.subplots(figsize=(9, 5))
        max_step = 0
        for name in sorted(traj_rows):
            pts = sorted(traj_rows[name], key=lambda p: p["step"])
            max_step = max(max_step, int(pts[-1]["step"]))
            ax.plot([p["step"] for p in pts], [p["bpb"] for p in pts],
                    marker="o", label=name)
        ax.set_xlabel("step")
        ax.set_ylabel("held-out bits/byte (FineWeb)")
        ax.set_title(f"Stage-3 trajectories @ 1B — eval every 2,000 steps, "
                     f"up to {max_step:,} steps")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "trajectory_phaseB.png", dpi=150)
        plt.close(fig)
        print(f"wrote {out / 'trajectory_phaseB.png'}")


# ----------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["collect", "render", "all"])
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--remote", default=DEFAULT_REMOTE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.mode in ("collect", "all"):
        collect(args.host, args.remote, args.out)
    if args.mode in ("render", "all"):
        render(args.out)


if __name__ == "__main__":
    main()