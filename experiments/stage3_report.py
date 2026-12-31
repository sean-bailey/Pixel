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

Run tags (launch_s3_full.sh):
  Phase A: pixel-g3 pixel-g4 pixel-g6 pixel-g8 pixel-g12 byte bpe
  Phase B: pb-pixel-g3 pb-pixel-g{4,6,8,12} pb-byte pb-bpe
  Phase C (operator-triggered): pc-* tags, if launched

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


def phase_of(tag: str) -> str:
    if tag.startswith("pb-"):
        return "B"
    if tag.startswith("pc-"):
        return "C"
    return "A"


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
        "phase": phase_of(tag),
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
            trajectories[tag_dir.name] = [
                json.loads(line) for line in traj.read_text().splitlines()
                if line.strip()]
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

    # Phase A bar chart: FineWeb bpb per arm
    phase_a = [r for r in rows if r["phase"] == "A" and r["bpb_fw"] is not None]
    if phase_a:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        labels = [r["run"] for r in phase_a]
        values = [r["bpb_fw"] for r in phase_a]
        colors = ["#d62728" if r["run"] == "pixel-g3" else "#1f77b4"
                  for r in phase_a]
        bars = ax.bar(labels, values, color=colors)
        ax.bar_label(bars, fmt="%.3f", padding=2)
        ax.set_ylabel("held-out bits/byte (FineWeb)")
        ax.set_title("Stage-3 Phase A — group-size sweep @ 1B, 2,000 steps "
                     "(seed 42, steps-matched)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "phaseA_bpb.png", dpi=150)
        plt.close(fig)
        print(f"wrote {out / 'phaseA_bpb.png'}")

    # Phase B trajectory overlay: bpb vs step
    traj_rows = {name: pts for name, pts in trajectories.items()
                 if name.startswith("pb-") and pts}
    if traj_rows:
        fig, ax = plt.subplots(figsize=(9, 5))
        for name in sorted(traj_rows):
            pts = sorted(traj_rows[name], key=lambda p: p["step"])
            ax.plot([p["step"] for p in pts], [p["bpb"] for p in pts],
                    marker="o", label=name)
        ax.set_xlabel("step")
        ax.set_ylabel("held-out bits/byte (FineWeb)")
        ax.set_title("Stage-3 Phase B — catch-up trajectories @ 1B, "
                     "12,000 steps (eval every 2,000)")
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