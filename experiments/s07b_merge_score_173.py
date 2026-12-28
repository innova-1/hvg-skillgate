"""S07b. Audit persisted early traces and score the fixed fresh split. Run with python -B."""
import os
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from corpus import dump, hfile, read, rows
from score_replay import L, POLICIES, boot, col, measure, paired, status, threadpool_limits
from pilot48_preview import CLASSES, summarize
from trace_audit import check

OUT = ROOT / "runs" / "S07b-gpu-finish-early83"
JOB = "serverx41-20261227T224544-gate27-s07b-early83-0f5a18"
PARTS = [
    (ROOT, "prior41", 48, "serverx41-20261227T194353-gate27-replay-amx-d15a5c"),
    (ROOT, "part2", 42, "serverx41-20261227T211304-gate27-resume41-794148"),
    (OUT, "part3", 83, JOB),
]
PAIRS = [("joint", b) for b in ("natural", "vad", "transfer", "duration", "acoustic",
                                "delay16", "immediate")] + [("shared", b) for b in ("natural", "vad")]
METRICS = [
    ("stop2", 1, "stop2", "Stop ≤2s"),
    ("switched_listen2", 1, "switched_listen2", "Role switch ≤2s"),
    ("second", 1, "second", "Second turn"),
    ("backchannel_fp", 2, "force", "Backchannel FP"),
    ("background_fp", 3, "force", "Background FP"),
    ("switch2", 1, "switch2", "Switch at stop ≤2s"),
]


def validate_job():
    job = read(OUT / "run.json")
    log = (OUT / "stdout.log").read_text(encoding="utf-8")
    assert job["id"] == JOB and job["host"] == "serverx41"
    extension = (OUT / "extension.log").read_text(encoding="utf-8")
    exits = [json.loads(line) for line in extension.splitlines() if line.startswith('{"replay_pid":')]
    if job["exit"] != 0:
        assert job["exit"] == 124 and len(exits) == 1
        assert "paused only timeout wrapper " + str(job["pid"]) in extension
        assert "resuming timeout wrapper " + str(job["pid"]) in extension
    if exits:
        assert exits[0]["replay_pid"] == 3236837
        assert exits[0]["raw_wait_status"] == exits[0]["replay_exit"] == 0
    assert job["command"][-9:] == ["--modes", "early", "--batch", "1", "--limit", "83",
                                    "--skip", PARTS[0][-1], PARTS[1][-1]]
    free = int(re.search(r"^strict pre-load MiB util PIDs (\d+) 0 ''$", log, re.M)[1])
    assert free >= 21000 and "no other compute job " + job["gpu_uuid"] in log
    assert re.findall(r"^launch (.*)$", log, re.M) == ["early 83 policy count 13 cases per batch 1"]
    load = float(re.search(r"^loaded cuda torch.bfloat16 seconds ([\d.]+)$", log, re.M)[1])
    seconds = float(re.search(r"^complete ([\d.]+)$", log, re.M)[1])
    progress = re.findall(r"^early (\d+) / 83 .*?max cuda GB ([\d.]+)$", log, re.M)
    assert [int(n) for n, _ in progress] == list(range(1, 84))
    wall = (datetime.fromisoformat(job["updated"]) - datetime.fromisoformat(job["start"])).total_seconds()
    return dict(id=JOB, replay_exit=0, wrapper_exit=job["exit"], replay_wait_evidence=exits,
                host=job["host"], gpu=job["gpu"], uuid=job["gpu_uuid"],
                free_MiB=free, compute_pids=[], utilization_percent=0, dtype="torch.bfloat16",
                batch_size=1, start=job["start"], updated=job["updated"],
                managed_wall_seconds=wall, other_processes_seen_after_check=True,
                complete_seconds=seconds, loaded_seconds=load, after_load_seconds=round(seconds-load, 2),
                peak_allocated_GB=max(float(v) for _, v in progress))


def merge():
    manifest = rows("deploy_av_early.jsonl")
    by_id = {r["id"]: r for r in manifest}
    fresh = {k for k, v in L.items() if v.get("split") == "fresh"}
    assert len(manifest) == len(by_id) == 173 and set(by_id) == fresh
    assert len({L[k]["group"] for k in fresh}) == 173
    assert all(x["mode"] == "early" for x in manifest)
    hashes = {name: digest for line in (OUT / "sha256.txt").read_text(encoding="utf-8").splitlines()
              for digest, name in [line.split()]}
    inputs, all_rows, pieces = {}, [], {"replay": [], "ticks": []}
    for folder, tag, size, job in PARTS:
        paths = [folder / f"{tag}_early_{kind}.jsonl" for kind in pieces]
        for kind, path in zip(pieces, paths):
            assert hfile(path) == hashes[f"{job}/early_{kind}.jsonl"]
            pieces[kind].append(path.read_bytes().rstrip(b"\r\n") + b"\n")
        audit = check("early", *paths)
        assert audit["cases"] == size and audit["checked"] == size * 13
        inputs[tag] = dict(job=job, device="cuda" if tag == "part3" else "cpu", dtype="bfloat16",
                           audit=audit, replay=str(paths[0]), ticks=str(paths[1]))
        data = rows(paths[0])
        assert all(r["batch"] == (1 if tag == "part3" else 2) for r in data)
        all_rows.extend(data)
    assert len(all_rows) == 173 and {x["id"] for x in all_rows} == fresh
    for r in all_rows:
        meta = by_id[r["id"]]
        assert r["verified"] is True and [p["arm"] for p in r["arms"]] == POLICIES
        for p in r["arms"]:
            assert p["mode"] == "early" and (p["t2"], p["t3"]) == (meta["u"], meta["v"])
            if not p["forced"]:
                assert all(p[k] == r["arms"][0][k] for k in ("words", "stops"))
    paths = []
    for kind, chunks in pieces.items():
        path = OUT / f"merged_early_173_{kind}.jsonl"
        path.write_bytes(b"".join(chunks))
        paths.append(path)
    audit = check("early", *paths)
    assert audit["cases"] == 173 and audit["checked"] == 2249
    assert audit["same_action_comparisons"] == sum(x["audit"]["same_action_comparisons"]
                                                  for x in inputs.values())
    assert rows(paths[0]) == all_rows
    return all_rows, inputs, audit


def paired_results(data):
    active = []
    for row in data:
        if status(row["arms"][0]) != "active":
            continue
        target = L[row["id"]]
        obs = {p["arm"]: measure(p) for p in row["arms"]}
        obs.update(group=target["group"], task=target["task"])
        active.append(obs)
    result = {f"{a}_vs_{b}": {} for a, b in PAIRS}
    for task in CLASSES:
        subset = [x for x in active if x["task"] == task]
        weights = boot(col(subset, "group"), B=6000, seed=1227)
        for label, cls, key, _ in METRICS:
            if cls == task:
                for a, b in PAIRS:
                    result[f"{a}_vs_{b}"][label] = paired(subset, weights, a, b, key)
    return result


def score(data):
    # Preserve pilot rates even when a hardware subset contains no active rows in a class.
    if all(any(L[r["id"]]["task"] == t and status(r["arms"][0]) == "active" for r in data)
           for t in CLASSES):
        inclusion, arms = summarize(data)
    else:
        from collections import Counter
        inclusion, arms = {}, {p: {} for p in POLICIES}
        for t, name in CLASSES.items():
            group = [r for r in data if L[r["id"]]["task"] == t]
            counts = Counter(status(r["arms"][0]) for r in group)
            active = [r for r in group if status(r["arms"][0]) == "active"]
            n = len(active)
            inclusion[name] = dict(total=len(group), active=n, status_counts=dict(counts))
            for index, arm in enumerate(POLICIES):
                values = [measure(r["arms"][index]) for r in active]
                metrics = arms[arm][name] = dict(total=len(group), active=n)
                for key in ("stop2", "switch2", "switched_listen2", "second", "force",
                            "early", "tie", "premature2", "late_force"):
                    count = sum(v[key] for v in values)
                    metrics[key] = dict(count=count, denominator=n,
                                        percent=round(100 * count / n, 2) if n else None)
                if t != 1:
                    metrics["false_intervention"] = metrics["force"]
    return dict(total=len(data), active=sum(x["active"] for x in inclusion.values()),
                inclusion=inclusion, arms=arms)


def compare_counts(summary):
    for a, b in PAIRS:
        for label, cls, key, _ in METRICS:
            contrast = summary["paired_95ci"][f"{a}_vs_{b}"][label]
            x, y = (summary["arms"][p][CLASSES[cls]][key] for p in (a, b))
            assert contrast["n"] == x["denominator"] == y["denominator"]
            assert contrast["a_more"] - contrast["b_more"] == x["count"] - y["count"]
    for p in POLICIES:
        for _, cls, key, _ in METRICS:
            for field in ("count", "denominator"):
                assert summary["arms"][p][CLASSES[cls]][key][field] == sum(
                    part["arms"][p][CLASSES[cls]][key][field] for part in summary["by_device"].values())


def rate_cell(m):
    return (f"{m['count']}/{m['denominator']} ({m['percent']:.2f}%)"
            if m["denominator"] else "0/0 (undefined)")


def table(s):
    lines = ["| Class | Active / total | Not yet speaking | Ended | Few tokens |",
             "|---|---:|---:|---:|---:|"]
    for name, info in s["inclusion"].items():
        excluded = [str(info["status_counts"].get(k, 0)) for k in ("not_speaking_yet", "ended", "few_tokens")]
        lines.append(f"| {name.replace('_', ' ')} | {info['active']}/{info['total']} | "
                     + " | ".join(excluded) + " |")
    lines += ["", "| Arm | " + " | ".join(m[3] for m in METRICS) + " |",
              "|---|" + "---:|" * len(METRICS)]
    for arm, classes in s["arms"].items():
        cells = [rate_cell(classes[CLASSES[cls]][key]) for _, cls, key, _ in METRICS]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return lines


def report(s):
    job, audit = s["gpu_job"], s["audit"]
    lines = [
        "# AV-DuplexBench early replay · S07b", "",
        f"All 173 manifest IDs matched once. The natural branch was active on {s['active']}/173 cases. "
        f"All {audit['checked']:,} branch checks and {audit['same_action_comparisons']:,} "
        "same-action comparisons passed.", "",
        "## All 173 cases", "",
        "Stop, role switch and second turn use active true interruptions. A stop must occur within "
        "0–2 seconds of onset. The pilot role-switch metric also requires a forced stop or native "
        "user header and entry into listening by two seconds. The final column uses the switch "
        "decision time alone. Second turns must start between onset and five seconds after the "
        "second utterance ends, with at least three tokens and nonempty text. Any actual forced "
        "intervention on an active negative counts as a false positive, including preemptions.", "",
        *table(s), "", "## Paired differences in percentage points", "",
        "Each cell gives the first arm minus the second and its 95% percentile interval. "
        "Within each active class, the scorer resampled source groups 6,000 times with seed 1227, "
        "keeping both arms together. Negative FP differences mean fewer interventions. "
        "Intervals are pointwise.", "",
        "| Contrast | " + " | ".join(m[3] for m in METRICS) + " |",
        "|---|" + "---:|" * len(METRICS),
    ]
    for name, values in s["paired_95ci"].items():
        cells = []
        for label, *_ in METRICS:
            d = values[label]
            lo, hi = d["ci"]
            cells.append(f"{100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]")
        lines.append("| " + name.replace("_vs_", " − ") + " | " + " | ".join(cells) + " |")
    for name, part in s["by_device"].items():
        lines += ["", f"## {name} · {part['total']} cases", "", *table(part)]
    lines += ["", "## Execution and interpretation", "",
              f"- Job `{job['id']}` ran on serverx41 GPU {job['gpu']} (RTX 4090) with "
              f"{job['free_MiB']:,} MiB free, zero utilization and no compute PIDs at load. "
              f"Replay exit 0. Original timeout wrapper exit {job['wrapper_exit']}. "
              f"Managed wall time was {job['managed_wall_seconds']:.0f} s. "
              f"The replay timer recorded {job['complete_seconds']} s including "
              f"{job['loaded_seconds']} s through model load and {job['after_load_seconds']} s "
              f"afterward. The 83 per-case preparation and generation times sum to "
              f"{job['sum_case_seconds']:.2f} s. Peak allocated memory was {job['peak_allocated_GB']} GB. "
              "Other processes joined GPU7 after the pre-load check, so timings reflect shared use.",
              "- The authorized 15-minute extension suspended only the original 1,190-second timer "
              "while the replay ran. The extension monitor recorded the Python process exit status "
              "before resuming the timer. A wrapper status of 124 reflects its expired original deadline.",
              "- The 48 + 42 CPU BF16 rows used batches of two. The remaining 83 GPU BF16 rows "
              "used batches of one. Length ordering and class mix confound device comparisons.",
              "- Second-turn generation measures output only. Answer quality remains ungraded. "
              "Immediate and delay16 use annotated onset times."]
    return "\n".join(lines) + "\n"


def main():
    job = validate_job()
    data, inputs, audit = merge()
    job["sum_case_seconds"] = sum(r["elapsed"] for r in data[90:])
    s = dict(mode="early", gpu_job=job, inputs=inputs, audit=audit, manifest_matches=173,
             duplicate_ids=0, source_groups=173, blind_sgcn_grading_run=False,
             manifest_sha256=hfile("deploy_av_early.jsonl"), targets_sha256=hfile("targets.jsonl"),
             bootstrap=dict(cluster="targets.group", resamples=6000, seed=1227,
                            units="proportion", interval="percentile", direction="first minus second"),
             **score(data), by_device={"CPU BF16": score(data[:90]), "GPU BF16": score(data[90:])},
             paired_95ci=paired_results(data))
    compare_counts(s)
    dump(OUT / "summary.json", s)
    (OUT / "report.md").write_text(report(s), encoding="utf-8")
    print(s["gpu_job"], s["audit"], s["active"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()


