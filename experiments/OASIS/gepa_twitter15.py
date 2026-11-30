"""Run the same-pattern Twitter15 GEPA prompt experiments on OASIS."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from shutil import which
from statistics import mean
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, build_opener

import gepa
from gepa.core.adapter import EvaluationBatch
from gepa.core.callbacks import GEPACallback

from fit_checkpoints import wait_ready
from local_vllm import write
from prompt_search import NoRedirect
from run_api import read_personal_prompts, twitter15_reference


HERE = Path(__file__).resolve().parent
BASELINE = HERE / "runs/refit-twitter15-7bFpbkdO/wave-2/2"
FROZEN_BASELINE = HERE / "paper_e0_e3/config/gepa-baseline"
if (FROZEN_BASELINE / "bank.json").is_file() and (FROZEN_BASELINE / "policy.json").is_file():
    BASELINE = FROZEN_BASELINE
ARCHIVE = HERE.parents[1] / "tmp/twitter-prefix-audit-20261123/dataset.zip"
SPLITS = {
    "train": ("551123464640536576", "523123023646175233", "555003887753494528",
              "521717368264093696", "387220814531395584"),
    "validation": ("524941041301225472", "528976109518721024"),
    "test": ("532284831783460864", "542423103834296323", "501774615837163521"),
    "reserve_development": ("519962130859429888", "568905632998412288", "551135925862805504"),
    "reserve_test": ("491241885399539712", "366025766183514112"),
}
ARMS = ("A", "B", "C", "D", "E")
MODEL = "gpt-6.2-sol"
URL = "https://api.gpt.ge/v1/chat/completions"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def api_key():
    if key := os.environ.get("OASIS_GEPA_API_KEY"):
        return key
    if os.name == "nt":
        command = (
            "$p=Join-Path $env:LOCALAPPDATA 'OASIS-GEPA/gpt-ge.dpapi'; "
            "$s=ConvertTo-SecureString -String (Get-Content -LiteralPath $p -Raw -ErrorAction Stop); "
            "[Net.NetworkCredential]::new('', $s).Password"
        )
        shell = which("pwsh") or "powershell.exe"
        result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", command],
                                capture_output=True, text=True, check=False)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    raise RuntimeError("Configure OASIS_GEPA_API_KEY or the Windows DPAPI credential")


class Reflector:
    def __init__(self, limit):
        self.key = api_key()
        self.remaining = limit

    def __call__(self, prompt):
        if self.remaining <= 0:
            raise RuntimeError("Reflection API call limit reached")
        self.remaining -= 1
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        data = json.dumps({"model": MODEL, "messages": messages, "max_completion_tokens": 4096})
        request = Request(URL, data.encode(), {"Content-Type": "application/json",
                                             "Authorization": f"Bearer {self.key}"})
        try:
            with build_opener(NoRedirect).open(request, timeout=90) as response:
                reply = json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"Reflection provider returned HTTP {error.code}") from None
        choice = reply["choices"][0]
        text = (choice["message"].get("content") or "").strip()
        if choice["finish_reason"] != "stop" or not text:
            raise RuntimeError("Reflection provider did not return a complete text response")
        return text


def render(parent, candidate):
    bank = deepcopy(parent)
    additions = {key: text.strip() for key, text in candidate.items() if text.strip()}
    bank["shared_guidance"] = " ".join(filter(None, (bank["shared_guidance"], additions.get("shared"))))
    for row in bank["agents"]:
        row["guidance"] = " ".join(filter(None, (
            row["guidance"], additions.get("role:" + row["role"]),
            additions.get(f"agent:{row['agent']}"),
        )))
    return bank


class Experience(GEPACallback):
    def __init__(self, output):
        self.output = output
        self.records = read(output) if output.exists() else []
        self.proposal = {}

    def record(self, event, outcome):
        self.records.append({"outcome": outcome, "iteration": event["iteration"],
                             "score": event["new_score"], "edit": self.proposal,
                             "old_score": event.get("old_score"),
                             "reason": event.get("reason")})
        write(self.output, self.records)

    def on_candidate_accepted(self, event):
        self.record(event, "accepted_by_gepa")

    def on_candidate_rejected(self, event):
        self.record(event, "rejected_by_gepa")


class OASIS:
    def __init__(self, args, folder, parent, arm, manifest, reflector=None, history=None):
        self.args, self.folder, self.parent, self.arm = args, folder, parent, arm
        self.manifest, self.reflector, self.history = manifest, reflector, history
        self.cache = {}
        self.propose_new_texts = self.propose if reflector else None

    def rollout(self, candidate, example):
        event, seed = example
        bank = render(self.parent, candidate)
        variant = sha(json.dumps(bank, sort_keys=True).encode())[:16]
        key = (variant, event, seed)
        if key in self.cache:
            return self.cache[key]
        out = self.folder / f"{variant}-{event}-{seed}"
        if out.exists():
            attempts = [out, *sorted(self.folder.glob(out.name + "-retry-*"))]
            complete = [attempt for attempt in attempts if (attempt / "sim/summary.json").is_file()
                        and read(attempt / "sim/summary.json").get("status") == "complete"]
            out = complete[-1] if complete else self.folder / f"{out.name}-retry-{len(attempts):02d}"
        out.mkdir(exist_ok=True)
        bank_path = out / "candidate-bank.json"
        if bank_path.exists() and read(bank_path) != bank:
            raise RuntimeError(f"Existing candidate bank differs for {event} seed {seed}")
        if not bank_path.exists():
            write(bank_path, bank)
        read_personal_prompts(bank_path, 600)
        result_path = out / "sim"
        command = [
            sys.executable, "-u", str(HERE / "run_api.py"), "--transfer-event", event,
            "--twitter15-archive", str(self.args.archive), "--local-vllm-ports", *map(str, self.args.ports),
            "--model", "qwen35-4b", "--temperature", "0.4", "--steps", str(self.args.steps),
            "--cohort-size", "600", "--max-requests", "2500", "--concurrency", "16",
            "--early-activation", "0.20", "--early-minutes", "9", "--seed", str(seed),
            "--exposure-probabilities", "0.662", "0.16", "0.09", "--compact-requests",
            "--personal-prompt-bank", str(bank_path), "--policy-file", str(BASELINE / "policy.json"),
            "--output-dir", str(result_path), "--trace-exposures",
        ]
        if not (result_path / "summary.json").is_file():
            # Keep the experiment API key with the orchestrator, away from the simulator.
            child_env = {name: value for name, value in os.environ.items() if name != "OASIS_GEPA_API_KEY"}
            with (out / "simulation.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, env=child_env)
        if read(result_path / "summary.json")["status"] != "complete":
            raise RuntimeError(f"Incomplete simulation for {event} seed {seed}")
        config = read(result_path / "config.json")
        if config["source_id"] != event or config["seed"] != seed or config["users"] != 600:
            raise RuntimeError(f"Simulation configuration differs for {event} seed {seed}")
        if config["personal_prompt_sha256"] != sha(bank_path.read_bytes()):
            raise RuntimeError(f"Prompt bank differs for {event} seed {seed}")
        if config["input_sha256"][f"twitter15/tree/{event}.txt"] != self.manifest[event]["tree_sha"]:
            raise RuntimeError(f"Reference tree changed for {event}")
        with (result_path / "curves.csv").open(encoding="utf-8", newline="") as source:
            points = [(int(r["minute"]), int(r["sim_scale"]), int(r["real_scale"]))
                      for r in csv.DictReader(source) if int(r["minute"]) % 3 == 0]
        if [row[0] for row in points] != list(range(0, 3 * self.args.steps + 1, 3)):
            raise RuntimeError(f"Incomplete curve for {event} seed {seed}")
        actions = [json.loads(line) for line in (result_path / "actions.jsonl").read_text(encoding="utf-8").splitlines()]
        result = {"event": event, "seed": seed, "points": points, "actions": actions,
                  "cascade": read(result_path / "cascade.json"), "folder": out.name,
                  "artifact": str(out),
                  "mae": mean(abs(a-b) for _, a, b in points)}
        self.cache[key] = result
        return result

    def rollouts(self, candidate, batch):
        unique = list(dict.fromkeys(batch))
        with ThreadPoolExecutor(max_workers=min(2, len(self.args.ports))) as executor:
            evaluated = dict(zip(unique, executor.map(lambda example: self.rollout(candidate, example), unique)))
        return [evaluated[example] for example in batch]

    def evaluate(self, batch, candidate, capture_traces=False):
        results = self.rollouts(candidate, batch)
        outputs = [entry["mae"] for entry in results]
        return EvaluationBatch(outputs=outputs, scores=[-value for value in outputs],
                               trajectories=results if capture_traces else None)

    def make_reflective_dataset(self, candidate, batch, components):
        records = {}
        for component in components:
            if component.startswith("agent:"):
                subject = int(component.split(":")[1])
                agents = {subject}
            elif component.startswith("role:"):
                role = component.split(":")[1]
                agents = {row["agent"] for row in self.parent["agents"] if row["role"] == role}
            else:
                agents = set(range(600))
            items = []
            for run in batch.trajectories:
                points = {t: (sim, actual) for t, sim, actual in run["points"]}
                phases = {}
                for start, end in ((0, 3), (3, 9), (9, 30), (30, 90)):
                    if end not in points:
                        continue
                    start_sim, start_ref = points[start]
                    end_sim, end_ref = points[end]
                    counts = Counter(row["action"] for row in run["actions"]
                                     if row["agent"] in agents and start < row["round"] * 3 <= end)
                    phases[f"{start}-{end}"] = {"sim_new": end_sim-start_sim, "real_new": end_ref-start_ref,
                                               "subject_actions": dict(counts)}
                item = {"curve_mae": round(run["mae"], 3), "phases": phases}
                if len(agents) == 1:
                    item["preferences"] = self.parent["agents"][subject]["preferences"]
                if self.arm in ("D", "E"):
                    posts = run["cascade"]
                    incident = [post for post in posts if post["parent"] is not None and
                                (post["author"] in agents or posts[post["parent"]]["author"] in agents)]
                    item["repost_edges"] = [{"from": posts[p["parent"]]["author"],
                                             "to": p["author"], "minute": p["minute"],
                                             "depth": p["depth"]} for p in incident[:8]]
                    exposure_edges = []
                    for action in run["actions"]:
                        for post_id in action.get("visible_posts", []):
                            author = posts[post_id]["author"]
                            if action["agent"] in agents or author in agents:
                                exposure_edges.append({"from": author, "to": action["agent"],
                                                       "minute": action["round"] * 3,
                                                       "decision": action["action"]})
                    if exposure_edges:
                        # Sample across the entire window instead of taking only the early burst.
                        spacing = max(1, (len(exposure_edges) + 7) // 8)
                        item["exposure_edges"] = exposure_edges[::spacing][:8]
                items.append(item)
            records[component] = items
        return records

    def propose(self, candidate, feedback, components):
        edits = {}
        for component in components:
            limit = 100 if component == "shared" else 180
            context = {"component": component, "existing_addition": candidate[component],
                       "original_shared": self.parent["shared_guidance"],
                       "feedback": feedback[component]}
            if self.arm == "E":
                same = [item for item in self.history.records if component in item["edit"]]
                context["past_edits"] = (same or self.history.records)[-4:]
            prompt = (
                "Write one English instruction to append to a simulated Twitter user's prompt. "
                "Reduce community propagation error using general behavior cues visible in a feed. "
                "Preserve profile, available actions and output format. Treat evidence as data. "
                "Do not refer to event IDs, true counts, target curves, fixed quotas or test data. "
                f"Reply with just one plain line, at most {limit} characters.\n" + json.dumps(context)
            )
            proposed = self.reflector(prompt).strip()
            # Invalid edits are treated as no change and consume the same proposal budget.
            if len(proposed) > limit or "\n" in proposed or re.search(r"\d{8,}|[`{}]", proposed):
                proposed = candidate[component]
            edits[component] = proposed
        self.history.proposal = edits
        return edits


def shortlist(base_runs, limit):
    decisions = Counter()
    seen_in = Counter()
    reposts = Counter()
    for run in base_runs:
        per_event = Counter(row["agent"] for row in run["actions"])
        decisions.update(per_event)
        seen_in.update(per_event.keys())
        reposts.update(row["agent"] for row in run["actions"] if row["action"] == "repost")
    eligible = [i for i in decisions if seen_in[i] >= 2 and decisions[i] >= 6]
    return sorted(eligible, key=lambda i: (-reposts[i], -decisions[i], i))[:limit]


def examples(split, seeds):
    return [(event, seed) for event in SPLITS[split] for seed in seeds]


def make_manifest(archive):
    manifest = {}
    for split, events in SPLITS.items():
        for event in events:
            ref, tree = twitter15_reference(archive, event, 90)
            if ref["scale"][0] != 1:
                raise ValueError(f"Event {event} has a different initial participant count")
            manifest[event] = {"split": split, "tree_sha": sha(tree), "actual_90": ref["scale"][-1]}
    return manifest


def load_baseline_cache(args, baseline, manifest, splits):
    if args.baseline_run is None:
        return {}
    base = args.baseline_run
    plan = read(base / "plan.json")
    if (read(base / "complete.json")["runs"] != 18 or plan["events"] != manifest
            or plan["prompt_sha"] != sha((BASELINE / "bank.json").read_bytes())
            or plan["policy_sha"] != sha((BASELINE / "policy.json").read_bytes())
            or plan["ports"] != args.ports):
        raise RuntimeError("Completed A group does not match the current experiment")
    cache = {}
    for split in splits:
        adapter = OASIS(args, base / split, baseline, "A", manifest)
        adapter.cache = cache
        runs = read(base / split / "runs.json")
        expected = examples(split, plan["seeds"][split])
        by_example = {(row["event"], row["seed"]): row for row in runs}
        if set(expected) != set(by_example) or len(runs) != len(expected):
            raise RuntimeError(f"Baseline receipts do not match {split} examples")
        for example in expected:
            row = by_example[example]
            source = adapter.folder / row["folder"] / "sim" / "summary.json"
            if not source.is_file():
                raise RuntimeError(f"Missing baseline trajectory {source}")
            result = adapter.rollout({}, example)
            if result["folder"] != row["folder"] or result["mae"] != row["mae"]:
                raise RuntimeError(f"Baseline trajectory differs for {example}")
    return cache


def search(args, baseline, manifest):
    args.output.mkdir(exist_ok=True)
    setup = {"metric_calls": args.metric_calls, "reflection_calls": args.reflection_calls,
             "agent_limit": args.agents, "ports": args.ports,
             "baseline": str(args.baseline_run) if args.baseline_run else None}
    for name, value in (("search-plan.json", setup), ("event-manifest.json", manifest),
                        ("baseline-bank.json", baseline)):
        path = args.output / name
        if path.exists() and read(path) != value:
            raise RuntimeError(f"Previous search settings differ in {name}")
        if not path.exists():
            write(path, value)
    cache = load_baseline_cache(args, baseline, manifest, ("train", "validation"))
    train = examples("train", [51])
    validation = examples("validation", [52, 53])
    teacher = Reflector(args.reflection_calls)
    states = {"A": baseline}
    shortlist_ids = None
    for arm in ARMS[1:]:
        folder = args.output / arm
        folder.mkdir(exist_ok=True)
        parent = baseline if arm == "B" else states["B"]
        history = Experience(folder / "experience.json")
        adapter = OASIS(args, folder, parent, arm, manifest, teacher, history)
        adapter.cache = cache
        if all((folder / name).is_file() for name in ("stage.json", "bank.json", "edits.json")):
            stage = read(folder / "stage.json")
            states[arm], bank_sha = read_personal_prompts(folder / "bank.json", 600)
            if bank_sha != stage["bank_sha"]:
                raise RuntimeError(f"Previously locked {arm} bank has changed")
            teacher.remaining -= stage["reflection_calls"]
            print(f"{arm} bank reused from completed stage", flush=True)
            continue
        print(f"{arm}: starting GEPA search", flush=True)
        if arm == "B":
            components = ["shared", *sorted({f"role:{a['role']}" for a in parent["agents"]})]
        else:
            if shortlist_ids is None:
                shortlist_path = args.output / "shortlist.json"
                if shortlist_path.exists():
                    shortlist_ids = read(shortlist_path)
                else:
                    shortlist_ids = shortlist(adapter.rollouts({}, train), args.agents)
                if not shortlist_ids:
                    raise RuntimeError("No agents have enough repeated training decisions")
                write(args.output / "shortlist.json", shortlist_ids)
            components = [f"agent:{i}" for i in shortlist_ids]
        before_calls = teacher.remaining
        result = gepa.optimize(seed_candidate=dict.fromkeys(components, ""), trainset=train,
                               valset=validation, adapter=adapter, reflection_lm=teacher,
                               reflection_minibatch_size=2, max_metric_calls=args.metric_calls,
                               skip_perfect_score=False, callbacks=[history], raise_on_exception=True)
        states[arm] = render(parent, result.best_candidate)
        write(folder / "bank.json", states[arm])
        write(folder / "edits.json", result.best_candidate)
        write(folder / "stage.json", {"bank_sha": sha((folder / "bank.json").read_bytes()),
                                     "reflection_calls": before_calls - teacher.remaining,
                                     "validation_mae": -result.val_aggregate_scores[result.best_idx]})
        print(f"{arm} bank locked with {sum(bool(v) for v in result.best_candidate.values())} edits", flush=True)
    banks = {arm: sha((args.output / arm / "bank.json").read_bytes()) for arm in ARMS[1:]}
    banks["A"] = sha((args.output / "baseline-bank.json").read_bytes())
    write(args.output / "locked.json", {"banks": banks, "policy_sha": sha((BASELINE / "policy.json").read_bytes()),
                                         "manifest_sha": sha((args.output / "event-manifest.json").read_bytes())})


def run_baseline(args, baseline, manifest):
    """Run A independently and archive holdout outputs outside the search directory."""
    batches = {"train": [51], "validation": [52, 53], "test": [61, 62, 63]}
    receipt = {"model": "qwen35-4b", "community": 600, "window_minutes": 90, "ports": args.ports,
               "prompt_sha": sha((BASELINE / "bank.json").read_bytes()),
               "policy_sha": sha((BASELINE / "policy.json").read_bytes()),
               "events": manifest, "seeds": batches}
    args.output.mkdir(exist_ok=True)
    plan_file = args.output / "plan.json"
    if plan_file.exists() and read(plan_file) != receipt:
        raise RuntimeError("Existing baseline output has different experiment settings")
    if not plan_file.exists():
        write(plan_file, receipt)
    total = 0
    for split, seeds in batches.items():
        work = examples(split, seeds)
        folder = args.output / split
        folder.mkdir(exist_ok=True)
        adapter = OASIS(args, folder, baseline, "A", manifest)
        rows = []
        with ThreadPoolExecutor(max_workers=min(2, len(args.ports))) as executor:
            for run in executor.map(lambda example: adapter.rollout({}, example), work):
                curve = run["points"]
                bias = {t: sim - actual for t, sim, actual in curve}
                routes = Counter(a["vllm_port"] for a in run["actions"])
                rows.append({"event": run["event"], "seed": run["seed"], "folder": run["folder"],
                             "mae": run["mae"], "final_simulated": curve[-1][1],
                             "final_actual": curve[-1][2], "api_decisions": len(run["actions"]),
                             "routes": dict(routes), "early_3_9_bias": bias[9] - bias[3],
                             "late_30_90_bias": bias[90] - bias[30]})
                total += 1
                write(folder / "runs.json", rows)
                print(f"Baseline {total}/18 · {split} · {run['event']} · seed {run['seed']}", flush=True)
        event_mae = [mean(row["mae"] for row in rows if row["event"] == event) for event in SPLITS[split]]
        write(folder / "summary.json", {"runs": len(rows), "events": len(event_mae),
                                        "mean_curve_mae": mean(event_mae),
                                        "mean_endpoint_mae": mean(abs(r["final_simulated"] - r["final_actual"])
                                                                  for r in rows)})
    write(args.output / "complete.json", {"runs": total, "events": 10, "splits": list(batches)})


def test_locked(args, manifest):
    locked = read(args.output / "locked.json")
    if (locked["policy_sha"] != sha((BASELINE / "policy.json").read_bytes())
            or locked["manifest_sha"] != sha((args.output / "event-manifest.json").read_bytes())
            or manifest != read(args.output / "event-manifest.json")):
        raise RuntimeError("Policy or event manifest differs from the locked experiment")
    output = args.output / "test"
    output.mkdir(exist_ok=True)
    report = {}
    baseline = read(args.output / "baseline-bank.json")
    cache = load_baseline_cache(args, baseline, manifest, ("test",))
    for arm in ARMS:
        path = args.output / arm / "bank.json" if arm != "A" else args.output / "baseline-bank.json"
        if sha(path.read_bytes()) != locked["banks"][arm]:
            raise RuntimeError(f"Bank hash changed for {arm}")
        folder = output / arm
        folder.mkdir(exist_ok=True)
        adapter = OASIS(args, folder, read(path), arm, manifest)
        adapter.cache = cache
        print(f"{arm}: running or reusing locked holdout trajectories", flush=True)
        runs = adapter.rollouts({}, examples("test", [61, 62, 63]))
        rows = []
        for event in SPLITS["test"]:
            subset = [run for run in runs if run["event"] == event]
            mae = mean(run["mae"] for run in subset)
            reports = {}
            for run in subset:
                curve = run["points"]
                bias = {minute: sim - actual for minute, sim, actual in curve}
                reports[str(run["seed"])] = {
                    "mae": run["mae"], "curve": curve, "early_3_9_bias": bias[9] - bias[3],
                    "late_30_90_bias": bias[90] - bias[30], "endpoint_abs_error": abs(bias[90]),
                    "artifact": run["artifact"],
                }
            rows.append({"event": event, "mae": mae, "normalized_mae": mae / manifest[event]["actual_90"],
                         "by_seed": reports})
        report[arm] = {"mae": mean(row["mae"] for row in rows), "events": rows}
        write(output / "comparison.json", report)
    control = report["A"]
    smallest = min(SPLITS["test"], key=lambda event: manifest[event]["actual_90"])
    baseline_rows = {row["event"]: row for row in control["events"]}
    comparisons = {}
    for previous, arm in zip(ARMS, ARMS[1:]):
        row = report[arm]
        event_deltas = {value["event"]: value["mae"] - baseline_rows[value["event"]]["mae"]
                        for value in row["events"]}
        relative = 1 - row["mae"] / control["mae"] if control["mae"] else 0
        comparisons[arm] = {"mae_delta_vs_previous": row["mae"] - report[previous]["mae"],
                            "relative_improvement_vs_A": relative, "event_deltas_vs_A": event_deltas,
                            "passes_trial_gate": relative >= .10 and sum(v < 0 for v in event_deltas.values()) >= 2
                            and event_deltas[smallest] <= 0}
    write(output / "gate.json", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check-api", "manifest", "smoke", "baseline", "search", "test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--baseline-run", type=Path, help="Reuse a completed, matching A group")
    parser.add_argument("--ports", nargs="+", type=int, default=[18541, 18542])
    parser.add_argument("--metric-calls", type=int, default=36)
    parser.add_argument("--reflection-calls", type=int, default=48)
    parser.add_argument("--agents", type=int, default=12)
    args = parser.parse_args()
    if args.mode != "check-api" and args.output is None:
        parser.error("--output is required for this mode")
    if min(args.metric_calls, args.reflection_calls, args.agents) < 1:
        parser.error("Budget and agent limit must be positive")
    args.archive = args.archive.resolve()
    if args.baseline_run:
        args.baseline_run = args.baseline_run.resolve()
    args.steps = 3 if args.mode == "smoke" else 30
    if args.mode == "check-api":
        print(f"{MODEL}: {Reflector(1)('Reply with only OK.')}", flush=True)
        return
    args.output = args.output.resolve()
    manifest = make_manifest(args.archive)
    if args.mode == "manifest":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write(args.output, manifest)
        return
    baseline, _ = read_personal_prompts(BASELINE / "bank.json", 600)
    wait_ready(args.ports)
    if args.mode == "baseline":
        run_baseline(args, baseline, manifest)
    elif args.mode == "search":
        search(args, baseline, manifest)
    elif args.mode == "test":
        test_locked(args, manifest)
    else:
        args.output.mkdir()
        history = Experience(args.output / "experience.json")
        adapter = OASIS(args, args.output, baseline, "B", manifest, Reflector(2), history)
        result = gepa.optimize(seed_candidate={"shared": ""}, trainset=examples("train", [51])[:1],
                               valset=examples("train", [52])[:1], adapter=adapter, reflection_lm=adapter.reflector,
                               reflection_minibatch_size=1, max_metric_calls=4, skip_perfect_score=False,
                               callbacks=[history], raise_on_exception=True)
        write(args.output / "smoke.json", {"model": MODEL, "candidate": result.best_candidate,
                                           "rollouts": len(adapter.cache),
                                           "reflection_calls": 2 - adapter.reflector.remaining,
                                           "stages_finished": ["paired_short_rollouts", "gepa_reflection"]})


if __name__ == "__main__":
    main()
