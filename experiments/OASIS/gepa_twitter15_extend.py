"""Continue Twitter15 role and individual prompt optimization from the frozen B and C banks."""
import argparse
from pathlib import Path
from statistics import mean

import gepa

from gepa_twitter15 import (
    ARCHIVE, BASELINE, HERE, OASIS, SPLITS, Experience, Reflector, make_manifest,
    read, read_personal_prompts, render, sha, shortlist, wait_ready, write,
)
import json


PRIOR = HERE / "runs/gepa-twitter15-formal-20261129"
TRAIN = (*SPLITS["train"], *SPLITS["reserve_development"])
VALIDATION = SPLITS["validation"]
FRESH_TEST = SPLITS["reserve_test"]


def pairs(events, seeds):
    return [(event, seed) for event in events for seed in seeds]


class ContinuationExperience(Experience):
    def __init__(self, folder):
        super().__init__(folder / "experience.json")
        self.validation_path = folder / "validation-progress.json"

    def on_valset_evaluated(self, event):
        history = read(self.validation_path) if self.validation_path.exists() else []
        history.append({"iteration": event["iteration"], "candidate_idx": event["candidate_idx"],
                        "mae": -event["average_score"], "examples": event["num_examples_evaluated"],
                        "best_so_far": event["is_best_program"]})
        write(self.validation_path, history)


class ContinuationOASIS(OASIS):
    def make_reflective_dataset(self, candidate, batch, components):
        records = super().make_reflective_dataset(candidate, batch, components)
        for items in records.values():
            for item in items:
                item["observable_cues"] = (
                    "The feed shows the same source caption for the root and all reposts, "
                    "with visible author, likes, whether each post is a repost, and count of "
                    "prior exposures. No replies, new caption information, or external sources "
                    "are visible. Any revised rule must be usable with these cues."
                )
        return records


def prefill(args, manifest, banks, cache):
    development = pairs(TRAIN, [51]) + pairs(VALIDATION, [52, 53])
    for name, bank in banks.items():
        variant = sha(json.dumps(bank, sort_keys=True).encode())[:16]
        for event, seed in development:
            for arm in ("B", "C"):
                folder = args.prior_run / arm
                item = folder / f"{variant}-{event}-{seed}" / "sim/summary.json"
                if item.is_file() and read(item)["status"] == "complete":
                    adapter = OASIS(args, folder, bank, name, manifest)
                    adapter.cache = cache
                    adapter.rollout({}, (event, seed))
                    break


def run_stage(args, manifest, folder, parent, start, limit, cache):
    folder.mkdir(exist_ok=True)
    receipt = folder / "stage.json"
    if receipt.exists():
        bank, bank_hash = read_personal_prompts(folder / "bank.json", 600)
        if bank_hash != read(receipt)["bank_sha"]:
            raise RuntimeError(f"Completed bank changed: {folder}")
        return bank
    history = ContinuationExperience(folder)
    reflector = Reflector(limit)
    adapter = ContinuationOASIS(args, folder, parent, folder.name[0], manifest, reflector, history)
    adapter.cache = cache
    print(f"{folder.name}: starting {limit} additional proposal steps", flush=True)
    result = gepa.optimize(seed_candidate=start, trainset=pairs(TRAIN, [51]),
                           valset=pairs(VALIDATION, [52, 53]), adapter=adapter, reflection_lm=reflector,
                           reflection_minibatch_size=2, stop_callbacks=[lambda state: reflector.remaining <= 0],
                           skip_perfect_score=False, callbacks=[history], raise_on_exception=True)
    bank = render(parent, result.best_candidate)
    write(folder / "bank.json", bank)
    write(folder / "edits.json", result.best_candidate)
    write(receipt, {"bank_sha": sha((folder / "bank.json").read_bytes()),
                    "reflection_calls": limit - reflector.remaining,
                    "validation_mae": -result.val_aggregate_scores[result.best_idx],
                    "starting_mae": -result.val_aggregate_scores[0],
                    "best_candidate_index": int(result.best_idx),
                    "changed_components": [k for k, v in result.best_candidate.items() if v != start[k]]})
    print(f"{folder.name} locked: MAE {-result.val_aggregate_scores[result.best_idx]:.3f}", flush=True)
    return bank


def summarize(runs, events):
    by_event = {}
    for event in events:
        rows = [run for run in runs if run["event"] == event]
        by_seed = {}
        for run in rows:
            bias = {t: sim - real for t, sim, real in run["points"]}
            by_seed[str(run["seed"])] = {"mae": run["mae"], "early_bias": bias[9] - bias[3],
                                        "late_bias": bias[90] - bias[30], "endpoint_error": abs(bias[90]),
                                        "artifact": run["artifact"]}
        by_event[event] = {"mae": mean(r["mae"] for r in rows), "seeds": by_seed}
    all_results = [entry for event in by_event.values() for entry in event["seeds"].values()]
    return {"mae": mean(row["mae"] for row in by_event.values()), "events": by_event,
            **{key: mean(entry[key] for entry in all_results)
               for key in ("early_bias", "late_bias", "endpoint_error")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior-run", type=Path, default=PRIOR)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--ports", nargs="+", type=int, default=[18541, 18542])
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.prior_run = args.prior_run.resolve()
    args.archive, args.steps = args.archive.resolve(), 30
    args.output.mkdir(exist_ok=True)
    manifest = make_manifest(args.archive)
    prior_lock = read(args.prior_run / "locked.json")
    original, _ = read_personal_prompts(args.prior_run / "baseline-bank.json", 600)
    old_B_edits = read(args.prior_run / "B/edits.json")
    old_C_edits = read(args.prior_run / "C/edits.json")
    old_b, b_sha = read_personal_prompts(args.prior_run / "B/bank.json", 600)
    old_c, c_sha = read_personal_prompts(args.prior_run / "C/bank.json", 600)
    policy_sha = sha((BASELINE / "policy.json").read_bytes())
    if (b_sha != prior_lock["banks"]["B"] or c_sha != prior_lock["banks"]["C"]
            or policy_sha != prior_lock["policy_sha"] or render(original, old_B_edits) != old_b
            or render(old_b, old_C_edits) != old_c):
        raise RuntimeError("Prior frozen artifacts changed")
    plan = {"train": list(TRAIN), "validation": list(VALIDATION), "fresh_test": list(FRESH_TEST),
            "tree_metadata": manifest, "seeds": {"train": [51], "validation": [52, 53], "fresh_test": [61, 62, 63]},
            "prior_b": b_sha, "prior_c": c_sha, "policy": policy_sha, "reflection_steps": {"B1": 8, "C1": 10}}
    plan_path = args.output / "plan.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise RuntimeError("Existing continuation plan differs")
    if not plan_path.exists():
        write(plan_path, plan)

    wait_ready(args.ports)
    cache = {}
    banks = {"B0": old_b, "C0": old_c}
    prefill(args, manifest, banks, cache)
    banks["B1"] = run_stage(args, manifest, args.output / "B1", original, old_B_edits, 8, cache)
    screening = args.output / "screening"
    screening.mkdir(exist_ok=True)
    scanner = OASIS(args, screening, banks["B1"], "B", manifest)
    scanner.cache = cache
    rankings = shortlist(scanner.rollouts({}, pairs(TRAIN, [51])), 24)
    retained = [key for key, text in old_C_edits.items() if text]
    components = [*retained, *(f"agent:{i}" for i in rankings if f"agent:{i}" not in retained)]
    write(args.output / "shortlist.json", components)
    start = {key: old_C_edits.get(key, "") for key in components}
    banks["C1"] = run_stage(args, manifest, args.output / "C1", banks["B1"], start, 10, cache)
    frozen = {}
    for name, bank in banks.items():
        path = args.output / f"{name}-frozen.json"
        if path.exists() and read(path) != bank:
            raise RuntimeError(f"Frozen bank changed: {name}")
        if not path.exists():
            write(path, bank)
        frozen[name] = sha(path.read_bytes())
    write(args.output / "locked.json", {"banks": frozen, "plan_sha": sha(plan_path.read_bytes())})

    results = {}
    for name, bank in banks.items():
        directory = args.output / f"evaluation-{name}"
        directory.mkdir(exist_ok=True)
        adapter = OASIS(args, directory, bank, name, manifest)
        adapter.cache = cache
        print(f"{name}: paired evaluation", flush=True)
        results[name] = {
            "expanded_train": summarize(adapter.rollouts({}, pairs(TRAIN, [51])), TRAIN),
            "validation": summarize(adapter.rollouts({}, pairs(VALIDATION, [52, 53])), VALIDATION),
            "fresh_test": summarize(adapter.rollouts({}, pairs(FRESH_TEST, [61, 62, 63])), FRESH_TEST),
        }
        write(args.output / "comparison.json", results)
    print("Complete: 4 banks evaluated across all splits.", flush=True)


if __name__ == "__main__":
    main()
