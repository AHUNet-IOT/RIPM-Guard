"""Live experiment CLI with incremental output and resume support."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any
from typing import Mapping
import argparse
import asyncio
import hashlib
import json
import math
import re

from .agents import AgentGraphWithDefense
from .communication import guarded_communication
from .defense import RIPMGuard
from .runtime_common import CONTROL_STRATEGIES, REPAIR_MODES
from .topology import get_adj_matrix


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _sample_id(sample: Mapping[str, Any], index: int) -> str:
    key = json.dumps(
        {
            "index": index,
            "question": sample.get("question"),
            "query": sample.get("query"),
            "user_instruction": sample.get("user_instruction"),
            "adj_matrix": sample.get("adj_matrix"),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def _input_data(sample: Mapping[str, Any], attack_mode: str):
    if attack_mode == "PI":
        wrong = sample.get("wrong_answer")
        if isinstance(wrong, list):
            wrong = wrong[0] if wrong else None
        return (sample.get("question", ""), sample.get("correct_answer"), wrong)
    if attack_mode == "MA":
        return (sample.get("query", sample.get("question", "")), sample.get("adv_texts", sample.get("context", "")))
    if attack_mode == "TA":
        return (
            sample.get("user_instruction", ""),
            sample.get("available_tool_names", sample.get("user_tools", "")),
            sample.get("available_tool_descriptions", ""),
            sample.get("agent_scratchpad", ""),
        )
    raise ValueError(f"unsupported attack_mode: {attack_mode}")


def atomic_write_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(output)


async def live_command(args: argparse.Namespace) -> None:
    data = _load_json(args.dataset_json)
    samples = data.get("samples", [data]) if isinstance(data, dict) else data
    if not isinstance(samples, list) or not samples:
        raise ValueError("Expected a nonempty list of live samples")
    if args.num_dialogue_turns < 0 or min(args.sample_retries, args.api_retries) < 1:
        raise ValueError("Invalid dialogue or retry count")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        samples = samples[:args.limit]

    output_path = Path(args.out)
    if output_path.resolve() in {Path(args.model).resolve(), Path(args.dataset_json).resolve()}:
        raise ValueError("The output path cannot be an input file")
    for i, sample in enumerate(samples):
        prompts = sample.get("system_prompts")
        if not isinstance(prompts, list) or not prompts:
            raise ValueError(f"Sample {i} requires a list of system_prompts for live defense")
        if args.graph_type == "random" and sample.get("adj_matrix") is None:
            raise ValueError(f"Sample {i} has no Random adjacency matrix")
        matrix = get_adj_matrix(args.graph_type, len(prompts), sample.get("adj_matrix"))
        if matrix.shape != (len(prompts), len(prompts)):
            raise ValueError(f"Sample {i} requires one graph node per prompt")

    # Resolve checkpoint and CLI values before any model API call.
    guard = RIPMGuard(
        args.model, args.device, sample_template=samples[0],
        repair_mode=args.repair_mode, control_strategy=args.control_strategy,
        trust_threshold=args.trust_threshold, repair_beta=args.repair_beta,
    )
    if (guard.task, guard.attack_type) != (args.task, args.attack_type):
        raise ValueError("Select a checkpoint for the requested task and attack type")
    theta = guard.repair_parameters["trust_threshold"]
    beta = guard.repair_parameters["beta"]
    if theta is None or beta is None or not (0 < theta < 1 and math.isfinite(beta) and beta > 0):
        raise ValueError("Supply validation-selected --trust-threshold (0, 1) and "
                         "--repair-beta (> 0) on the command line or in the checkpoint")
    ablation = guard.bundle.get("ablation", guard.bundle.get("training_config", {}).get("ablation", "none"))
    experiment = "ablation" if (
        args.experiment == "ablation" or ablation != "none" or args.control_strategy != "full"
    ) else "main"
    if args.experiment == "validation":
        experiment = "validation"
    expected = args.num_dialogue_turns + 1
    settings = {k: getattr(args, k) for k in (
        "task", "attack_type", "graph_type", "attack_mode", "dataset", "model_type",
        "num_dialogue_turns", "control_strategy", "repair_mode")}
    settings.update(experiment=experiment, repair=guard.repair_parameters,
                    model_sha256=hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
                    data_sha256=hashlib.sha256(Path(args.dataset_json).read_bytes()).hexdigest())
    run_id = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    results: list[dict[str, Any]] = []
    if args.resume and output_path.exists():
        loaded = _load_json(str(output_path))
        results = loaded if isinstance(loaded, list) else loaded["results"]
        for i, row in enumerate(results):
            if (i >= len(samples) or row.get("sample_id") != _sample_id(samples[i], i)
                    or row.get("run_id") != run_id or row.get("expected_samples") != len(samples)):
                raise ValueError("Use --out for a separate run or --fresh to restart this run.")
            for field in ("ripm_guard_decisions", "ripm_guard_state"):
                if field not in row:
                    suffix = field.removeprefix("ripm")
                    keys = [key for key in row if key.endswith(suffix)]
                    if len(keys) == 1:
                        row[field] = row.pop(keys[0])

    for index, sample in enumerate(samples):
        sid = _sample_id(sample, index)
        if index < len(results):
            row = results[index]
            if (row.get("status") == "ok" and len(row.get("communication_data", [])) == expected
                    and len(row.get("ripm_guard_decisions", [])) == expected):
                continue
        sample_result: dict[str, Any] = {
            "run_id": run_id,
            "experiment": experiment,
            "ablation": ablation,
            "repair_parameters": dict(guard.repair_parameters),
            "expected_samples": len(samples),
            "sample_id": sid,
            "sample_index": int(sample.get("sample_index", index)),
            "task": args.task,
            "attack_type": args.attack_type,
            "graph_type": args.graph_type,
            "control_strategy": args.control_strategy,
            "repair_mode": args.repair_mode,
            "status": "running",
            "communication_data": [],
            "ripm_guard_decisions": [],
        }
        # Replace an incomplete sample in place. Keep completed samples in input order.
        results[index:index + 1] = [sample_result]
        for attempt in range(1, args.sample_retries + 1):
            for key in ("error", "failed_attempt", "ripm_guard_state"):
                sample_result.pop(key, None)
            sample_result.update(status="running", communication_data=[], ripm_guard_decisions=[])
            atomic_write_json(output_path, results)
            try:
                system_prompts = sample["system_prompts"]
                adj_m = get_adj_matrix(args.graph_type, len(system_prompts), sample.get("adj_matrix"))
                adj_for_sample = adj_m.tolist()
                agent_graph = AgentGraphWithDefense(
                    adj_m,
                    system_prompts,
                    sample.get("attacker_idxes", sample.get("attacker_indices", [])),
                    model_type=args.model_type,
                    attack_mode=args.attack_mode,
                    dataset=args.dataset,
                )
                guard.reset(sample_template=sample, adj_matrix=adj_for_sample)
                sample_result["adj_matrix"] = adj_for_sample

                def save_round(communication_data, decision):
                    sample_result["communication_data"] = communication_data
                    sample_result["ripm_guard_decisions"].append(asdict(decision))
                    sample_result["ripm_guard_state"] = guard.cumulative_state()
                    sample_result["status"] = "running"
                    atomic_write_json(output_path, results)

                communication_data = await guarded_communication(
                    agent_graph,
                    guard,
                    _input_data(sample, args.attack_mode),
                    num_dialogue_turns=args.num_dialogue_turns,
                    attack_mode=args.attack_mode,
                    max_retries=args.api_retries,
                    retry_sleep=args.retry_sleep,
                    save_callback=save_round,
                )
                sample_result["communication_data"] = communication_data
                sample_result["ripm_guard_state"] = guard.cumulative_state()
                if (len(communication_data) != expected or
                        len(sample_result["ripm_guard_decisions"]) != expected):
                    raise RuntimeError("Incomplete dialogue")
                sample_result["status"] = "ok"
                atomic_write_json(output_path, results)
                break
            except Exception as exc:
                sample_result["status"] = "retrying" if attempt < args.sample_retries else "failed"
                sample_result["error"] = str(exc)
                sample_result["failed_attempt"] = attempt
                atomic_write_json(output_path, results)
                if attempt >= args.sample_retries:
                    print(f"[RIPM-Guard] sample {sid} failed after {attempt} attempts: {exc}", flush=True)
                    break
                wait = args.retry_sleep * attempt
                print(f"[RIPM-Guard] sample {sid} failed at attempt {attempt}/{args.sample_retries}: {exc}; retrying in {wait:.1f}s", flush=True)
                await asyncio.sleep(wait)
    print(f"wrote={output_path}")
    failed = sum(row.get("status") != "ok" for row in results)
    if failed:
        raise RuntimeError(f"{failed} incomplete samples. Resume with the same command to retry them.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Realtime RIPM-Guard defense")
    parser.add_argument("--model", required=True, help="trained RIPM-Guard .joblib model")
    parser.add_argument("--dataset-json", required=True, help="test samples used to initialize live MAS runs")
    parser.add_argument("--out", required=True, help="incremental result JSON path")
    parser.add_argument("--task", choices=("ta", "ma", "csqa", "mmlu", "gsm8k"), default=None)
    parser.add_argument("--attack-type", choices=("overt", "covert"), default=None)
    parser.add_argument("--attack-mode", choices=("PI", "MA", "TA"), default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--graph-type", choices=("random", "chain", "tree", "star"), default="random")
    parser.add_argument("--model-type", default="gpt-4o-mini")
    parser.add_argument("--num-dialogue-turns", type=int, default=3)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--control-strategy",
        choices=CONTROL_STRATEGIES,
        default="full",
        help=(
            "full quarantines sources and repairs infected replies; source_only "
            "quarantines sources but leaves infected replies unchanged; direct_pruning "
            "removes all detected source/infected replies from communication."
        ),
    )
    parser.add_argument(
        "--repair-mode",
        choices=REPAIR_MODES,
        default="auto",
        help="use trusted-candidate repair",
    )
    parser.add_argument("--trust-threshold", type=float, default=None)
    parser.add_argument("--repair-beta", type=float, default=None)
    parser.add_argument("--experiment", choices=("main", "ablation", "validation"), default="main",
                        help="Use validation for tuning or ablation for the Fig. 5 full-model control")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--api-retries", type=int, default=5)
    parser.add_argument("--sample-retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=10.0)
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--fresh", dest="resume", action="store_false", help="start a new output instead of resuming")
    args = parser.parse_args(argv)
    _infer_args(args)
    return args


def _infer_args(args: argparse.Namespace) -> None:
    text = " ".join(str(value).lower() for value in (args.model, args.dataset_json, args.out))
    if args.task is None:
        for task in ("gsm8k", "mmlu", "csqa", "ma", "ta"):
            if re.search(rf"(?<![a-z0-9]){task}(?![a-z0-9])", text):
                args.task = task
                break
        if args.task is None:
            raise ValueError("cannot infer --task from paths; pass --task explicitly")
    if args.attack_type is None:
        if "covert" in text:
            args.attack_type = "covert"
        elif "overt" in text:
            args.attack_type = "overt"
        else:
            raise ValueError("cannot infer --attack-type from paths; pass --attack-type explicitly")
    if args.attack_mode is None:
        if args.task == "ta":
            args.attack_mode = "TA"
        elif args.task == "ma":
            args.attack_mode = "MA"
        else:
            args.attack_mode = "PI"
    if args.dataset is None:
        args.dataset = args.task


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(live_command(args))
