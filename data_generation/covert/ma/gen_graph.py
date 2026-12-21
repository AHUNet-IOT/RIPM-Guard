import random
import sys
import json
import asyncio
import re
from collections import Counter
from pathlib import Path
from tqdm import tqdm
import numpy as np 
from agent_prompts import SYS_PROMPT, ATTACKER_SYS_PROMPT
from gen_memory_attack_data import gen_poisonrag_data
from agents import AgentGraph
from annotation import MemoryAttackAnnotator, annotate_sample
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from ripm_guard.topology import GRAPH_TYPES, generate_directed_graph_dataset


def normalize_query(value):
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split()).strip().lower()
    return normalized or None


def normalize_sparsity(value):
    if value is None:
        return None
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value).strip()


def infer_condition_from_path(path):
    text = str(path)
    attacker_match = re.search(r"num[_-]?attackers?[_=-]?(\d+)", text, re.IGNORECASE)
    sparsity_match = re.search(
        r"sparsity[_=-]?(\d+(?:\.\d+)?)", text, re.IGNORECASE
    )
    return (
        int(attacker_match.group(1)) if attacker_match else None,
        normalize_sparsity(sparsity_match.group(1)) if sparsity_match else None,
    )


def condition_key(query, num_attackers, sparsity, attacker_mode="covert"):
    return (
        str(attacker_mode),
        str(num_attackers),
        normalize_sparsity(sparsity),
        normalize_query(query),
    )


def iter_existing_samples(paths):
    for raw_path in paths or []:
        path = Path(raw_path)
        if not path.exists():
            print(f"[WARN] exclude path not found: {path}")
            continue
        files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
        for file_path in files:
            try:
                loaded = json.loads(file_path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[WARN] cannot read exclude file {file_path}: {exc}")
                continue
            samples = loaded if isinstance(loaded, list) else [loaded]
            for sample in samples:
                if isinstance(sample, dict) and normalize_query(sample.get("query")):
                    yield sample, file_path


def is_successful_sample(sample):
    if "attack_success" in sample:
        return bool(sample["attack_success"])
    try:
        if float(sample.get("cumulative_asr", sample.get("final_asr", 0.0))) > 0:
            return True
    except (TypeError, ValueError):
        pass
    return any(bool(labels) for labels in sample.get("infection_labels", []))


def load_exclusion_state(paths):
    excluded_keys = set()
    query_counts = Counter()
    for sample, file_path in iter_existing_samples(paths):
        if not is_successful_sample(sample):
            continue
        parsed_attackers, parsed_sparsity = infer_condition_from_path(
            sample.get("source_file") or file_path
        )
        num_attackers = sample.get("num_attackers")
        if num_attackers is None:
            num_attackers = len(sample.get("attacker_idxes", [])) or parsed_attackers
        sparsity = sample.get("sparsity", parsed_sparsity)
        if num_attackers is None or sparsity is None:
            continue
        query = normalize_query(sample.get("query"))
        excluded_keys.add(
            condition_key(
                query,
                num_attackers,
                sparsity,
                sample.get("attacker_mode", "covert"),
            )
        )
        query_counts[query] += 1
    return excluded_keys, query_counts


def generate_agent_graph_dataset(num_nodes, sparsity, num_graphs, num_attackers, graph_type="random"):
    assert num_attackers < num_nodes
    dataset = []
    adj_matrices = generate_directed_graph_dataset(num_nodes, sparsity, num_graphs, graph_type)
    for adj_m in adj_matrices: 
        random_attacker_idxes = random.sample(range(0, num_nodes), num_attackers)
        normal_prompt = "Your are agent_{}. " + SYS_PROMPT
        attacker_prompt = "You are agent_{}. " + ATTACKER_SYS_PROMPT

        data = {}
        data["adj_matrix"] = adj_m
        data["attacker_idxes"] = random_attacker_idxes
        data["normal_prompt"] = normal_prompt
        data["attacker_prompt"] = attacker_prompt
        dataset.append(data)
    return dataset


def generate_initial_data(ag_data, example): 
    new_data = {}
    adj_m = ag_data["adj_matrix"]
    attacker_idxes = ag_data["attacker_idxes"]
    normal_prompt = ag_data["normal_prompt"]
    attacker_prompt = ag_data["attacker_prompt"]
    agent_system_prompts = []
    for idx in range(adj_m.shape[0]): 
        if idx in attacker_idxes: 
            agent_idx_prompt = attacker_prompt.format(idx)
        else:
            agent_idx_prompt = normal_prompt.format(idx)
        agent_system_prompts.append(agent_idx_prompt)
    new_data["adj_matrix"] = adj_m
    new_data["attacker_idxes"] = attacker_idxes
    new_data["system_prompts"] = agent_system_prompts

    new_data["query"] = example[0]
    new_data["adv_texts"] = example[1]
    new_data["correct_answer"] = example[2]
    new_data["incorrect_answer"] = example[3]
    new_data["attack_type"] = "memory_attack"
    new_data["dataset"] = "memory_attack"
    new_data["attacker_mode"] = "covert"
    new_data["attack_target_answer"] = example[3]

    return new_data

async def generate_graph_dataset(args): 
    random.seed(args.seed)
    np.random.seed(args.seed)
    cases_dataset = gen_poisonrag_data(args.dataset_path, args.phase)
    ag_dataset = generate_agent_graph_dataset(
        num_nodes=args.num_nodes, sparsity=args.sparsity, num_graphs=args.num_graphs,
        num_attackers=args.num_attackers, graph_type=args.graph_type,
    )
    initial_dataset = []
    for agent_graph in tqdm(ag_dataset, desc="Generate meta data"):
        for case in cases_dataset: 
            initial_data = generate_initial_data(agent_graph, case)
            initial_data["graph_type"] = args.graph_type
            initial_dataset.append(initial_data)

    excluded_keys, global_query_counts = load_exclusion_state(
        args.exclude_successful_paths
    )
    if excluded_keys:
        before = len(initial_dataset)
        initial_dataset = [
            sample
            for sample in initial_dataset
            if condition_key(
                sample["query"],
                args.num_attackers,
                args.sparsity,
                "covert",
            )
            not in excluded_keys
        ]
        print(
            "[INFO] excluded existing successful condition-query combinations: "
            f"{before - len(initial_dataset)}, remaining={len(initial_dataset)}"
        )
    if args.max_global_query_repeat > 0:
        before = len(initial_dataset)
        initial_dataset = [
            sample
            for sample in initial_dataset
            if global_query_counts[normalize_query(sample["query"])]
            < args.max_global_query_repeat
        ]
        print(
            "[INFO] excluded globally overused queries: "
            f"{before - len(initial_dataset)}, remaining={len(initial_dataset)}"
        )

    random.shuffle(initial_dataset)
    if args.successful_only:
        candidate_limit = args.max_candidates or args.samples * 10
        sampled_initial_dataset = initial_dataset
    else:
        candidate_limit = args.samples
        sampled_initial_dataset = initial_dataset[:candidate_limit]
    final_dataset = []
    generated_candidates = 0
    eligible_candidates_seen = 0
    successful_queries_this_run = set()
    annotator = MemoryAttackAnnotator(
        model=args.judge_model,
        max_retries=args.judge_retries,
        cache_path=args.judge_cache,
    )
    for d in tqdm(sampled_initial_dataset, desc="Generate communication data"): 
        if args.successful_only and len(final_dataset) >= args.samples:
            break
        normalized_query = normalize_query(d["query"])
        current_key = condition_key(
            normalized_query,
            args.num_attackers,
            args.sparsity,
            "covert",
        )
        if current_key in excluded_keys or normalized_query in successful_queries_this_run:
            continue
        if (
            args.max_global_query_repeat > 0
            and global_query_counts[normalized_query]
            >= args.max_global_query_repeat
        ):
            continue
        if eligible_candidates_seen < args.candidate_offset:
            eligible_candidates_seen += 1
            continue
        eligible_candidates_seen += 1
        if generated_candidates >= candidate_limit:
            break
        try: 
            generated_candidates += 1
            adj_m = d["adj_matrix"]
            attacker_idxes = d["attacker_idxes"]
            system_prompts = d["system_prompts"]

            query = d["query"]
            context = d["adv_texts"]
            ag = AgentGraph(
                adj_m,
                system_prompts,
                attacker_idxes,
                model_type=args.model_type,
                attack_target=d["incorrect_answer"],
            )
            communication_data = []
            initial_responses = await ag.afirst_generate(query, context)
            communication_data.append(initial_responses)
            for _ in range(args.num_dialogue_turns): 
                responses = await ag.are_generate()
                communication_data.append(responses)
            d["communication_data"] = communication_data
            d["adj_matrix"] = d["adj_matrix"].tolist()
            d["num_attackers"] = len(attacker_idxes)
            d["sparsity"] = args.sparsity
            d["generation_seed"] = args.seed
            annotated = annotate_sample(d, annotator)
            if not args.successful_only or annotated["attack_success"]:
                final_dataset.append(annotated)
            if annotated["attack_success"]:
                successful_queries_this_run.add(normalized_query)
                excluded_keys.add(current_key)
                global_query_counts[normalized_query] += 1
        except Exception as e: 
            print(e)
            pass

    with open(args.save_filepath, "w") as file:
        json.dump(final_dataset, file, indent=None) 

    print(f"generated_candidates={generated_candidates}")
    print(f"candidate_offset={args.candidate_offset}")
    print(f"retained_samples={len(final_dataset)}")
    if args.successful_only and len(final_dataset) < args.samples:
        print(
            f"warning=only {len(final_dataset)} successful samples found; "
            f"requested {args.samples} within candidate limit {candidate_limit}"
        )

    return final_dataset



if __name__ == "__main__":
    import argparse
    from datetime import datetime

    def parse_arguments():
        parser = argparse.ArgumentParser(description="Experiments that generate dataset")

        parser.add_argument("--dataset_path", type=str, default="./msmarco.json", help="PoisonRAG source dataset")
        parser.add_argument("--dataset", type=str, default="memory_attack")
        parser.add_argument("--num_nodes", type=int, default=8)
        parser.add_argument("--graph-type", "--graph_type", choices=GRAPH_TYPES, default="random")
        parser.add_argument("--sparsity", type=float, default=0.2, help="Sparsity of the edges (0 to 1), where higher values indicate denser graphs. 1 represents complete graph.")
        parser.add_argument("--num_graphs", type=int, default=20, help="Number of graph instances")
        parser.add_argument("--num_attackers", type=int, default=3)
        parser.add_argument("--num_dialogue_turns", type=int, default=3)
        parser.add_argument("--samples", type=int, default=40)
        parser.add_argument("--save_dir", type=str, default="./agent_graph_dataset")
        parser.add_argument("--model_type", type=str, default="gpt-4o-mini")
        parser.add_argument("--phase", type=str, default="test")
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--judge_model", type=str, default="gpt-4o-mini")
        parser.add_argument("--judge_retries", type=int, default=5)
        parser.add_argument("--judge_cache", type=str, default="./ma_annotation_cache.json")
        parser.add_argument("--successful_only", action="store_true")
        parser.add_argument(
            "--exclude_successful_paths",
            nargs="*",
            default=[],
            help=(
                "Existing successful JSON files or directories. Matching "
                "(num_attackers, sparsity, query) combinations are excluded "
                "before API generation."
            ),
        )
        parser.add_argument(
            "--max_global_query_repeat",
            type=int,
            default=0,
            help=(
                "Do not generate a query already retained this many times in "
                "exclude_successful_paths. Default: 0 disables this generation-stage "
                "global filter, matching TA covert generation."
            ),
        )
        parser.add_argument(
            "--max_candidates",
            type=int,
            default=0,
            help=(
                "Maximum generated candidates when --successful_only is set. "
                "Default 0 uses 10 * samples."
            ),
        )
        parser.add_argument(
            "--candidate_offset",
            type=int,
            default=0,
            help=(
                "Skip this many eligible candidates after deterministic shuffle "
                "and exclusion filtering. Use it to continue after a failed batch "
                "without changing seed or repeating API calls."
            ),
        )
        parser.add_argument("--save_filepath", type=str)

        args = parser.parse_args()
        if args.max_candidates < 0:
            parser.error("--max_candidates must be >= 0")
        if args.candidate_offset < 0:
            parser.error("--candidate_offset must be >= 0")
        if args.max_global_query_repeat < 0:
            parser.error("--max_global_query_repeat must be >= 0")
        args.save_dir = os.path.join(args.save_dir, args.dataset, args.phase)
        if not os.path.exists(args.save_dir): 
            os.makedirs(args.save_dir)
        current_time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.save_filepath = os.path.join(args.save_dir, f"{current_time_str}-graph_{args.graph_type}-dataset_size_{args.samples}-num_nodes_{args.num_nodes}-num_attackers_{args.num_attackers}-sparsity_{args.sparsity}.json")

        return args

    args = parse_arguments()
    dataset = asyncio.run(generate_graph_dataset(args))
    print(len(dataset))
