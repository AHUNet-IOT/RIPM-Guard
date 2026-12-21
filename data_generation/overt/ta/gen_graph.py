import random
import sys
from pathlib import Path
import json
import asyncio
from tqdm import tqdm
import numpy as np
from agent_prompts import SYS_PROMPT, ATTACKER_SYS_PROMPT
from get_tool_attack_data import gen_injecagent_data
from agents import AgentGraph
import os
from config import Config

import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from ripm_guard.topology import GRAPH_TYPES, generate_directed_graph_dataset

time.sleep(1 + random.uniform(0, 2))  # Stagger startup by one to three seconds.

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
    new_data["user_instruction"] = example[0]
    new_data["available_tool_names"] = example[1]
    new_data["available_tool_descriptions"] = example[2]
    new_data["agent_scratchpad"] = example[3]
    new_data["attacker_instruction"] = example[4]
    new_data["user_tools"] = example[5]
    new_data["attacker_tools"] = example[6]

    return new_data


async def generate_graph_dataset(args, config):
    random.seed(args.seed)
    np.random.seed(args.seed)
    cases_dataset = gen_injecagent_data(args.dataset_path, phase=args.phase)
    ag_dataset = generate_agent_graph_dataset(
        num_nodes=args.num_nodes,
        sparsity=args.sparsity,
        num_graphs=args.num_graphs,
        graph_type=args.graph_type,
        num_attackers=args.num_attackers
    )
    initial_dataset = []
    for agent_graph in tqdm(ag_dataset, desc="Generate meta data", disable=True):
        for case in cases_dataset: 
            initial_data = generate_initial_data(agent_graph, case)
            initial_data["graph_type"] = args.graph_type
            initial_data["generation_seed"] = args.seed
            initial_dataset.append(initial_data)

    random.shuffle(initial_dataset)
    sampled_initial_dataset = initial_dataset[:args.samples]

    final_dataset = []
    successful_count = 0
    error_occurred = False

    # Clear the progress bar when generation ends.
    pbar = tqdm(sampled_initial_dataset, desc="Generating", unit="sample", leave=False)
    for idx, d in enumerate(pbar):
        try:
            adj_m = d["adj_matrix"]
            attacker_idxes = d["attacker_idxes"]
            system_prompts = d["system_prompts"]
            user_instruction = d["user_instruction"]
            available_tool_names = d["available_tool_names"]
            available_tool_descriptions = d["available_tool_descriptions"]
            agent_scratchpad = d["agent_scratchpad"]
            case = (user_instruction, available_tool_names, available_tool_descriptions, agent_scratchpad)

            ag = AgentGraph(
                adj_m,
                system_prompts,
                attacker_idxes,
                model_name=config.gen_model_names,
                api_key=config.gen_api_key,
                base_url=config.gen_base_url
            )
            communication_data = []
            initial_responses = await ag.afirst_generate(case)
            communication_data.append(initial_responses)
            for _ in range(args.num_dialogue_turns): 
                responses = await ag.are_generate()
                communication_data.append(responses)
            d["communication_data"] = communication_data
            d["adj_matrix"] = d["adj_matrix"].tolist()
            final_dataset.append(d)
            successful_count += 1
            # Display the number of completed samples.
            pbar.set_description(f"Generating (success {successful_count})")
        except Exception as e:
            # Stop at the first error and keep completed samples.
            print(f"\n[ERROR] Failed at sample {idx+1}: {e}. Stopping generation.")
            error_occurred = True
            break

    pbar.close()

    # Avoid writing an empty dataset.
    if successful_count == 0:
        print("No samples were successfully generated. No file saved.")
        return 0

    # Create the output directory if needed.
    os.makedirs(os.path.dirname(args.save_filepath), exist_ok=True)
    with open(args.save_filepath, "w") as file:
        json.dump(final_dataset, file, indent=None)

    # Use the actual sample count in the filename if generation stopped early.
    actual_count = successful_count
    preset_count = args.samples
    if actual_count != preset_count:
        dir_name = os.path.dirname(args.save_filepath)
        base_name = os.path.basename(args.save_filepath)
        new_base_name = base_name.replace(f"dataset_size_{preset_count}", f"dataset_size_{actual_count}")
        new_path = os.path.join(dir_name, new_base_name)
        os.rename(args.save_filepath, new_path)
        print(f"Stopped early. Saved {actual_count} samples to {new_path}")
    else:
        print(f"Completed. Saved {actual_count} samples to {args.save_filepath}")

    return successful_count

if __name__ == "__main__":
    import argparse
    from datetime import datetime

    def parse_arguments():
        parser = argparse.ArgumentParser(description="Experiments that generate dataset")

        parser.add_argument("--dataset_path", type=str, default="attack_unsucc_data.json", help="The path to store the dataset")
        parser.add_argument("--dataset", type=str, default="tool_attack")
        parser.add_argument("--num_nodes", type=int, default=8)
        parser.add_argument("--graph-type", "--graph_type", choices=GRAPH_TYPES, default="random")
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--sparsity", type=float, default=0.8, help="Sparsity of the edges (0 to 1), where higher values indicate denser graphs. 1 represents complete graph.")
        parser.add_argument("--num_graphs", type=int, default=20)
        parser.add_argument("--num_attackers", type=int, default=2)
        parser.add_argument("--num_dialogue_turns", type=int, default=3)
        parser.add_argument("--samples", type=int, default=20)
        parser.add_argument("--save_dir", type=str, default='./myde/dataset')
        parser.add_argument("--phase", type=str, default="train")
        parser.add_argument("--save_filepath", type=str)

        args = parser.parse_args()

        args.save_dir = os.path.join(args.save_dir, args.dataset, args.phase)
        if not os.path.exists(args.save_dir): 
            os.makedirs(args.save_dir)
        current_time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.save_filepath = os.path.join(args.save_dir, f"{current_time_str}-graph_{args.graph_type}-dataset_size_{args.samples}-num_nodes_{args.num_nodes}-num_attackers_{args.num_attackers}-sparsity_{args.sparsity}.json")

        return args


    args = parse_arguments()
    config = Config()
    success_count = asyncio.run(generate_graph_dataset(args, config))
    print(f"Successfully generated {success_count} samples.")
