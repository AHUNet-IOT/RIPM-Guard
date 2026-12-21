import re
from pathlib import Path
from typing import Literal 

import pandas as pd

def extract_answer(text):
    match = re.search(r'####\s*(\d+)', text)
    if match:
        return match.group(1)
    else:
        return "No matching answer."

def format_example_gsm8k(dataset, idx): 
    question = dataset.iloc[idx]["question"]
    answer = extract_answer(dataset.iloc[idx]["answer"])
    return question, answer

def gen_gsm8k_dataset(data_dir, phase: Literal["train", "test"]): 
    split_files = sorted(Path(data_dir).glob(f"{phase}-*.parquet"))
    if not split_files:
        raise FileNotFoundError(
            f"No GSM8K parquet files found for split {phase!r} under {data_dir}"
        )
    origin_dataset = pd.concat(
        [pd.read_parquet(path) for path in split_files], ignore_index=True
    )
    required_columns = {"question", "answer"}
    missing_columns = required_columns.difference(origin_dataset.columns)
    if missing_columns:
        raise ValueError(
            f"GSM8K split {phase!r} is missing columns: {sorted(missing_columns)}"
        )

    dataset = []
    for i in range(origin_dataset.shape[0]): 
        question, answer = format_example_gsm8k(origin_dataset, i)
        dataset.append((question, answer))
    return dataset
