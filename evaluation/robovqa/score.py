"""Generate and score answers using NVIDIA's RoboVQA prompts and parser."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tools.eval.utils import input as official_inputs
from tools.eval.utils.output import parse_reasoning_response

from evaluation.robovqa.data import prepare
from tianyi.models.cosmos_reason1_7b.infer import (
    CONFIG,
    generate,
    load_model,
    prepare_inputs,
    video_messages,
)


def questions(rows):
    for position, row in enumerate(rows):
        pairs = row["qa_pairs"]
        if isinstance(pairs, dict):
            pairs = [pairs]
        for index, question in enumerate(pairs):
            video = Path(row["video"])
            task = official_inputs.InputStructure.from_dict(
                "robovqa", video.stem, question, index
            )
            yield position, task, video.name


def answer(model, processor, inputs, config, max_retries, generate_fn):
    sampling = config["sampling"]
    for retry in range(max_retries + 1):
        current = {
            **sampling,
            "max_new_tokens": sampling["max_new_tokens"] + 256 * retry,
            "temperature": min(sampling["temperature"] + 0.05 * retry, 0.9),
        }
        response = generate_fn(model, processor, inputs, seed=config["seed"], **current)
        letter, reasoning = parse_reasoning_response(response)
        if letter:
            break
    return response, letter, reasoning


def main(*, device="cuda:0", generate_fn=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["cosmos_reason1_7b"])
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model_config = json.loads(CONFIG.read_text())
    rows, videos = prepare(config, args.output_dir)
    tasks = list(questions(rows))
    if len(tasks) != config["question_count"]:
        raise ValueError(
            f"Expected {config['question_count']} RoboVQA questions, found {len(tasks)}"
        )
    model, processor = load_model(model_config, device)
    results = []
    with (args.output_dir / "predictions.jsonl").open("w") as predictions:
        for position, task, video in tasks:
            prompt = official_inputs.get_prompt(task, "reasoning")
            messages = video_messages(
                prompt[0]["content"],
                prompt[1]["content"],
                videos / video,
                model_config["fps"],
            )
            inputs = prepare_inputs(processor, messages, device)
            response, letter, reasoning = answer(
                model,
                processor,
                inputs,
                model_config,
                config["max_retries"],
                generate_fn,
            )
            row = {
                "position": position,
                "question_position": task.question_idx,
                "video_id": task.video_id,
                "correct_answer": task.correct_answer,
                "answer": letter,
                "reasoning": reasoning,
                "full_response": response,
                "is_correct": letter.lower() == task.correct_answer.lower(),
            }
            del inputs
            results.append(row)
            print(json.dumps(row), file=predictions, flush=True)

    result_dir = args.output_dir / "official_results"
    result_dir.mkdir(exist_ok=True)
    (result_dir / "robovqa.json").write_text(json.dumps(results, indent=2) + "\n")
    scorer = (
        Path(official_inputs.__file__).resolve().parents[1] / "calculate_accuracy.py"
    )
    subprocess.run([sys.executable, scorer, "--result_dir", result_dir], check=True)
    correct = sum(row["is_correct"] for row in results)
    metrics = {
        "correct_count": correct,
        "question_count": len(results),
        "accuracy": correct / len(results),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
