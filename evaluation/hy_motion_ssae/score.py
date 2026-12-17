"""Judge the motion videos against their SSAE questions and report the Yes fraction."""

import argparse
import json
import re
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from evaluation.hy_motion_ssae.render import render
from tianyi.models.modelscope_files import download_files

PROMPT = Path(__file__).with_name("judge_prompt.txt").read_text()
CORRECTION = Path(__file__).with_name("judge_correction.txt").read_text().strip()


@torch.inference_mode()
def ask(model, processor, video, prompt):
    contents = [
        {"type": "video", "video": str(video), "fps": 4.0},
        {"type": "text", "text": prompt},
    ]
    messages = [{"role": "user", "content": contents}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    images, videos, options = process_vision_info(messages, return_video_kwargs=True)
    inputs = processor(
        text=[text],
        images=images,
        videos=videos,
        padding=True,
        return_tensors="pt",
        **options,
    ).to(model.device)
    tokens = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    response = processor.batch_decode(
        tokens[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )[0].strip()
    return response, json.loads(
        response[response.index("[") : response.rindex("]") + 1]
    )


def normalize(answer, question):
    value = answer.strip().lower()
    if value in {"yes", "no"}:
        return value
    question = question.lower()
    if (
        value
        and value in question
        and not re.search(
            r"\b(not|never|without|except|unless|if|although|however|but|instead|rather than)\b",
            question,
        )
    ):
        return "yes"
    raise ValueError(f"Invalid SSAE answer {answer!r} for {question!r}")


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    rows = json.loads((output / "examples.json").read_text())
    render(rows, output)
    judge = download_files(
        **json.loads(Path(__file__).with_name("judge.json").read_text())
    )
    processor = AutoProcessor.from_pretrained(judge)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        judge, torch_dtype=torch.float16, device_map=device
    ).eval()
    yes = total = 0
    with (output / "answers.jsonl").open("w") as answers:
        for row in rows:
            questions = row["questions"]
            prompt = PROMPT.format(
                questions="\n".join(
                    f"{i}. {q['question']}" for i, q in enumerate(questions, 1)
                )
            )
            video = output / "videos" / f"{row['idx']}.mp4"
            raw, entries = ask(model, processor, video, prompt)
            if len(entries) == len(questions) and any(
                str(e.get("answer", "")).strip().lower() not in {"yes", "no"}
                for e in entries
            ):
                raw, entries = ask(
                    model, processor, video, prompt + "\n\n" + CORRECTION
                )
            details = []
            for question, entry in zip(questions, entries, strict=True):
                value = normalize(str(entry.get("answer", "")), question["question"])
                yes += int(value == "yes")
                total += 1
                details.append(
                    {
                        **entry,
                        "question": question["question"],
                        "original_answer": entry.get("answer"),
                        "answer": value,
                    }
                )
            answers.write(
                json.dumps(
                    {
                        "idx": row["idx"],
                        "category": row["category"],
                        "raw_response": raw,
                        "questions": details,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    summary = {
        "videos": len(rows),
        "questions": total,
        "yes": yes,
        "SSAE_Qwen2.5-VL-3B_YesRate": yes / total,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
