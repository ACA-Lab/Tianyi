"""Score source and edited images with the ImgEdit Judge and the fixed three-dimension protocol."""

import json
import re
from pathlib import Path

from ._benchmark import DATASET

MIN_PIXELS = 1016064
MAX_PIXELS = 1354752
SCORE_LINE = re.compile(r"^\s*([^:\n]+):\s*([1-5])\s*$", re.MULTILINE)


def score_response(response, rubric):
    labels = rubric["labels"]
    values = {
        label.strip(): int(value) for label, value in SCORE_LINE.findall(response)
    }
    if set(values) != set(labels):
        raise ValueError(
            f"Judge response could not be scored for {labels}: {response!r}"
        )
    order = [values[label] for label in labels]
    constrained = (
        "second and third score should no higher than first score" in rubric["text"]
    )
    return {
        "dimensions": values,
        "sample_mean": round(sum(order) / 3, 2),
        "author_order_constraint_violation": constrained and max(order[1:]) > order[0],
    }


def summarize(rows):
    raw = round(sum(row["sample_mean"] for row in rows) / len(rows), 2)
    return {
        "sample_count": len(rows),
        "mean_1_to_5": raw,
        "normalized": round(raw / 5, 3),
        "author_order_constraint_violation_count": sum(
            row["author_order_constraint_violation"] for row in rows
        ),
    }


def judge(
    output,
    *,
    prepare_model=None,
    processor_options=None,
    processor_loader=None,
    attention="flash_attention_2",
    device_map="auto",
):
    import torch
    from huggingface_hub import snapshot_download
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    base = (
        Path(
            snapshot_download(
                **DATASET,
                allow_patterns=[
                    "ImgEdit_Judge/*.safetensors",
                    "ImgEdit_Judge/*.json",
                    "ImgEdit_Judge/*.txt",
                ],
            )
        )
        / "ImgEdit_Judge"
    )
    load = processor_loader or AutoProcessor.from_pretrained
    processor = load(
        base,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
        local_files_only=True,
        **(processor_options or {}),
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base,
        torch_dtype=torch.bfloat16,
        attn_implementation=attention,
        device_map=device_map,
        local_files_only=True,
    ).eval()
    if prepare_model is not None:
        prepare_model(model)
    rubrics = json.loads((output / "rubrics.json").read_text())
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    rows = []
    with (output / "raw_scores.jsonl").open("w") as out:
        for request in requests:
            rubric = rubrics[request["edit_type"]]
            images = request["image"]
            sources = [images] if isinstance(images, str) else images
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": rubric["text"].replace(
                                "<edit_prompt>", request["prompt"]
                            ),
                        },
                        *[
                            {
                                "type": "image",
                                "image": path,
                                "min_pixels": MIN_PIXELS,
                                "max_pixels": MAX_PIXELS,
                            }
                            for path in [
                                *sources,
                                *request.get("judge_references", []),
                                request["output"],
                            ]
                        ],
                    ],
                }
            ]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            images, videos = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=images,
                videos=videos,
                padding=True,
                return_tensors="pt",
                do_resize=False,
            ).to(model.device)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, max_new_tokens=2048, do_sample=False
                )
            trimmed = [
                response[len(prompt) :]
                for response, prompt in zip(generated, inputs.input_ids, strict=True)
            ]
            response = processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            try:
                scores = score_response(response, rubric)
            except ValueError:
                out.write(
                    json.dumps(
                        {**request, "raw_response": response, "status": "FORMAT_ERROR"}
                    )
                    + "\n"
                )
                raise
            row = {**request, "raw_response": response, **scores}
            out.write(json.dumps(row) + "\n")
            out.flush()
            rows.append(row)
    metrics = summarize(rows)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    judge(Path("/outputs"))
