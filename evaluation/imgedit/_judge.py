"""Score source and edited images with the ImgEdit Judge and the fixed three-dimension protocol."""

import argparse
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
    primary_excluded=(),
    model_dir=None,
    device_map="auto",
    packed_vision=False,
    sdpa=False,
    fast_processor=False,
):
    import torch
    from huggingface_hub import snapshot_download
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    if primary_excluded:
        excluded = set(primary_excluded)
        if not excluded < {request["sample_id"] for request in requests}:
            raise ValueError("Primary exclusions must name a proper subset of requests")
        requests = [row for row in requests if row["sample_id"] not in excluded]

    if model_dir is None:
        model_dir = (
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
    cpu_judge = device_map == "cpu"
    npu_judge = device_map == "npu:0"
    if npu_judge:
        import transformers

        if transformers.__version__ == "4.51.3":
            from . import _ascend451

            _ascend451.install()
        torch.npu.set_device(0)
        device_map = {"": "npu:0"}
    processor_options = (
        {"use_fast": fast_processor} if cpu_judge or npu_judge or fast_processor else {}
    )
    if cpu_judge:
        torch.set_num_threads(24)
    processor = AutoProcessor.from_pretrained(
        model_dir,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
        local_files_only=True,
        **processor_options,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa"
        if cpu_judge or packed_vision or sdpa
        else "flash_attention_2",
        device_map=device_map,
        local_files_only=True,
    ).eval()
    if packed_vision:
        from ._packed_vision import use_packed_attention

        use_packed_attention(model.visual.blocks[0].attn)
    rubrics = json.loads((output / "rubrics.json").read_text())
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
    if primary_excluded:
        metrics["primary_subset"] = {
            **metrics,
            "excluded_sample_ids": list(primary_excluded),
        }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-exclude", nargs="+", default=())
    parser.add_argument("--packed-vision", action="store_true")
    parser.add_argument("--sdpa", action="store_true")
    parser.add_argument("--fast-processor", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()
    judge(
        Path("/outputs"),
        primary_excluded=args.primary_exclude,
        model_dir=args.model_dir,
        device_map=args.device_map,
        packed_vision=args.packed_vision,
        sdpa=args.sdpa,
        fast_processor=args.fast_processor,
    )
