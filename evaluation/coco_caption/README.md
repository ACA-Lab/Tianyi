# COCO captioning

Generate one caption for each of 25 COCO val2014 images using greedy decoding, a 512-token limit and seeds 42 through 66. Each image has five human captions, except image 179869, which has six. The evaluator downloads the original JPEGs, uses every reference for that image and writes corpus and per-image scores to `metrics.json`. [COCO dataset](https://cocodataset.org/#download) · [Frozen samples](samples.json)

The A100 runs lowercased captions, normalized curly apostrophes and extracted alphanumeric words with internal apostrophes. CIDEr-D uses 1–4-grams, sigma 6 and document frequencies from these 25 images. BLEU-1 through BLEU-4 use closest-reference lengths. Compare scores within this subset and tokenizer. [Scoring code](https://github.com/salaniz/pycocoevalcap/tree/a24f74c408c918f1f4ec34e9514bc8a76ce41ffd)

```bash
python3 evaluation/coco_caption/evaluate.py --model qwen25_vl_3b_instruct
```

## Image captioning on MetaX C500

The C500 captioning models use the same 25 images, references and scorer. Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.coco_caption.evaluate_MUXIC500 --model qwen25_vl_3b_instruct
python3 -m evaluation.coco_caption.evaluate_MUXIC500 --model qwen25_vl_7b_instruct
python3 -m evaluation.coco_caption.evaluate_MUXIC500 --model qwen3_vl_4b_instruct
python3 -m evaluation.coco_caption.evaluate_MUXIC500 --model qwen3_vl_8b_instruct
python3 -m evaluation.coco_caption.evaluate_MUXIC500 --model qwen3_vl_8b_thinking_max_gguf
python3 -m evaluation.coco_caption.evaluate_MUXIC500 --model llava_llama3_8b_v11
```

Each run saves `requests.jsonl`, `captions/` and `metrics.json` under `outputs/<model>/coco_caption25_muxic500/`. Add `--score-only` to rescore the captions. For a previous C500 run, also pass `--output-dir` with the directory that contains `captions/`.

## Text-to-image CLIPScore on MetaX C500

The Stable Diffusion 3.5 Large evaluation downloads the COCO val2014 captions. It uses the first caption for each of the 5,000 lowest image IDs, ordered by image ID, with seeds 2,227 through 7,226. OpenAI CLIP ViT-L/14 scores each generated image against its caption using cosine similarity multiplied by 100. [COCO annotations](https://cocodataset.org/#download) · [OpenAI CLIP](https://github.com/openai/CLIP)

```sh
python3 -m evaluation.coco_caption.evaluate_MUXIC500
```

For a [matching A100 run](../../tianyi/platforms/MUXI_C500/stable_diffusion_3_5_large/README.md#matching-a100-run),
use `dataset=coco_caption` to generate images from the same prompts and seeds.
