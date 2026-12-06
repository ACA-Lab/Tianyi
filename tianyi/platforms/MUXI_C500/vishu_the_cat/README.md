# Vishu the Cat on MetaX C500

Vishu the Cat is a Stable Diffusion checkpoint fine-tuned to generate illustrations of Vishu. Both platforms use the same FP16 weights, 512 × 512 output, 25 PNDM steps, guidance 7.5, and an empty negative prompt. C500 uses eager CLIP attention and the MACA compatibility mode for CUDA random draws. [Published checkpoint](https://huggingface.co/Apocalypse-19/Vishu-the-Cat/tree/a25c72318a87d57fd8e3ee8b485081e4b5355aa6)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/vishu_the_cat/run.sh \
  --prompt 'Vishu the cat sitting by a window' --seed 42 --output /outputs/vishu.png
```

## Evaluation

Both platforms scored **0.7250** mean category accuracy using the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vishu_the_cat
```
