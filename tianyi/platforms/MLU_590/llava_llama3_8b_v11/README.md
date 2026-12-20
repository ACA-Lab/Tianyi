# LLaVA Llama 3 8B v1.1 on MLU590

LLaVA generates a short caption for an RGB image. The launcher loads XTurner's
checkpoint and processor, then decodes on MLU590 in FP16 with greedy sampling
and a 512-token limit.
[Checkpoint](https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-transformers/tree/b20fb3040caaf5d0b3751c0d86a94efdf5bb007d)

## Inference

Save the photo to caption as `outputs/photo.jpg` in the repository root.

```sh
bash tianyi/platforms/MLU_590/llava_llama3_8b_v11/run.sh --image /outputs/photo.jpg --output /outputs/caption.txt
```

## Evaluation

```sh
python3 evaluation/coco_caption/evaluate_MLU590.py --model llava_llama3_8b_v11
```

The benchmark downloads 25 COCO val2014 images and compares the captions
with the recorded references using the shared CIDEr-D and BLEU scorer.
[COCO caption evaluation](../../../../evaluation/coco_caption/README.md)
