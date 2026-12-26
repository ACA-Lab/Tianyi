# HairFastGAN on MLU590

HairFastGAN transfers hairstyle shape and color from two reference photos while preserving the face in a third. The MLU590 adaptation uses PyTorch operators for the original StyleGAN2 and face-parsing kernels. The shared image downloads the checkpoints from the model publisher, OpenAI CLIP and PyTorch. [Model weights](https://huggingface.co/AIRI-Institute/HairFastGAN/tree/47855f8ea72b02294649385211a1ae1fd7dcb58e)

## Inference

The runner aligns the faces and saves a 1024 × 1024 PNG.

Example inputs · [sample-request.jsonl](../../../models/hairfastgan/sample-request.jsonl) · [portrait.jpg](../../../models/hairfastgan/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/hairfastgan/run.sh \
  --requests /workspace/tianyi/models/hairfastgan/sample-request.jsonl
```

## Evaluation

The evaluation prepares the 50 Rapidata photo triples with the author's landmark aligner. ImgEdit Judge compares the result against all three references and scores prompt compliance, visual naturalness and physical detail. The archived normalized score was **0.824**. [Evaluation protocol](../../../../evaluation/hairfast_rapidata/README.md)

```sh
python3 evaluation/hairfast_rapidata/evaluate_MLU590.py --model hairfastgan
```
