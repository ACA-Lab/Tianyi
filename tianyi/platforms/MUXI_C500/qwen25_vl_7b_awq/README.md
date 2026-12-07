# Qwen2.5-VL-7B-Instruct-AWQ on MetaX C500

This vision-language model answers questions about an RGB image. The C500 adapter selects AutoAWQ's PyTorch GEMM implementation for the original packed 4-bit checkpoint. Both platforms use FP16 compute, SDPA, the slow image processor and greedy decoding with up to 16 new tokens. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ/tree/536a35794df8831aa814970ee8f89eff577e7718)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node, and place the image in the directory mounted at `/outputs`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/qwen25_vl_7b_awq/run.sh --image /outputs/person.jpg --prompt 'Which hand is raised?'
```

The benchmark asks 100 above-or-below questions about COCO photos. The C500 and A100 archives each scored 69 correct answers. [Dataset and evaluation](../../../../evaluation/coco_spatial_vqa/README.md)

```sh
python3 -m evaluation.coco_spatial_vqa.evaluate_MUXIC500 --model qwen25_vl_7b_awq
```
