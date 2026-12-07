# LLaVA Llama 3 8B v1.1 on MetaX C500

LLaVA takes an image and a prompt and generates a text response. The captioning setup uses the same checkpoint, FP16 weights, greedy decoding and 512-token limit as A100. C500 uses the original CLIP image preprocessing and the fast Llama tokenizer. [Model weights](https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-transformers/tree/b20fb3040caaf5d0b3751c0d86a94efdf5bb007d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node and put your image in the host's `outputs` directory. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/llava_llama3_8b_v11/run.sh --image /outputs/photo.jpg --output /outputs/caption.txt
python3 -m evaluation.coco_caption.evaluate_MUXIC500 --model llava_llama3_8b_v11
```

The evaluator downloads 25 fixed COCO val2014 images and scores the captions against all human references using the benchmark's regex tokenizer. The archived C500 result was **0.843775** CIDEr-D and **0.202780** BLEU-4. [Evaluation](../../../../evaluation/coco_caption)
