# Qwen Edit Book Flatten on MLU590

Book Flatten and Crop is a LoRA for Qwen Image Edit 2509 that straightens photographed pages and removes the center crease. The launcher downloads the base, book LoRA and four-step Lightning LoRA from pinned Hugging Face revisions. It adds the author's trigger phrase to each instruction and generates a 1280 × 864 image in BF16 on one MLU590.

## Inference

Example input · [page.png](../../../models/qwen_edit_book_flatten/page.png)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_book_flatten/run.sh \
  --image /workspace/tianyi/models/qwen_edit_book_flatten/page.png \
  --prompt 'Flatten and crop the page. Preserve the layout.' \
  --seed 42 --output /outputs/book-flat.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_book_flatten
```

The evaluator downloads the 50 ImgEdit fixtures and scores the edited images. With the author's trigger phrase on both platforms, the normalized score was 0.778 on MLU590 and 0.764 on A100. Results are written to `outputs/qwen_edit_book_flatten/imgedit50-mlu590/`. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
