"""Run the WikiText byte reconstruction probe on MLU590."""

from evaluation.wikitext_span.score import main

if __name__ == "__main__":
    main(
        span_length=20,
        max_new_tokens=28,
        byte_level=True,
        model_package="tianyi.platforms.MLU_590",
    )
