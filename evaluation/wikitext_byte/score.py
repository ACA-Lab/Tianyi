"""Score single-span byte reconstruction on the ByT5 WikiText probe."""

from evaluation.wikitext_span.score import main

if __name__ == "__main__":
    main(span_length=20, max_new_tokens=28, byte_level=True)
