"""Run Fairseq generation with the DiGIT MLU precision settings."""

from fairseq_cli.generate import cli_main

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    cli_main()
