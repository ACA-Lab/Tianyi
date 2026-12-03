from evaluation.text_benchmark import run


def main():
    run("glue_stsb", "Evaluate a text encoder on the GLUE STS-B validation split")


if __name__ == "__main__":
    main()
