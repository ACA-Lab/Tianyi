from evaluation.text_benchmark import run


def main():
    run("glue_stsb100", "Evaluate a text encoder on the frozen 100-pair STS-B subset")


if __name__ == "__main__":
    main()
