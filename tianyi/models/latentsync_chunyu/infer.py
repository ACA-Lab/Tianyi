"""Run the original chunyu-li LatentSync checkpoint."""

from tianyi.models.latentsync.infer import main

MODEL = {
    "repo_id": "chunyu-li/LatentSync",
    "revision": "aa3ce7aadf81dfa6ce951af5643196293044972e",
}

if __name__ == "__main__":
    main(MODEL)
