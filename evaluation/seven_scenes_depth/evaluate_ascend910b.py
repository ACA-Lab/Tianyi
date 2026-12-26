"""Measure relative depth on frames 0 and 10 of 7-Scenes Chess sequence 03."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "seven_scenes_depth",
        ["loger", "stream3r"],
        "seven-scenes-depth",
        python_paths={
            "loger": "/opt/tianyi/loger:/opt/tianyi/da3",
            "stream3r": "/opt/tianyi/stream3r:/opt/tianyi/da3",
        },
    )
