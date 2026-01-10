import sys

from src.flows.train_flow import training_flow
from src.flows.evaluate_flow import evaluate_flow
from src.api.inference_api import start_api


def main():
    if len(sys.argv) < 2:
        raise ValueError(
            "Please specify a command: train | evaluate | serve"
        )

    command = sys.argv[1].lower()

    if command == "train":
        training_flow()

    elif command == "evaluate":
        evaluate_flow()

    elif command == "serve":
        start_api()

    else:
        raise ValueError(
            f"Unknown command '{command}'. Use: train | evaluate | serve"
        )


if __name__ == "__main__":
    main()
