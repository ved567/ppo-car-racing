import argparse
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def seed_int(value):
    number = int(value)
    if not 0 <= number <= 2**32 - 1:
        raise argparse.ArgumentTypeError("must be between 0 and 4294967295")
    return number


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a PPO racing agent.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="Train a policy and save checkpoints.")
    train.add_argument("--output", type=Path, required=True, help="New directory for this run.")
    train.add_argument("--steps", type=positive_int, default=1_000_000)
    train.add_argument("--envs", type=positive_int, default=4)
    train.add_argument("--n-steps", type=positive_int, default=512, help="Rollout length per environment.")
    train.add_argument("--epochs", type=positive_int, default=10)
    train.add_argument("--eval-every", type=positive_int, default=25_000)
    train.add_argument("--eval-episodes", type=positive_int, default=5)
    train.add_argument("--seed", type=seed_int, default=42)

    evaluate = commands.add_parser("evaluate", help="Compare a checkpoint with a random driver.")
    evaluate.add_argument("model", type=Path, help="A locally trained PPO checkpoint.")
    evaluate.add_argument("--seed", type=seed_int, default=20_000, help="First evaluation track seed.")
    evaluate.add_argument("--episodes", type=positive_int, default=10)
    evaluate.add_argument("--output", type=Path, help="Write scores to a JSON file.")
    display = evaluate.add_mutually_exclusive_group()
    display.add_argument("--watch", action="store_true", help="Open a simulator window.")
    display.add_argument("--record", type=Path, help="Save MP4s to a new directory. Install the video extra.")

    compare = commands.add_parser("compare-vision", help="Compare PPO with the camera-only road follower.")
    compare.add_argument("model", type=Path, help="A locally trained PPO checkpoint.")
    compare.add_argument("--seed", type=seed_int, default=44_000, help="First benchmark track seed.")
    compare.add_argument("--episodes", type=positive_int, default=10)
    compare.add_argument("--max-episode-steps", type=positive_int, default=1_000,
                         help="Apply this step limit to both drivers.")
    compare.add_argument("--output", type=Path, help="Write scores to a JSON file.")
    compare.add_argument("--record", type=Path, help="Record the best vision-driver episode.")

    for command in (train, evaluate, compare):
        command.add_argument("--device", default="cpu", help="PyTorch device, such as cpu or cuda.")
        command.add_argument("--threads", type=positive_int, default=2, help="PyTorch CPU threads.")

    args = parser.parse_args()
    try:
        if args.command == "train":
            if args.seed + max(10_000, args.envs - 1) > 2**32 - 1:
                parser.error("training seed leaves insufficient room for environment seeds")
            from .train import train as run
        else:
            if args.seed + args.episodes - 1 > 2**32 - 1:
                parser.error("evaluation seeds exceed 4294967295")
            if args.command == "compare-vision":
                from .vision_benchmark import benchmark_vision as run
            else:
                from .evaluate import evaluate as run
        run(args)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
