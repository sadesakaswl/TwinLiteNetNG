import argparse
from collections.abc import Sequence
from pathlib import Path

from .engine import DataOptions, TrainingOptions, evaluate, load_model, resolve_device, train
from .inference import infer
from .model_config import MODEL_CONFIGS
from .settings import TASKS, Hyperparameters


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TwinLiteNet+ drivable-area and lane-line segmentation")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train one or both segmentation heads")
    evaluation = commands.add_parser("eval", aliases=["val"], help="evaluate on the BDD100K validation split")
    inference = commands.add_parser("infer", aliases=["demo"], help="save segmentation overlays for photos")

    for command in (training, evaluation, inference):
        command.add_argument("--config", choices=tuple(MODEL_CONFIGS), default="nano", help="Muon model size (default: nano)")
        command.add_argument("--task", choices=TASKS, default="both", help="DA: drivable area; LL: lane lines (default: both)")
        command.add_argument("--device", default="auto", help="auto (default), cpu, cuda, or cuda:N")
        command.add_argument("--mega", action="store_true", help="use the CUDA megakernel (Nano, both, 384x640, FP32)")
    for command in (training, evaluation):
        command.add_argument("--data-root", type=Path, default=Path("../bdd100k"), help="BDD100K root (default: ../bdd100k)")
        command.add_argument("--batch-size", "--batch_size", type=positive_int, default=16)
        command.add_argument("--num-workers", "--num_workers", type=nonnegative_int, default=12)
        command.add_argument("--verbose", action="store_true", help="show per-batch progress")
    for command in (evaluation, inference):
        command.add_argument("--weight", type=Path, required=True, help="model weights or training checkpoint")
        command.add_argument("--half", action="store_true", help="run in FP16 (CUDA only)")
        command.add_argument("--fuse", action="store_true", help="fold inference layers after loading weights")
        command.add_argument("--compile", action="store_true", help="compile forward for repeated inference (slow first call)")

    training.add_argument("--max-epochs", "--max_epochs", type=positive_int, default=100)
    training.add_argument("--save-dir", "--savedir", type=Path, default=Path("testv3"))
    training.add_argument("--hyp", type=Path, help="TOML file overriding default hyperparameters")
    training.add_argument("--resume", type=Path, help="resume from checkpoint.pth.tar")
    training.add_argument("--ema", action=argparse.BooleanOptionalAction, default=True,
                          help="evaluate and export EMA weights (default: enabled)")
    training.add_argument("--compile", action=argparse.BooleanOptionalAction,
                          help="compile training and use CUDA preprocessing (default: enabled on CUDA)")
    logging = training.add_mutually_exclusive_group()
    logging.add_argument("--tensorboard", type=Path, metavar="DIR", default=True,
                         help="override the automatic TensorBoard directory under runs/")
    logging.add_argument("--no-tensorboard", dest="tensorboard", action="store_false",
                         help="disable TensorBoard logging")
    training.add_argument("--log-interval", type=positive_int, default=100, help="training steps per TensorBoard window (default: 100)")
    inference.add_argument("--source", required=True, help="photo, directory, or quoted glob")
    inference.add_argument("--img-size", type=positive_int, default=640, help="resize the longest side before padding (default: 640)")
    inference.add_argument("--save-dir", type=Path, default=Path("inference/output"))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        device = resolve_device(args.device)
        if args.command in {"train", "eval", "val"}:
            data = DataOptions(args.data_root, args.batch_size, args.num_workers, args.task, args.verbose)
        if args.command == "train":
            options = TrainingOptions(
                args.config, data, device, args.max_epochs, args.save_dir, args.resume, args.ema, args.compile,
                tensorboard=args.tensorboard, log_interval=args.log_interval, mega=args.mega,
            )
            train(options, Hyperparameters.load(args.hyp))
        else:
            if args.mega:
                from .mega import MegaInference, validate

                validate(args.config, args.task, device, compile=args.compile, half=args.half, fuse=args.fuse)
            model = load_model(args.config, args.task, args.weight, device, args.half, fuse=args.fuse)
            if args.mega:
                model = MegaInference(model)
            elif args.compile:
                from .deploy import CompiledInference

                model = CompiledInference(model).eval()
            if args.command in {"eval", "val"}:
                loader = data.loader("val", Hyperparameters(), device)
                evaluate(model, loader, args.task, args.verbose)
            else:
                infer(model, args.source, args.save_dir, args.img_size, args.task)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"twinlitenetng: {error}\n")
