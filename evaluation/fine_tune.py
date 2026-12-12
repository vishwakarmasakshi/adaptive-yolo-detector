"""Optional supervised fine-tuning of an existing checkpoint after a validation baseline."""

import argparse
import csv
import gc
import json
import math
from pathlib import Path
from shutil import copyfile

from config.settings import IMAGE_SIZE, MODEL_PATHS
from core.tracker import CLASS_IDS


def preflight(data, baseline, model):
    from evaluation.dataset import dataset_fingerprint, load_split

    train = load_split(data, "train")
    val = load_split(data, "val")
    if {s.image.resolve() for s in train}.intersection(s.image.resolve() for s in val):
        raise ValueError("Train and validation splits share image paths.")
    if not MODEL_PATHS[model].is_file():
        raise ValueError(f"Local weights missing for {model}.")
    with (baseline / "metadata.json").open() as stream:
        meta = json.load(stream)
    if meta.get("split") != "val" or meta.get("dataset_fingerprint") != dataset_fingerprint(val):
        raise ValueError("Run a labeled baseline on these validation images and labels first.")
    with (baseline / "accuracy.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    scores = [float(row["map50_95"]) for row in rows if row["model"] == model
              and row["split"] == "val" and row["input"] == "Original"]
    if len(scores) != 1 or not 0 <= scores[0] <= 1:
        raise ValueError("The validation baseline must include an original-input mAP50–95 for the chosen model.")
    return train, val


def run(args):
    from ultralytics import YOLO
    from ultralytics.utils import YAML

    if not args.approve_training:
        raise ValueError("Training requires explicit approval via --approve-training.")
    if min(args.epochs, args.patience, args.batch) < 1 or any(
        not math.isfinite(rate) or rate <= 0 for rate in args.learning_rates
    ):
        raise ValueError("Epochs, patience, batch size and learning rates must be positive.")
    train, val = preflight(args.data, args.baseline, args.model)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # A local manifest keeps the original dataset intact and omits remote download directives.
    spec = {"path": str(output), "names": {value: name for name, value in CLASS_IDS.items()}}
    for split, samples in (("train", train), ("val", val)):
        listing = output / f"{split}.txt"
        listing.write_text("".join(f"{s.image.resolve()}\n" for s in samples))
        spec[split] = str(listing)
    manifest = output / "local_dataset.yaml"
    YAML.save(str(manifest), spec)
    best_score = -1.0
    trials = []
    for index, rate in enumerate(args.learning_rates, 1):
        model = YOLO(str(MODEL_PATHS[args.model]))
        model.train(data=str(manifest), project=str(output), name=f"trial_{index}",
                    epochs=args.epochs, patience=args.patience, batch=args.batch, imgsz=IMAGE_SIZE,
                    optimizer="AdamW", lr0=rate, fliplr=0.5, scale=0.25, hsv_v=0.25, mosaic=0.25,
                    device=args.device, workers=0, cache=False, seed=42, plots=False, amp=False)
        best = Path(model.trainer.best)
        if not best.is_file():
            raise RuntimeError(f"Trial {index} completed without a best checkpoint.")
        del model
        gc.collect()
        candidate = YOLO(str(best))
        metrics = candidate.val(data=str(manifest), split="val", imgsz=IMAGE_SIZE, batch=args.batch,
                                device=args.device, workers=0, plots=False, project=str(output),
                                name=f"validation_{index}")
        score = float(metrics.box.map)
        if not math.isfinite(score):
            raise RuntimeError(f"Trial {index} returned an invalid validation mAP.")
        trials.append({"trial": index, "lr0": rate, "validation_map50_95": score,
                       "checkpoint": str(best.relative_to(output))})
        if score > best_score:
            best_score = score
            copyfile(best, output / "candidate.pt")
        del candidate, metrics
        gc.collect()
    (output / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
    print(f"Validation-selected candidate: {output / 'candidate.pt'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path, help="Labeled validation report directory.")
    parser.add_argument("--output", required=True, type=Path, help="New directory for training artifacts.")
    parser.add_argument("--model", choices=tuple(MODEL_PATHS), default="YOLOv8n")
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[0.0005])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="cpu", help="cpu, mps or a Colab GPU index such as 0.")
    parser.add_argument("--approve-training", action="store_true")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Fine-tuning: {error}\n")


if __name__ == "__main__":
    main()
