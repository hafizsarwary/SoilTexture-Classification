"""Run the corrected RF scripts in separate output folders, preserving archived outputs."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import os
import pickle
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", choices=["Sentinel-2", "Landsat-9", "both"], default="both")
    parser.add_argument("--output", type=Path, default=Path("outputs/corrected-cv"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for sensor in (["Sentinel-2", "Landsat-9"] if args.sensor == "both" else [args.sensor]):
        source = root / sensor
        destination = args.output.resolve() / sensor
        if destination.is_relative_to(source):
            parser.error("Choose an output folder outside the archived sensor folder.")
        destination.mkdir(parents=True, exist_ok=True)
        table = next(source.glob("GroundTruth*.csv"))
        shutil.copy2(table, destination / table.name)
        script = next(source.glob("3-1*.py"))
        with (destination / "run.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(script)], cwd=destination, stdout=log,
                           stderr=subprocess.STDOUT, check=True,
                           env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"})
        results = {}
        # These files were created by the subprocess above, in the same environment.
        for file in destination.glob("*_model_*.pkl"):
            with file.open("rb") as handle:
                model = pickle.load(handle)
            results[model["target"]] = {
                "accuracy": [float(x) for x in model["accuracy"]],
                "kappa": [float(x) for x in model["kappa"]],
                "confusion_matrix": model["confusion_matrix"].tolist(),
            }
        if len(results) != 4:
            raise RuntimeError(f"Expected four target exports, found {len(results)}. Check the training script.")
        report = {"sensor": sensor, "input_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
                  "script": str(script.relative_to(root)),
                  "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                  "environment": {name: importlib.metadata.version(name) for name in
                                  ["numpy", "pandas", "scikit-learn", "imbalanced-learn"]},
                  "method": "Shuffled stratified 5-fold CV; training-fold SMOTE; existing feature selection and dataset-median targets retained.",
                  "results": results}
        (destination / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{sensor}: wrote {destination / 'metrics.json'}")


if __name__ == "__main__":
    main()
