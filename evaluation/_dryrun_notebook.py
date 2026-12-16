"""Local dry run of the experiment notebook's data/eval cells with a tiny subset (CPU, no training)."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
scratch = ROOT / "dataset_extracted" / "training_sources" / "_work" / "colab_dryrun"
data = scratch / "data" / "OTD"
data.mkdir(parents=True, exist_ok=True)
for name in ("train_original", "valid", "test"):
    target = data / f"{name}.zip"
    if not target.exists():
        shutil.copy2(ROOT / "dataset_extracted/training_sources/_archives" / f"{name}.zip", target)

notebook = json.loads((ROOT / "notebooks/OliveSmart_experiments_colab.ipynb").read_text(encoding="utf-8"))
cells = {i: "".join(c["source"]) for i, c in enumerate(notebook["cells"]) if c["cell_type"] == "code"}


def patch(source):
    return (source.replace("Path('/content/OliveSmart')", f"Path(r'{scratch}')")
            .replace("shutil.disk_usage('/content')", f"shutil.disk_usage(r'{scratch}')")
            .replace("< 5 * 2**30", "< 1 * 2**30")
            .replace("device=0", "device='cpu'"))


ns = {"__name__": "dryrun"}
sys.path.insert(0, str(ROOT))
exec(compile(patch(cells[2]), "helpers", "exec"), ns)
for index in (3, 4):
    exec(compile(patch(cells[index]), f"cell{index}", "exec"), ns)
exec(compile(patch(cells[5].replace("import pandas as pd", "import pandas as pd")), "cell5", "exec"), ns)

root = ns["dataset_for"]("flight", 1)
for split in ("valid", "test"):
    images = sorted((root / "images" / split).glob("*.jpg"))
    print(split, "images before trim", len(images))
    for extra in images[12:]:
        extra.unlink()
        (root / "labels" / split / (extra.stem + ".txt")).unlink()
tag = "dry_s640_flight"
run = ns["EXP"] / "runs" / tag
(run / "weights").mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "models/drone/best.pt", run / "weights" / "best.pt")
(run / "done.json").write_text(json.dumps({"train_minutes": 0.0}))
result = ns["evaluate"](tag, "yolo11s.pt", run / "weights" / "best.pt", root, 640, "flight", 1)
print(json.dumps({k: v for k, v in result.items() if k not in ("valid", "test", "valid_curve")}, indent=1))
print("test", {k: v for k, v in result["test"].items() if k != "per_image"})
degraded = ns["dataset_for"]("flight", 3)
print("degraded x3 yaml", (degraded / "data.yaml").is_file(), len(list((degraded / "images" / "train").glob("*.jpg"))))
