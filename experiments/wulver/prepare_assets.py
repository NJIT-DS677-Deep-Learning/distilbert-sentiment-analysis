"""Prepare reproducible, local SST-2/BESSTIE evaluation assets before batch jobs.

Run this only on a machine permitted to download public Hugging Face assets.
The SLURM jobs read only these local files, requiring no network access.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "experiments" / "wulver" / "assets"
MODEL_DIR = ROOT / "experiments" / "models" / "distilbert-sst2-published"
SST2_ID = "stanfordnlp/sst2"
SST2_REV = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"  # repository TF-IDF baseline
BESSTIE_ID = "unswnlporg/BESSTIE"
BESSTIE_REV = "4f1c0b2a6e2a3bd02631e6ea0b6e0c9eaa09a0e7"  # repository BESSTIE sample
BESSTIE_CONFIGS = ("en_AU", "en_IN", "en_UK")
PUBLISHED_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
PUBLISHED_REV = "714eb0fa89d2f80546fda750413ed43d93601a13"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"path": str(path.relative_to(ROOT)), "rows": len(rows), "sha256": sha256(path)}


def prepare_datasets(manifest):
    from datasets import load_dataset

    ds = load_dataset(SST2_ID, revision=SST2_REV, split="validation")
    rows = [
        {"sample_id": str(r["idx"]), "text": r["sentence"], "true_label": int(r["label"]),
         "source": None, "variety": None, "sarcasm": None}
        for r in ds
    ]
    if len(rows) != 872:
        raise RuntimeError(
            f"SST-2 validation expected 872 examples; got {len(rows)}")
    for r in rows:
        if r["true_label"] not in (0, 1) or not r["text"]:
            raise ValueError("Invalid SST-2 row")
    manifest["datasets"]["sst2"] = {
        "dataset": SST2_ID, "revision": SST2_REV, "split": "validation",
        **write_jsonl(ASSETS / "sst2_validation.jsonl", rows)
    }
    print("Prepared SST-2 validation:", len(rows), flush=True)

    all_rows = []
    counts = {}
    for config in BESSTIE_CONFIGS:
        ds = load_dataset(BESSTIE_ID, config,
                          revision=BESSTIE_REV, split="validation")
        counts[config] = len(ds)
        for i, r in enumerate(ds):
            label = int(r["sentiment"])
            sarcasm = int(r["sarcasm"])
            if label not in (0, 1) or sarcasm not in (0, 1) or not r["text"]:
                raise ValueError(f"Invalid BESSTIE label/text in {config}:{i}")
            all_rows.append({
                "sample_id": f"{config}:{i}", "text": r["text"], "true_label": label,
                "source": str(r["source"]).lower(), "variety": str(r["variety"]),
                "sarcasm": sarcasm,
            })
    if counts != {"en_AU": 371, "en_IN": 454, "en_UK": 386}:
        raise RuntimeError(f"Unexpected BESSTIE split sizes: {counts}")
    if len(all_rows) != 1211:
        raise RuntimeError(
            f"BESSTIE validation expected 1211 examples; got {len(all_rows)}")
    manifest["datasets"]["besstie"] = {
        "dataset": BESSTIE_ID, "revision": BESSTIE_REV,
        "split": "validation", "configs": list(BESSTIE_CONFIGS), "config_counts": counts,
        **write_jsonl(ASSETS / "besstie_validation.jsonl", all_rows)
    }
    print("Prepared BESSTIE validation:", len(all_rows), flush=True)


def prepare_published(manifest):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        PUBLISHED_ID,
        revision=PUBLISHED_REV,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        PUBLISHED_ID,
        revision=PUBLISHED_REV,
    )
    labels = {int(k): str(v).upper() for k, v in model.config.id2label.items()}
    if labels != {0: "NEGATIVE", 1: "POSITIVE"}:
        raise ValueError(f"Unexpected pretrained label mapping: {labels}")
    tokenizer.save_pretrained(MODEL_DIR)
    model.save_pretrained(MODEL_DIR, safe_serialization=True)
    manifest["models"]["published"] = {
        "hub_id": PUBLISHED_ID,
        "revision": PUBLISHED_REV,
        "local_dir": str(MODEL_DIR.relative_to(ROOT)),
        "config_sha256": sha256(MODEL_DIR / "config.json"),
        "weights_sha256": sha256(MODEL_DIR / "model.safetensors"),
    }
    print("Prepared published checkpoint:", MODEL_DIR, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-only", action="store_true")
    parser.add_argument("--published-only", action="store_true")
    args = parser.parse_args()
    if args.datasets_only and args.published_only:
        parser.error(
            "Choose at most one of --datasets-only and --published-only")
    ASSETS.mkdir(parents=True, exist_ok=True)
    manifest_path = ASSETS / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"datasets": {}, "models": {}}
    manifest["prepared_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["python_version"] = sys.version.split()[0]
    if not args.published_only:
        prepare_datasets(manifest)
    if not args.datasets_only:
        prepare_published(manifest)
    manifest_path.write_text(json.dumps(
        manifest, indent=2) + "\n", encoding="utf-8")
    print("Manifest:", manifest_path, flush=True)


if __name__ == "__main__":
    main()
