"""Generate the synthetic evaluation set.

    python data/generate_dataset.py                       # data/eval, seed 2026
    python data/generate_dataset.py --out data/dev --seed 7   # separate development set

Each document gets its own random stream derived from (seed, document id), so
adding documents to one slice never changes the documents in another.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from indicdoc.synth import render  # noqa: E402
from indicdoc.synth.degrade import DEGRADATIONS  # noqa: E402

DATASET_VERSION = "1.0.0"
DEFAULT_SEED = 2026
LICENCE = "CC0-1.0 (generated); fonts SIL OFL 1.1"
SLICE_COUNTS = {"printed_english": 24, "mixed_indic": 32, "invoice": 24, "form": 24, "receipt": 24}
# One base document of each kind per degradation, so every degradation sees the same mix.
PHOTO_BASES = ["printed_english", "mixed_indic_hi", "mixed_indic_kn", "invoice", "form", "receipt"]


def stream_seed(seed: int, name: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "big")


def render_document(kind: str, language: str | None, rng: random.Random) -> render.Document:
    if kind == "mixed_indic":
        return render.render_mixed_indic(rng, language or "hi")
    return getattr(render, f"render_{kind}")(rng)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/eval"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--per-slice", type=int, help="make a tiny set for smoke tests")
    args = parser.parse_args()

    render.check_text_shaping()
    images = args.out / "images"
    if images.exists():
        shutil.rmtree(images)
    images.mkdir(parents=True)

    records: list[dict] = []
    clean: dict[str, list[tuple[dict, np.ndarray]]] = {}

    def save(record: dict, image: np.ndarray, suffix: str) -> None:
        path = images / f"{record['id']}{suffix}"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92] if suffix == ".jpg" else [])
        record["image"] = f"images/{path.name}"
        record["width"], record["height"] = image.shape[1], image.shape[0]
        record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(record)

    for kind, default_count in SLICE_COUNTS.items():
        count = default_count
        if args.per_slice:  # mixed_indic needs at least one page in each language
            count = max(args.per_slice, 2 if kind == "mixed_indic" else 1)
        for index in range(count):
            language = ["hi", "kn"][index % 2] if kind == "mixed_indic" else None
            group = f"{kind}_{language}" if language else kind
            doc_id = f"{group}_{index:03d}"
            document = render_document(kind, language, random.Random(stream_seed(args.seed, doc_id)))
            record = {
                "id": doc_id,
                "base_id": doc_id,
                "slice": kind,
                "doc_type": document.doc_type,
                "languages": document.languages,
                "degradation": "none",
                "level": 0,
                "text": document.text,
                "fields": document.fields,
                "boxes": [{"text": i.text, "box": list(i.box)} for i in document.items],
                "source": "synthetic",
                "licence": LICENCE,
            }
            save(record, document.image, ".png")
            clean.setdefault(group, []).append((record, document.image))

    for d_index, (name, degrade) in enumerate(DEGRADATIONS.items()):
        for b_index, group in enumerate(PHOTO_BASES[: args.per_slice]):
            base, image = clean[group][d_index % len(clean[group])]
            level = (d_index + b_index) % 3 + 1
            doc_id = f"photo_{name}_{base['id']}"
            degraded = degrade(image, level, np.random.default_rng(stream_seed(args.seed, doc_id)))
            # Ground-truth boxes describe the clean page, so they are dropped here.
            record = {k: v for k, v in base.items() if k != "boxes"}
            record |= {"id": doc_id, "slice": "phone_photo", "degradation": name, "level": level}
            save(record, degraded, ".jpg")

    content = json.dumps(records, ensure_ascii=False, sort_keys=True).encode()
    dataset = {
        "name": "indicdoc-eval",
        "version": DATASET_VERSION,
        "seed": args.seed,
        "content_hash": hashlib.sha256(content).hexdigest()[:16],
        "counts": dict(Counter(r["slice"] for r in records)),
        "documents": records,
    }
    (args.out / "metadata.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {len(records)} images to {args.out} (seed {args.seed}, hash {dataset['content_hash']})")
    for name, count in dataset["counts"].items():
        print(f"  {name:16s} {count}")


if __name__ == "__main__":
    main()
