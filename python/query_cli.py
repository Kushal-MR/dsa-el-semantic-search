"""Look up a question in the saved notes index and print its matching pages."""

import argparse
import json
from pathlib import Path

if __package__:
    from .hnsw_wrapper import HNSWIndex
    from .ingest import DEFAULT_OUTPUT, embed, load_model
else:
    from hnsw_wrapper import HNSWIndex
    from ingest import DEFAULT_OUTPUT, embed, load_model


def load_index_bundle(output):
    """Open an index and its matching page metadata as a single snapshot."""
    output = Path(output)
    metadata = json.loads((output / "meta.json").read_text(encoding="utf-8"))
    index = HNSWIndex.load(output / "index.bin")
    try:
        keys = {"id", "subject", "file", "page", "snippet"}
        if not isinstance(metadata, list) or len(metadata) != index.count or any(
            not isinstance(row, dict) or not keys <= row.keys() or row["id"] != i
            for i, row in enumerate(metadata)
        ):
            raise ValueError("Metadata IDs do not match the loaded index")
        # Tombstones live in meta.json; restore them in the C index.
        for row in metadata:
            if row.get("deleted"):
                index.mark_deleted(row["id"])
    except Exception:
        index.close()
        raise
    return index, metadata


def search_notes(question, output=DEFAULT_OUTPUT, *, model=None):
    if not question.strip():
        raise ValueError("Question must contain text")
    index, metadata = load_index_bundle(output)
    with index:
        if model is None:
            model = load_model()
        query = embed(model, [question])[0]
        ids, distances, _ = index.search(query, 5, 64)
        return [(metadata[int(node_id)], float(distance))
                for node_id, distance in zip(ids, distances)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        matches = search_notes(args.question, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Question: {args.question}")
    for row, distance in matches:
        label = {"pdf": "page", "pptx": "slide"}.get(row.get("format", "pdf"), "chunk")
        location = row.get("location", row["page"])
        section = f" | {row['section']}" if row.get("section") else ""
        print(f"[{row['subject']}] {row['file']} | {label} {location}{section} | distance={distance:.6f}")
        print(row["snippet"])


if __name__ == "__main__":
    main()
