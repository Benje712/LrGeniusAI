#!/usr/bin/env python3
"""Small, read-only MLX keyword benchmark on already prepared JPEG previews."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import time


PROMPT = """Analyze only the visible content of this photograph for a private photo archive.
Return one JSON object with exactly these fields:
{"caption": "one concise factual sentence in German", "keywords": ["German keyword", "..."]}
Give 8 to 15 useful, distinct German keywords, fewer if little is visible.
Prioritize the main subjects, visible activities, setting, and distinctive objects.
Use singular nouns or short noun phrases, and natural German spelling.
Do not invent identities, relationships, emotions, events, places, dates, or species.
Use broad terms when a specific identification is uncertain. Do not guess names.
Do not infer the photo's year from its appearance. Avoid generic filler such as Foto,
Bild, Fotografie, Erinnerung, Moment, or Schnappschuss. No markdown or extra text."""


def parse_result(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    result = json.loads(text)
    if not isinstance(result, dict) or set(result) != {"caption", "keywords"}:
        raise ValueError("Expected exactly caption and keywords")
    if not isinstance(result["caption"], str) or not result["caption"].strip():
        raise ValueError("Missing caption")
    keywords = result["keywords"]
    if not isinstance(keywords, list) or not 1 <= len(keywords) <= 15:
        raise ValueError("Expected 1 to 15 keywords")
    if any(not isinstance(word, str) or not word.strip() for word in keywords):
        raise ValueError("Keywords must be nonempty strings")
    if any(any(char in word for char in ",;|") for word in keywords):
        raise ValueError("Keyword contains a Lightroom delimiter")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    images = sorted(args.input.glob("*.jpg"))[: args.limit]
    if not images:
        parser.error("No JPEG previews found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prompt_sha = hashlib.sha256(PROMPT.encode()).hexdigest()
    model_path = Path(args.model)
    provenance = model_path / "benchmark-provenance.json"
    model_info = json.loads(provenance.read_text()) if provenance.exists() else {}
    fingerprint = {"model": args.model, "model_info": model_info, "prompt_sha256": prompt_sha}
    previous = []
    if args.output.exists():
        previous = [json.loads(line) for line in args.output.read_text().splitlines() if line]
        if any(any(row.get(key) != value for key, value in fingerprint.items()) for row in previous):
            parser.error("Existing output uses a different model or prompt; choose another output")
    completed = {row["id"]: row for row in previous if "result" in row}

    # Import only here so prompt/validation stay usable without loading Metal.
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    started = time.perf_counter()
    model, processor = load(args.model)
    config = load_config(args.model)
    info = {
        **fingerprint,
        "platform": platform.platform(),
        "versions": {name: importlib.metadata.version(name) for name in ("mlx", "mlx-vlm", "transformers")},
        "load_seconds": round(time.perf_counter() - started, 3),
        "max_tokens": 512,
        "temperature": 0,
        "thinking": False,
        "quantization": config.get("quantization"),
        "prompt": PROMPT,
    }
    args.output.with_suffix(".run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    errors = 0
    for path in images:
        image_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stem in completed:
            if completed[path.stem]["image_sha256"] != image_sha:
                parser.error(f"Preview changed since earlier run: {path.name}")
            continue
        row = {**fingerprint, "id": path.stem, "image_sha256": image_sha}
        started = time.perf_counter()
        try:
            prompt = apply_chat_template(processor, config, PROMPT, num_images=1, enable_thinking=False)
            response = generate(model, processor, prompt, image=[str(path)], max_tokens=512,
                                temperature=0, verbose=False, enable_thinking=False)
            row["raw"] = response.text
            result = parse_result(response.text)
            unique = {}
            for word in result["keywords"]:
                unique.setdefault(word.casefold(), word)
            duplicates = len(result["keywords"]) - len(unique)
            if duplicates:
                row["warnings"] = [f"Removed {duplicates} duplicate keyword(s)"]
            result["keywords"] = list(unique.values())
            row["result"] = result
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            errors += 1
        row["seconds"] = round(time.perf_counter() - started, 3)
        row["peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 3)
        with args.output.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        status = "ERROR " + row["error"] if "error" in row else "; ".join(row.get("warnings", ["ok"]))
        print(f"{path.stem}: {status} ({row['seconds']}s)", flush=True)
        mx.clear_cache()
    rows = [json.loads(line) for line in args.output.read_text().splitlines() if line]
    latest = {row["id"]: row for row in rows}
    times = [latest[path.stem]["seconds"] for path in images if "result" in latest.get(path.stem, {})]
    if times:
        print(f"Valid: {len(times)}/{len(images)}; median {statistics.median(times):.2f}s; "
              f"total {sum(times):.2f}s (model load excluded)", flush=True)
        print(f"Images with normalization warnings: {sum(bool(row.get('warnings')) for row in latest.values())}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
