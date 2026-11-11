# Small local keyword benchmark

Compare Gemma 4 12B with the assistant's own visual analysis on 30 identical JPEG
previews, using `PROMPT` in `scripts/benchmark_keywords.py`. No Lightroom plugin
installation, catalog indexing, face recognition or edits are needed for this trial.

Select five photos from each period: pre-2000 scans, 2000–2009, 2010–2019,
2020–2022, 2023–2024 and 2025–2026. Use different source folders where possible.
Record source paths and hashes privately in a manifest. Periods describe the archive's
folder organization; they are not independently verified capture dates.

Prepare orientation-correct JPEGs with a maximum side of 1536 pixels and remove
embedded metadata. Both analyses receive these previews without filenames, dates,
location hints or existing keywords. Save the assistant's reference before reading
Gemma's outputs. The assistant reference is a comparison, not human ground truth.
For RAW originals, decode with LibRaw (`rawpy`, camera white balance, half-size)
before resizing; use `pillow-heif` for HEIC. Verify previews are not blank and use
the fronts of scanned prints rather than files marked as their backs.

Keep everything private under `.benchmark-local/`, which Git ignores: previews,
manifest, reference, results, model files and the runtime. Never add photographs or
identifying archive paths to this public fork. GitHub Actions remains disabled;
validation runs locally.

Set up an isolated Python 3.12 environment with `uv venv --python 3.12
.benchmark-local/venv`, then install the pinned trial dependencies with
`uv pip install --python .benchmark-local/venv/bin/python -r
scripts/keyword-benchmark-requirements.txt`.
Download `mlx-community/gemma-4-12B-it-qat-4bit` from Hugging Face into
`.benchmark-local/models/gemma-4-12b`, recording the revision in
`benchmark-provenance.json` inside that model directory. These are the same model weights offered by the
plugin; this small runner uses Python MLX rather than the plugin's Swift runtime.

Run from the repository root:

```sh
.benchmark-local/venv/bin/python scripts/benchmark_keywords.py \
  --input .benchmark-local/images \
  --output .benchmark-local/gemma.jsonl \
  --model .benchmark-local/models/gemma-4-12b
```

The runner logs every result or error, duration and peak MLX memory. It resumes
successful images only when model, prompt and image hashes match. Model loading is
timed separately; the first image includes initial GPU/kernel warmup. Run with
`--limit 1` and a different output path for a smoke test first.
Markdown code fences are stripped before parsing. Duplicate keywords are removed
case-insensitively with an explicit warning; the original response is retained.

For a precision comparison, download `mlx-community/gemma-4-12B-it-8bit` into a
different model directory with its own `benchmark-provenance.json`, then rerun with
that model and a different output path. Keep all previews, prompt and generation
settings fixed. Inspect the saved per-layer quantization settings: the QAT model
labelled 4-bit actually uses 8-bit feed-forward projections. These available builds
also differ in QAT training, so the comparison does not isolate quantization alone.

Review unsupported keywords, unsupported caption details and important omissions
against the actual images. Prefer useful, factual keywords over keyword count.
Report per-image examples and overall timing; matching the assistant's wording is
not an accuracy metric. This is a small feasibility sample, not an independent,
statistically representative evaluation. Lightroom integration can be tested after
the quality comparison, using a catalog containing copies of sample images.
