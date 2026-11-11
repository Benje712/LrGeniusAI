# Small local keyword benchmark

Compare local vision models with the assistant's own visual analysis on 30 identical
JPEG previews, using `PROMPT` in `scripts/benchmark_keywords.py`. No Lightroom plugin
installation, catalog indexing, face recognition or edits are needed for this trial.

Select five photos from each period: pre-2000 scans, 2000–2009, 2010–2019,
2020–2022, 2023–2024 and 2025–2026. Use different source folders where possible.
Record source paths and hashes privately in a manifest. Periods describe the archive's
folder organization; they are not independently verified capture dates.

Prepare orientation-correct JPEGs with a maximum side of 1536 pixels and remove
embedded metadata. Both analyses receive these previews without filenames, dates,
location hints or existing keywords. Save the assistant's reference before reading
local model outputs. The assistant reference is a comparison, not human ground truth.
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
successful images only when model, prompt, generation settings and image hashes
match. Model loading is timed separately; the first image includes initial GPU/kernel warmup. Run with
`--limit 1` and a different output path for a smoke test first.
Markdown code fences are stripped before parsing. Duplicate keywords are removed
case-insensitively with an explicit warning; the original response is retained.
Successful-image time and the time of all logged attempts (including failures) are
reported separately. Interrupted partial images have no completed log row, so their
spent time is excluded from both figures.

For a precision comparison, download `mlx-community/gemma-4-12B-it-8bit` into a
different model directory with its own `benchmark-provenance.json`, then rerun with
that model and a different output path. Keep all previews, prompt and generation
settings fixed. Inspect the saved per-layer quantization settings: the QAT model
labelled 4-bit actually uses 8-bit feed-forward projections. These available builds
also differ in QAT training, so the comparison does not isolate quantization alone.

For a larger model comparison, use `mlx-community/Qwen3.6-27B-4bit` in a separate
model directory, again pinning its revision in `benchmark-provenance.json` and
choosing a separate output file. Keep the input previews and prompt unchanged.

The baseline disables thinking and allows 512 generated tokens. To assess reasoning
when quality matters more than speed, run both Gemma and Qwen with `--thinking`,
using a separate output for each model and mode. Thinking defaults to an 8192-token
total generation budget; override it with `--max-tokens` if necessary. The runner
retains raw output privately, parses only the answer after the model's reasoning
boundary, and reports token-limit failures rather than treating them as quality
failures. The JSONL log records generated tokens and the finish reason. Compare the
same model with and without thinking before attributing improvements to model size.
The greedy baseline is a controlled comparison, not each model's recommended sampler.
For a separate diagnostic retry, `--temperature` overrides the baseline and `--seed`
resets sampling before each image. Other sampling defaults come from the checkpoint
and are recorded in the run log. Qwen 3.6 recommends temperature 1.0, top-p 0.95 and
top-k 20 for general thinking tasks ([model card](https://huggingface.co/Qwen/Qwen3.6-27B#best-practices));
those top-p/top-k values are already in this checkpoint's generation configuration.
Use a new output file for such retries; do not replace a baseline failure with a
response generated under different settings or treat one retry as a full evaluation.

For a separate context-assisted pass, add `--context-file` pointing to private JSON
whose keys are preview IDs (`001`, etc.) and whose values contain the available
`filename`, `archive_folder`, `DateTimeOriginal`, `embedded_location` or `gps_place`
fields. Resolve GPS to place names offline before inference and include the lookup
distance; do not ask the model to invent a location from coordinates. Mark scan
timestamps as potentially describing digitization. Keep existing AI-generated tags
out of this context so the comparison does not feed earlier answers back in.
This mode uses a distinct prompt, records the context hash, and requests additional
`context_keywords` with a source field for each tag. It leaves the visible-content
keywords separate for review. Compare this pass with the same model and thinking
mode without context; it is not part of the image-only comparison.

On a MacBook with a low-power charger, wrap each run with the battery guard:

```sh
.benchmark-local/venv/bin/python scripts/benchmark_power_guard.py -- \
  .benchmark-local/venv/bin/python scripts/benchmark_keywords.py \
  --input .benchmark-local/images \
  --output .benchmark-local/qwen-27b-thinking.jsonl \
  --model .benchmark-local/models/qwen3.6-27b-4bit --thinking
```

The guard checks macOS battery status every five seconds. It waits for external
power and at least 30% charge before starting. At 15%, on disconnection, or when
battery status cannot be read, it stops its benchmark child and waits. Completed
answers remain in the output log; after charging, the runner skips them and retries
the interrupted image. This keeps charging pauses out of per-image inference times,
although resumed runs include another first-image warmup. Its private state file is
`.benchmark-local/power-guard-state.json`. The guard controls only its own child and
does not change system power settings or stop other applications. While a benchmark
is active, `caffeinate -i` keeps that job awake; the charging wait allows idle sleep.
When the charger has been upgraded and an immediate start is wanted, add
`--start-now` before `--`. This permits the first start with external power above
the pause threshold. It keeps the 15% stop rule and the 30% threshold for later resumes.

Review unsupported keywords, unsupported caption details and important omissions
against the actual images. Prefer useful, factual keywords over keyword count.
Check that captions and keywords are natural German, including untranslated English
terms and malformed compounds; preserve raw output so later cleanup cannot hide errors.
Report per-image examples and overall timing; matching the assistant's wording is
not an accuracy metric. This is a small feasibility sample, not an independent,
statistically representative evaluation. Lightroom integration can be tested after
the quality comparison, using a catalog containing copies of sample images.
