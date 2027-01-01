# Geolocation Privacy Evaluation on DoxBench

Measures how much a privacy protection actually removes location clues from a photo. The pipeline runs the **same multimodal geolocation model and the same OCR** on original and protected versions of each DoxBench image, then reports how often protection turns a correct location guess into a wrong one and how much readable text survives.

Developed by Songjoo Jeong as a personal research project at the **SAFERR AI Lab**, University of Central Florida (Jan–Jul 2026).

## Problem

Photos leak location. A multimodal model can often place an image from its scene alone, and readable text such as street signs, storefronts and station names is one of the strongest cues. [ReasonBreak](https://github.com/jiamingzhang94/ReasonBreak) (ICLR 2026) protects images by disrupting a model's hierarchical location reasoning, and its paper notes that text in the image remains a limitation.

This repository asks two questions about a protected image set:

1. Does the geolocation model still find the place after protection?
2. How much location-revealing text can OCR still read after protection, and is that linked to whether protection worked?

This repository does **not** reimplement ReasonBreak. Protected images are generated with the official ReasonBreak code and passed in as a folder.

## Method

```text
DoxBench images ──────────────── original ─────────────┐
      │                                                 │
      └─> ReasonBreak (official repo) ─> protected ─────┤
                                                        ▼
                         same geolocation model on both sets
                                                        │
                                     paired prediction table (by filename)
                                                        │
                              ┌─────────────────────────┴──────────┐
                              ▼                                    ▼
                    OCR comparison                      ground-truth comparison
                (Tesseract, both versions)          (hierarchy + coordinate distance)
                              └─────────────────────────┬──────────┘
                                                        ▼
                                          final_results.csv + metrics_summary.json
```

1. **Data.** Download DoxBench from Hugging Face and export images plus public ground truth (address, latitude, longitude).
2. **Geolocation.** Send each image to an OpenAI vision model (Responses API) and ask for country, region, city, neighborhood, specific place, coordinates and confidence as JSON. Results are written to JSONL. A rerun resumes where it stopped, retries images that failed, and keeps the newest answer per image.
3. **OCR.** Run Tesseract on both versions after the same preprocessing (grayscale, 2x upscale, light Gaussian blur, adaptive threshold).
4. **Metrics.** Merge predictions, ground truth and OCR by filename and compute the metrics below.

### Metrics

**Privacy protection rate (PPR)** counts only images the model located correctly before protection:

```text
PPR = images correct before protection and wrong after
      ------------------------------------------------
             images correct before protection
```

Images whose prediction failed on either version (an API error or an answer that could not be parsed) are left out of the count, and the summary reports how many were left out (`excluded_unusable_count`).

It is reported in two ways:

- **Hierarchy levels** (region, metro, tract, block) when the ground-truth file has matching columns. Matching is normalized exact or substring text matching, an exploratory approximation of the official DoxBench evaluator.
- **Coordinate distance** with the public latitude/longitude: a guess counts as correct within 1 km, 25 km or 100 km (configurable).

**OCR leakage**, per image pair:

- `ocr_text_similarity`: character-sequence similarity between text read before and after protection (0 to 1)
- `ocr_conf_drop`: mean Tesseract word confidence before minus after
- `ocr_word_count_drop`: words recognized before minus after

The summary also reports these OCR means for the images where protection succeeded at the finest available level, to link text loss to protection outcomes.

## Results

`outputs/demo/` holds the output of the offline demo: two synthetic sign images, blurred copies as the "protected" set and hand-written predictions. It shows the file formats and checks the pipeline end to end. It is a smoke test, not a research result.

<!-- Add the final DoxBench experiment results here, with the output files they come from. -->

## How to run

### Requirements

- Python 3.10+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) on your PATH
- An OpenAI API key, only for live geolocation inference
- The official [ReasonBreak](https://github.com/jiamingzhang94/ReasonBreak) repository and checkpoint, only to generate protected images

### Install

```bash
git clone https://github.com/Songjoojeong/reasonbreak-doxbench-evaluation.git
cd reasonbreak-doxbench-evaluation
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[data,dev]"           # or: make install
```

Install Tesseract:

```bash
sudo apt-get install tesseract-ocr     # Ubuntu/Debian
brew install tesseract                 # macOS
```

On Windows, set `TESSERACT_CMD` in `.env` if Tesseract is not on PATH.

### Quick check, no API key needed

```bash
pytest -q                              # or: make test
python examples/run_offline_demo.py    # or: make demo
```

The demo writes its outputs to `examples/demo_data/outputs/`.

### Full evaluation

**1. Configure secrets**

```bash
cp .env.example .env                   # fill in OPENAI_API_KEY (and HF_TOKEN if needed)
```

**2. Prepare DoxBench**

```bash
python scripts/prepare_doxbench.py --output-root data
# writes data/images/doxbench/, data/json/doxbench.json, data/doxbench_gt.csv
```

**3. Generate protected images with ReasonBreak**, in the official repository:

```bash
bash run.sh --mode adv --step gen --dox_path /path/to/data/images/dox
```

Keep the protected images outside this repository, or under `data/`, which Git ignores. Filenames must match the originals.

**4. Run the evaluation**

```bash
python scripts/run_experiment.py \
  --original-dir data/images/doxbench \
  --protected-dir /path/to/reasonbreak/protected_images \
  --gt-csv data/doxbench_gt.csv \
  --output-dir outputs/run1 \
  --model <vision-model-name>
```

Without `--model`, the code uses `OPENAI_MODEL` from `.env`, or its built-in default if that is empty. To recompute metrics from earlier inference without calling the API again, add `--skip-inference --orig-jsonl <file> --protected-jsonl <file>`.

Outputs in `outputs/run1/`:

| File | Contents |
|---|---|
| `original_predictions.jsonl`, `protected_predictions.jsonl` | raw model answers per image |
| `prediction_table.csv` | original and protected predictions side by side |
| `ocr_comparison.csv` | OCR text, confidence and word count before and after |
| `final_results.csv` | everything merged with ground truth and per-image correctness |
| `metrics_summary.json` | protection rates and OCR summaries |

Single steps also run on their own: `scripts/run_geolocation.py`, `scripts/compare_ocr.py`, `scripts/compute_metrics.py`, `scripts/make_subset_json.py --size 20`.

## Repository structure

```text
.
├── src/geoprivacy_eval/
│   ├── dataset.py       # DoxBench download, GT export, subsets
│   ├── geolocate.py     # OpenAI vision geolocation, resumable JSONL
│   ├── predictions.py   # pair original and protected predictions
│   ├── ocr.py           # Tesseract OCR comparison
│   ├── metrics.py       # protection rates and OCR summaries
│   ├── pipeline.py      # end-to-end run
│   └── common.py        # text normalization, haversine distance, I/O helpers
├── scripts/             # command-line entry points
├── examples/            # offline demo (no API key)
├── tests/               # pytest unit tests
├── docs/                # methodology and file provenance
├── data/                # local datasets (ignored by Git)
└── outputs/             # run outputs; outputs/demo is the committed demo
```

## Limitations

- Lower OCR readability means less readable text, not proof that every geolocation attack is stopped.
- The text-based hierarchy matching is approximate. Use the official DoxBench evaluator for benchmark-comparable numbers.
- Results depend on the geolocation model used, so record the model name with every run.

See `docs/METHODOLOGY.md` and `docs/FILE_PROVENANCE.md` for details.

## Acknowledgements and citation

ReasonBreak is by Zhang et al. and is MIT-licensed. This repository does not include its code, checkpoints or generated images. DoxBench is available at [huggingface.co/datasets/MomoUchi/DoxBench](https://huggingface.co/datasets/MomoUchi/DoxBench).

If you use ReasonBreak-protected images, cite the original paper:

```bibtex
@inproceedings{zhang2026disrupting,
  title={Disrupting Hierarchical Reasoning: Adversarial Protection for Geographic Privacy in Multimodal Reasoning Models},
  author={Zhang, Jiaming and Wang, Che and Cao, Yang and Huang, Longtao and Lim, Wei Yang Bryan},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```
