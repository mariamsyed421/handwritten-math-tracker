# Retrace: Recognizing and Verifying Handwritten Math Solutions

CS 4391 final project. Tejasvi Annamaraju, Mariam Syed.

Reads photos of handwritten multi-step algebra solutions, reads each line with TrOCR, and checks whether each step follows from the previous one.

## Setup

Requires Python 3.

```
pip3 install transformers torch pillow opencv-python numpy sympy
```

The fine-tuned model is not included in the code (too large). To use it, put the model folder at `models/trocr_math_ours/`. It was trained with `train_trocr_math.ipynb` on Google Colab (T4 GPU).

## Running

Put photos in `data/` (.jpg, .jpeg, or .png), then run one of:

```
python3 read_lines.py          # base TrOCR
python3 read_lines.py math     # math-trained TrOCR
python3 read_lines.py ours     # our fine-tuned TrOCR
```

This runs every photo in `data/` through the full pipeline and saves results to `results_trocr.csv`, `results_math.csv`, or `results_ours.csv`. Each row is one line of a photo: the model's raw reading, the reading chosen by the consistency check, and the step label (OK, OK with misread fixed, STUDENT error, or OCR error).

The base and math models download automatically from Hugging Face the first time they run.

To only split one photo into lines:

```
python3 segment.py data/1.jpeg
```

Line crops are saved to `output/` and copied to `debug/`.

## Files

- `segment.py`: preprocessing (shadow removal, binarization, ruled line removal) and splitting into lines
- `read_lines.py`: main script; reads each line with TrOCR and saves results
- `choose.py`: picks the reading for each line where the most steps agree, and labels each step
- `fix_equals.py`: repairs misread "=" signs and solves each step with SymPy
- `cleanup.py`: fixes common TrOCR symbol misreads
- `step_check.py`: earlier version of the step check (not used in the final pipeline)
- `train_trocr_math.ipynb`: fine-tuning notebook (Colab)
- `data/`: our 49 test photos