# read_lines.py: for every photo in data/, splits it into lines (segment.py),
# reads each line with either regular TrOCR or the math-trained TrOCR,
# records the model's confidence, picks the reading where the most steps agree (choose.py),
# labels each step, and saves everything to results_<model>.csv
# usage: put all photos in data/ (e.g. 1.jpg, 2.jpg, ... 20.jpg), then run:
#   python3 read_lines.py          -> regular TrOCR (saves results_trocr.csv)
#   python3 read_lines.py math     -> math-trained TrOCR (saves results_math.csv)

from choose import choose_and_label
import glob  # python library for finding files that match a pattern
import re  # for sorting line_2 before line_10, and for converting LaTeX
import csv  # for saving results csv
import os
import subprocess, sys  # for running segment.py from here
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
from cleanup import clean  # our function to fix common mistakes and remove junk
from step_check import check_solution  # math consistency check between steps
from fix_equals import fix_equals, solve_step

# NEW: which recognizer to use (same preprocessing, segmentation and step check either way)
MODELS = {
    "trocr": "microsoft/trocr-base-handwritten",  # general English handwriting
    "math": "fhswf/TrOCR_Math_handwritten",       # fine-tuned on handwritten math (MathWriting), outputs LaTeX
    "ours": "models/trocr_math_ours",             # our fine-tuned TrOCR (trained in Colab)
}
MODEL = sys.argv[1] if len(sys.argv) > 1 else "trocr"
if MODEL not in MODELS:
    sys.exit(f"unknown model '{MODEL}', use one of: {', '.join(MODELS)}")
IS_MATH_MODEL = MODEL == "math"

# load the pretrained model and processor (only once, for all photos)
# first run downloads it (needs internet once), after that it works offline
processor = TrOCRProcessor.from_pretrained(MODELS[MODEL])
model = VisionEncoderDecoderModel.from_pretrained(MODELS[MODEL])
model.config.vocab_size = model.config.decoder.vocab_size  # fix: needed for compute_transition_scores on older transformers


# fix for older math TrOCR: rebuild the position embedding that doesn't load in new transformers
from transformers.models.trocr.modeling_trocr import TrOCRSinusoidalPositionalEmbedding
dec = model.decoder.model.decoder
if not model.decoder.config.use_learned_position_embeddings:
    dec.embed_positions = TrOCRSinusoidalPositionalEmbedding(
        model.decoder.config.max_position_embeddings + dec.padding_idx + 1,
        model.decoder.config.hidden_size,
        dec.padding_idx,
    )

# list of tokens regular TrOCR is allowed to output in "math only" mode
# (not used for the math model, since its LaTeX needs characters like \ { })
MATH_CHARS = set("0123456789xX+-=/()^ ")
tok = processor.tokenizer
allowed_ids = []
if not IS_MATH_MODEL:
    allowed_ids = [i for i in range(len(tok))
                   if (t := tok.decode([i])).strip() and set(t) <= MATH_CHARS]
    allowed_ids.append(tok.eos_token_id)  # so it can stop


def only_math(batch_id, input_ids):
    return allowed_ids  # at every step, only math tokens can be picked


def latex_to_plain(s):
    """NEW: turn the math model's LaTeX into plain math the step check understands,
    e.g. '\\frac{x}{2}+1=4' -> '(x)/(2)+1=4', '2 \\cdot x' -> '2*x', 'x^{2}' -> 'x**(2)'"""
    s = s.replace("$", "")
    for junk in ["\\left", "\\right", "\\,", "\\;", "\\!", "\\ ", "\\displaystyle"]:
        s = s.replace(junk, "")
    # \frac{a}{b} -> (a)/(b), repeated so nested fractions work too
    frac = re.compile(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
    while frac.search(s):
        s = frac.sub(r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")  # any leftover braces become brackets, e.g. x**{2} -> x**(2)
    s = s.replace(" ", "").replace("X", "x")
    return s


def to_plain(text):
    """NEW: make any model's output plain math (LaTeX conversion only for the math model)"""
    text = latex_to_plain(text) if IS_MATH_MODEL else text
    return text.replace(" ", "").replace("X", "x")


def read_line(pixel_values, math_only=False):
    """read one line image; returns text, mean confidence, lowest confidence"""
    out = model.generate(pixel_values, max_new_tokens=50, output_scores=True, return_dict_in_generate=True,
                         prefix_allowed_tokens_fn=only_math if math_only else None)
    text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0]  # token ids into text
    scores = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
    probs = scores[0].exp()  # how confident it was about each token (0 to 1)
    return text, probs.mean().item(), probs.min().item()


# get the top few guesses
def read_guesses(pixel_values, k=3 if IS_MATH_MODEL else 5): #changed to be top 3 for speed
    """the model's top k guesses for one line, as plain math"""
    out = model.generate(pixel_values, max_new_tokens=50, num_beams=k, num_return_sequences=k,
                         prefix_allowed_tokens_fn=None if IS_MATH_MODEL else only_math)
    return [to_plain(g) for g in processor.batch_decode(out, skip_special_tokens=True)]


def number_in(path):
    """pull the number out of a name, so sol2 sorts before sol10"""
    nums = re.findall(r"\d+", os.path.basename(path))
    return int(nums[-1]) if nums else 0


# every photo in data/ (jpg, jpeg or png)
photos = sorted(
    [p for p in glob.glob("data/*") if p.lower().endswith((".jpg", ".jpeg", ".png"))],
    key=number_in,
)

out_file = f"results_{MODEL}.csv"  # NEW: separate results file per model, so they can be compared
with open(out_file, "w", newline="") as f:
    writer = csv.writer(f)
    # columns: what each model read on its own (raw) and what choose.py picked from its top 5 guesses
    if IS_MATH_MODEL:
        writer.writerow(["photo", "line", "math_raw", "math_choose", "conf", "lowest_conf", "step_check"])
    else:
        # regular TrOCR: choose.py picks from its top 5 math-only guesses
        writer.writerow(["photo", "line", "trocr_raw", "trocr_mathonly_choose", "conf", "lowest_conf", "step_check"])

    for photo in photos:
        name = os.path.basename(photo)

        # split this photo into output/line_0.jpg, line_1.jpg, ...
        result = subprocess.run([sys.executable, "segment.py", photo])
        if result.returncode != 0:  # NEW: skip a photo that can't be opened instead of crashing the whole run
            print(f"skipping {name} (could not open or no writing found)")
            continue

        line_paths = sorted(glob.glob("output/line_*.jpg"), key=number_in)
        raws, cleaned_lines, math_lines, confs, lowest_confs, guesses = [], [], [], [], [], []

        for path in line_paths:
            img = Image.open(path).convert("RGB")
            pixel_values = processor(images=img, return_tensors="pt").pixel_values  # turn image into numbers

            # 1) normal reading
            text, conf, lowest = read_line(pixel_values)
            raws.append(text)
            if IS_MATH_MODEL:
                # math model: no cleanup.py (its rules are for regular TrOCR's mistakes), just LaTeX -> plain math
                cleaned_lines.append(to_plain(text))
            else:
                cleaned_lines.append(clean(text))

                # 2) regular TrOCR only allowed to output math characters
                math_text, conf, lowest = read_line(pixel_values, math_only=True)
            math_lines.append(to_plain(text) if IS_MATH_MODEL else to_plain(math_text))
            confs.append(conf)  # mean confidence for the whole line
            lowest_confs.append(lowest)  # confidence of its least confident token
            guesses.append(read_guesses(pixel_values))

        # pick one reading per line where the most steps agree, then label each step
        results = choose_and_label(guesses)
        math_lines = [r[0] for r in results]  # chosen reading per line
        labels = [r[1] for r in results]

        # check each step against the previous one (using the math-only reading)
        # labels = check_solution(math_lines, lowest_confs)

        print(f"\n{name}:")
        for i in range(len(line_paths)):
            print(f"  raw: {raws[i]} | cleaned: {cleaned_lines[i]} | chosen: {math_lines[i]} "
                  f"| conf {confs[i]:.2f} | lowest {lowest_confs[i]:.2f} | {labels[i]}")
            writer.writerow([name, i, raws[i], math_lines[i],
                             f"{confs[i]:.2f}", f"{lowest_confs[i]:.2f}", labels[i]])

print(f"\nsaved {out_file}")