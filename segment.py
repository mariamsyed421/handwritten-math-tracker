# segment.py: takes a photo of a multi-line solution and splits it into seperate lines
# usage: python segment.py data/A_sol1.jpg   (if no photo is given, uses data/solution.jpg)

import cv2
import numpy as np
import os  # for making folders + deleting files
import glob  # finding files by name pattern
import sys  # to read the photo name

photo = sys.argv[1] if len(sys.argv) > 1 else "data/solution.jpg"  # NEW
img = cv2.imread(photo, cv2.IMREAD_GRAYSCALE)  # load photo in grayscale
if img is None:  # if the photo can't be opened
    sys.exit(f"could not open {photo}")

# shrink big phone photos so the size-based settings below work the same on every photo
MAX_W = 1000
if img.shape[1] > MAX_W:
    scale = MAX_W / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
h, w = img.shape  # height and width in pixels

# 1. clean the whole photo (same as preprocess.py in examples)

bg = cv2.medianBlur(img, 101)  # blur away the writings to just paper + shadows
norm = cv2.divide(img, bg, scale=255)  # divide out shadows so paper is evenly white
_, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # writing = white, paper = black

# straighten the photo if the paper is tilted, so ruled lines are flat
segs = cv2.HoughLinesP(binary, 1, np.pi / 180, threshold=200, minLineLength=w // 3, maxLineGap=20)  # find long straight lines
if segs is not None:
    angles = [np.degrees(np.arctan2(y2 - y1, x2 - x1)) for x1, y1, x2, y2 in segs.reshape(-1, 4)]
    angles = [a for a in angles if abs(a) < 15]  # only nearly flat ones are ruled lines
    if angles and abs(np.median(angles)) > 0.3:
        rot = cv2.getRotationMatrix2D((w / 2, h / 2), np.median(angles), 1)  # rotate by the typical tilt
        norm = cv2.warpAffine(norm, rot, (w, h), borderValue=255)  # fill new corners with white
        _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# remove ruled lines, even dashed ones
joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (w // 100, 1)))  # connect the dashes
lines = cv2.morphologyEx(joined, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (w // 10, 1)))  # keep only long flat things
lines = cv2.dilate(lines, np.ones((5, 1), np.uint8))  # make the lines slightly thicker so they fully cover
binary = cv2.bitwise_and(binary, cv2.bitwise_not(lines))  # erase them from the ink
binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))  # reconnect strokes the erased line cut through

# find every separate blob of ink and keep ones that look like writing
n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
blobs = []  # each kept blob: (blob number, center row, height)
for i in range(1, n):  # search each blob (ignore 0, it's the background)
    x, y, bw, bh, area = stats[i]
    touches_edge = x == 0 or y == 0 or x + bw >= w or y + bh >= h
    if area > 40 and bw < w * 0.5 and not touches_edge:  # keep if not noise, not a paper ruled line, not edge junk
        blobs.append((i, y + bh / 2, bh))
if not blobs:
    sys.exit(f"{photo}: no writing found")

# 2. group blobs into lines by how high up they sit
char_h = np.median([b[2] for b in blobs if b[2] >= 20])  # typical character height
blobs.sort(key=lambda b: b[1])  # top to bottom
groups = []
for b in blobs:
    if groups and b[1] - np.mean([g[1] for g in groups[-1]]) < 0.6 * char_h:
        groups[-1].append(b)  # close enough to the current line's middle, same line
    else:
        groups.append([b])  # far below it, start a new line

# 3. real line has 2+ blobs and one tall character; anything else is a piece of a character
real = [g for g in groups if len(g) >= 2 and max(b[2] for b in g) >= 0.5 * char_h]
for g in groups:
    if any(g is r for r in real) or max(b[2] for b in g) < 0.15 * char_h:
        continue  # already a real line, or too flat to be part of a character (leftover dashes)
    mid = np.mean([b[1] for b in g])
    near = min(real, key=lambda r: abs(np.mean([b[1] for b in r]) - mid))  # closest real line
    if abs(np.mean([b[1] for b in near]) - mid) < 1.2 * char_h:
        near.extend(g)  # attach the piece to that line, otherwise drop it as junk

os.makedirs("output", exist_ok=True)  # make output folder if missing
os.makedirs("debug", exist_ok=True)  # keeps every photo's line images to look at them later
photo_name = os.path.splitext(os.path.basename(photo))[0]  
for f in glob.glob("output/line_*.jpg"):
    os.remove(f)  # delete old line images

# 4. crop each line and save it
pad = 20  # margin around each line
for i, g in enumerate(real):
    mask = np.isin(labels, [b[0] for b in g]).astype(np.uint8) * 255  # only this line's blobs
    ys, xs = np.where(mask > 0)
    crop = 255 - mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]  # flip to black on white for TrOCR
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)  # white margin
    cv2.imwrite(f"output/line_{i}.jpg", crop)
    cv2.imwrite(f"debug/{photo_name}_line_{i}.jpg", crop)  # copy for checking later

print(f"{photo}: found {len(real)} lines")