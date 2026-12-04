# Plan: Bare-Bones Notebook — Build a Vision Model, Photo -> Recipes

Author: Mason

---

## Goal

One Jupyter notebook, with no frontend, server or API calls. **We build and
train our own vision model.** It takes an image with several different foods
and outputs which foods it sees, then a list of recipes that use them.

Cell order:
1. Data processing
2. Build the model
3. Train it, with plots of how well it performs
4. Several cells that each take an image path and print the output

```
image path ─> [our model] ─> foods detected ─> recipe lookup ─> recipe list
```

Generating text (writing sentences or captions) is out of scope for now. The
model's output is a list of food labels with scores.

---

## Data we use (all on `main`, not yet on `Mason`)

| File | Used for |
| --- | --- |
| `Data/grocery_store/` | 5,421 labeled food photos, 43 foods (fruit, veg, dairy), 224x224 |
| `recipes_slim.csv.gz` | 228,837 Food.com recipes with normalized ingredient lists + ratings |

**Step 0 (decided): merge `main` into `Mason`.** This brings in the Grocery
Store data, the recipe files and `text_utils.py`, and keeps your existing
`Data/Data_example.py`. It happens only once Mason gives the go to build.

**Problem:** every Grocery Store photo shows **one** food, but our input is a
photo of **many** foods.
**Fix (data processing):** build synthetic **collages** that paste 1-4
different food photos into a 2x2 grid. The label is every food in the collage.
This teaches the model to report several foods from a single image, using only
data we already have.

---

## Cell-by-cell plan

### Cell 1: Setup
Imports (`torch`, `torchvision`, `pandas`, `numpy`, `matplotlib`), a fixed
random seed, file paths and settings (collage counts, batch size, epochs,
learning rate).

### Cell 2: Data processing
- Unpack the Grocery Store images with the existing `unpack_images.py`, only if
  they aren't already unpacked.
- Read `manifest.csv` (image path, split, food label) and `labels.csv` (43
  food names).
- **Splits:**
  - Use the original **test** images for testing, and never train on them.
  - Hold out 15% of the **train** images (per food) as validation. The
    original validation split is missing 6 foods, so it isn't used.
- Build the collage datasets: about 5,000 train, 800 validation and 1,500 test
  collages. Each one holds 1-4 different foods (1 food = the full image,
  2-4 = a 2x2 grid with gray empty cells).
- Labels are a "multi-hot" vector of 43 zeros and ones: a 1 for each food in
  the image.

### Cell 3: Show sample collages
A grid of 8 training collages with their food labels, as a visual check that
the data is right.

### Cell 4: Build the model
- **Image encoder:** pretrained ResNet18 (ImageNet), **frozen**. It turns an
  image into 512 numbers that describe it.
- **Head (what we train):** Linear 512->256, ReLU, Dropout 0.3, Linear 256->43.
  That's one score per food, about 142k trainable parameters.
- Output: a sigmoid on each score gives a 0-1 value per food. Every food above
  a threshold counts as "detected". This is multi-label, unlike softmax, which
  forces exactly one answer.
- **Speed trick:** the encoder is frozen, so its output for a given image never
  changes. We run every collage through it **once** (about 28 ms per image on
  this CPU, a few minutes total), save the features, and train the head on
  those. Training then takes seconds per epoch.

### Cell 5: Train
- Loss: `BCEWithLogitsLoss` (the standard multi-label loss). Optimizer: AdamW,
  learning rate 1e-3, about 40 epochs.
- Each epoch, record train loss, validation loss, and validation micro and
  macro F1.
- Keep the weights from the epoch with the best validation macro F1.
- Pick the detection threshold (0.1-0.85) that gives the best validation F1.

### Cell 6: Performance plots
- Train vs validation loss curves.
- Validation F1 per epoch, with the best epoch marked.
- **Test** F1 for each of the 43 foods (bar chart), showing which foods it
  confuses.
- Printed test scores: micro F1, macro F1, and the share of images where every
  food was exactly right.

### Cell 7: Example predictions
8 test collages showing true foods vs predicted foods (green if all right, red
if not). Then save the trained head to `outputs/food_tagger_head.pt`.

### Cell 8: Recipe lookup setup
- Load `recipes_slim.csv.gz` and build a table from each food to the recipes
  that use it.
- **Matching rule:** a recipe ingredient matches a food if it equals the name
  or ends with it. "granny smith apple" matches **apple**; "apple juice" does
  not.
- **Small alias table** for labels that don't appear in the recipes as-is:
  `satsumas` -> mandarin orange / clementine, `red beet` -> beet,
  `red grapefruit` -> grapefruit, `juice` -> orange juice / apple juice.
- **Block list** for wrong matches: coconut, almond and rice milk (not milk),
  sweet potato (not potato), bitter melon.
- **Ranking:** most detected foods used first, then a rating score (an average
  pulled toward the overall mean, so a recipe with one 5-star review doesn't
  beat one with hundreds of 4.8s), then fewer total ingredients.
- One function, `recipes_from_image(path)`, does it all: load the image, run
  the model, print the detected foods and scores, and show the top 10 recipes.

### Cells 9-12: Try it on images (one image path per cell)
- **Cell 9:** a single-food test photo.
- **Cell 10:** a multi-food test collage saved to disk, then loaded by path.
- **Cell 11:** another multi-food collage.
- **Cell 12:** your own photo (`my_photos/fridge.jpg`). Change the path and
  run it.
- **Edge cases:**
  - Missing file: prints "Image not found" instead of crashing.
  - No food above the threshold: falls back to the single best guess.
  - No recipe matches: prints a message.

---

## Code organization (follows team rules)

- Classes go in a separate file, `food_model.py`, one class per divider block:
  - `CollageDataset`: builds the collages and their labels.
  - `FoodTagger`: frozen encoder + trainable head, plus a `load_image(path)`
    helper that prepares any photo the same way as the training images.
- Plain functions stay in the notebook cells, each with a one-line comment and
  a one-sentence docstring.
- No API keys are needed.

## Libraries

| Library | Installed? |
| --- | --- |
| torch, torchvision, pandas, numpy, matplotlib, Pillow | Yes |
| ipykernel (runs the notebook in VS Code) | Yes |
| jupyter / notebook (only needed outside VS Code) | No |
| ResNet18 pretrained weights (~45 MB) | Downloads automatically on first run |

---

## Known limits (fine for bare bones)

- **The model only knows 43 foods** (fruit, vegetables, dairy). It can't detect
  chicken, rice, pasta, spices and so on. Fixing that needs more labeled data.
- **Collages are not real photos.** Results on a real cluttered fridge photo
  will be worse than the test scores. Test on a few of our own photos to see
  by how much.
- **The encoder is frozen.** Fine-tuning its last layers could improve
  accuracy, but it's much slower on CPU.
- **No recipe steps:** `recipes_slim` only has names, ingredients, time and
  ratings.

## Possible next steps after it works
1. Unfreeze ResNet18's last block and fine-tune.
2. Add more foods from the HF food-ingredients dataset (what
   `Data_example.py` already samples).
3. A "words" stage later: turn the detected foods into a text description or
   recipe suggestion.

---

## Next steps
1. Mason reviews and approves this plan.
2. On approval: merge `main` into `Mason`.
3. Build `food_model.py`, test it on its own, then build the notebook cell by
   cell.
