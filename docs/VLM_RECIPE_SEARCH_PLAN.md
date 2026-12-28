# Plan: Bare-Bones Notebook — Build a Vision Model, Photo -> Recipes

Author: Mason

---

## Goal

It works in two steps:
1. **Our own vision model** (we build and train it) finds which foods are in
   the photo.
2. **A recipe lookup** finds the recipes that use those foods and ranks them.

The food list from step 1 is also printed, so you can see why each recipe was
picked.

Cell order:
1. Data processing
2. Build the model
3. Train it, with plots of how well it performs
4. Recipe lookup
5. Several cells that each take an image path and print the recipe list

```
image path ─> [our model] ─> foods detected ─> [recipe lookup] ─> recipe list
                              (middle step)                       (final output)
```

The model itself outputs food labels with scores, not recipes: we have photos
labeled with foods, but no photos labeled with recipes, so the lookup handles
that last step. Generating text (writing sentences or captions) is out of
scope for now.

---


| File | Used for |
| --- | --- |
| `Data/grocery_store/` | 5,421 labeled food photos, 43 foods (fruit, veg, dairy), 224x224 |
| `recipes_slim.csv.gz` | 228,837 Food.com recipes with normalized ingredient lists + ratings |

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