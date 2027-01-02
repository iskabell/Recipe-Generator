"""
Merge several cleaned image datasets into one folder-per-ingredient dataset.

Two kinds of source are supported:
  FOLDER_SOURCES    <root>/<ingredient>/<image>.jpg      (e.g. our Hugging Face data)
  MANIFEST_SOURCES  a manifest.csv listing image path, split and label
                    (e.g. Data/grocery_store/processed)

Output:
    data/merged/<ingredient>/<source>__<name>.jpg
    data/merged/metadata.csv   (filepath, ingredient, source, split)
    data/merged/report.txt

Install:  pip install pillow imagehash tqdm pandas
Run:      python merge_datasets_v2.py   (from the repo root)
"""

import difflib
import os
import random
from collections import defaultdict

import imagehash
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

# ---------- CONFIG ----------
FOLDER_SOURCES = {
    "hf_ingredients": "data/cleaned",
}

# Column names are auto-detected from the candidates below; set a key to
# override (e.g. "label_col": "fine_name" to use the detailed class instead).
MANIFEST_SOURCES = {}
#     "grocery": {
#         "root": "Data/grocery_store/processed",
#         "manifest": "manifest.csv",
#         # "path_col": "...", "split_col": "...", "label_col": "...",
#         # Re-label images by their detailed class. Keys are the fine_name
#         # lowercased with spaces/hyphens turned into underscores.
#         # The grocery "potato" group includes sweet potatoes, so split them out.
#         "fine_col": "fine_name",
#         "fine_overrides": {"sweet_potato": "sweet_potato"},
#     },
# }

OUTPUT_DIR = "data/merged"
IMG_SIZE = (224, 224)
VAL_FRAC, TEST_FRAC, SEED = 0.15, 0.15, 42   # only used for FOLDER_SOURCES

# Cap on TRAIN images per ingredient for a source. Val and test are never capped,
# so scores stay comparable between capped and uncapped runs.
# {"grocery": 50} keeps at most 50 grocery training images per ingredient
# (a random subset, same every run). Use {} for no cap.
MAX_TRAIN_PER_CLASS = {"grocery": 50}

# Labels to leave out (after normalization), e.g. packaged products that
# aren't useful as recipe ingredients: {"juice", "yogurt"}
EXCLUDE_LABELS = {"juice"}

# Map alternate names to ONE canonical name (lowercase, underscores).
SYNONYMS = {
    "scallion": "green_onion",
    "spring_onion": "green_onion",
    "beluga_lentils": "black_lentils",
    "orange_lentils": "red_lentils",
    "red_beet": "beet",
    "red_grapefruit": "grapefruit",
    "satsumas": "mandarin",
}

# ---- Label grouping: collapse look-alike variants into one broader class ----
# A class whose name ENDS with one of these becomes the group name
# (kosher_salt -> salt, savoy_cabbage -> cabbage).
GROUP_SUFFIXES = {
    "_salt": "salt",
    "_sugar": "sugar",
    "_flour": "flour",
    "_olives": "olives",
    "_lentils": "lentils",
    "_cabbage": "cabbage",
}

GROUP_PREFIXES = {
    "sprouted_": "sprouts",
}
# Exact renames (variant -> group)
GROUP_EXACT = {
    "swiss_chard": "chard", "chard_stalk": "chard",
    "broccoli_stem": "broccoli",
    "pearl_onion": "onion",
    "elephant_garlic": "garlic",
    "white_peach": "peach",
    "sour_cherry": "cherry", "black_cherry": "cherry",
    "tangerine": "mandarin",
    # pasta shapes
    "fusilli": "pasta", "rotini": "pasta", "macaroni": "pasta", "penne": "pasta",
    "rigatoni": "pasta", "farfalle": "pasta", "linguine": "pasta",
    "fettuccine": "pasta", "lasagna": "pasta", "spaghetti": "pasta",
}
# Never group these, even if they match a suffix above (they change a recipe).
KEEP_SEPARATE = {"almond_flour", "coconut_flour"}

# ---- Team decisions: same ingredient under a different name or packaging ----
GROUP_EXACT.update({
    "buffalo": "bison",     # buffalo meat is bison
    "deer": "venison",      # deer meat is venison (elk is left separate; add "elk": "venison" if the team agrees)
})
# Canned and jarred ingredients become the plain ingredient
CANNED_TO_BASE = {
    # fruit
    "canned_apples": "apple", "canned_apricots": "apricot", "canned_cherries": "cherry",
    "canned_lychee": "lychee", "canned_mandarin_oranges": "mandarin", "canned_mango": "mango",
    "canned_peaches": "peach", "canned_pears": "pear", "canned_pineapples": "pineapple",
    # vegetables
    "canned_beets": "beet", "canned_carrots": "carrot", "canned_corn": "corn",
    "canned_green_beans": "green_beans", "canned_mushrooms": "mushroom", "canned_peas": "green_peas",
    "canned_pumpkin": "pumpkin", "canned_tomatoes": "tomato",
    "canned_artichoke_hearts": "artichoke", "jarred_artichokes": "artichoke",
    "jarred_capers": "capers", "jarred_horseradish": "horseradish",
    # beans
    "canned_black_beans": "black_beans", "canned_cannellini_beans": "cannellini_beans",
    "canned_chickpeas": "chickpeas", "canned_kidney_beans": "kidney_beans",
    "canned_lima_beans": "lima_beans", "canned_navy_beans": "navy_beans",
    "canned_pinto_beans": "pinto_beans",
    # fish and shellfish
    "canned_anchovies": "anchovies", "canned_clams": "clams", "canned_crab": "crab",
    "canned_mackerel": "mackerel", "canned_oysters": "oysters", "canned_salmon": "salmon",
    "canned_sardines": "sardines", "canned_shrimp": "shrimp", "canned_trout": "trout",
    "canned_tuna": "tuna",
}
GROUP_EXACT.update(CANNED_TO_BASE)
# Left separate on purpose (a different prepared food, not just a packaged ingredient):
# canned_baked_beans, canned_refried_beans, canned_fruit_cocktail, jarred_pasta_sauce,
# jarred_pesto, jarred_pickles, jarred_salsa, jarred_sun_dried_tomatoes, jarred_peppers

# Your call - uncomment to group more. Check recipes still make sense first.
# GROUP_SUFFIXES["_oil"] = "oil"                 # olive vs sesame oil differ in cooking
# GROUP_EXACT.update({k: "peas" for k in ["green_peas", "field_peas", "split_peas",
#                                         "yellow_peas", "white_peas", "pigeon_peas"]})
# GROUP_SUFFIXES.update({"_beans": "beans"})     # would merge canned/sprouted beans too
# for g in ["barley", "bulgur", "cracked_wheat", "einkorn", "emmer", "farro",
#           "freekeh", "kamut", "spelt"]:
#     GROUP_EXACT[g] = "ancient_grains"
# ----------------------------

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
PATH_CANDIDATES = ["path", "image_path", "relative_path", "file", "filename"]
SPLIT_CANDIDATES = ["split"]
LABEL_CANDIDATES = ["ingredient_group", "normalized_ingredient_group",
                    "ingredient", "group", "coarse_name", "label"]


GROUP_LOG = defaultdict(set)   # final label -> original names merged into it


def norm_name(name) -> str:
    return str(name).lower().strip().replace(" ", "_").replace("-", "_")


def canonical_label(name) -> str:
    orig = norm_name(name)
    label = SYNONYMS.get(orig, orig)
    label = GROUP_EXACT.get(label, label)
    if label not in KEEP_SEPARATE:
        for prefix, group in GROUP_PREFIXES.items():
            if label.startswith(prefix):
                label = group
                break
    if label not in KEEP_SEPARATE:
        for suffix, group in GROUP_SUFFIXES.items():
            if label.endswith(suffix):
                label = group
                break
    if label != orig:
        GROUP_LOG[label].add(orig)
    return label


def normalize_split(s) -> str:
    s = str(s).lower().strip()
    return {"validation": "val", "valid": "val", "dev": "val"}.get(s, s)


def pick_column(df, override, candidates, what):
    if override:
        return override
    for c in candidates:
        if c in df.columns:
            return c
    raise SystemExit(
        f"Could not find the {what} column in the manifest.\n"
        f"Columns available: {list(df.columns)}\n"
        f"Set it explicitly in MANIFEST_SOURCES (e.g. \"{what}_col\": \"...\")."
    )


def load_folder_source(source, root):
    items = []
    for cls in sorted(os.listdir(root)):
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(IMG_EXTS):
                items.append({"source": source, "label": canonical_label(cls),
                              "orig": norm_name(cls),
                              "path": os.path.join(cls_dir, fname), "split": None})
    return items


def load_manifest_source(source, cfg):
    root = cfg["root"]
    df = pd.read_csv(os.path.join(root, cfg["manifest"]))
    pcol = pick_column(df, cfg.get("path_col"), PATH_CANDIDATES, "path")
    scol = pick_column(df, cfg.get("split_col"), SPLIT_CANDIDATES, "split")
    lcol = pick_column(df, cfg.get("label_col"), LABEL_CANDIDATES, "label")
    print(f"[{source}] using columns: path={pcol}, split={scol}, label={lcol}")
    fcol = cfg.get("fine_col")
    overrides = cfg.get("fine_overrides", {})
    remapped = 0

    def label_for(r):
        nonlocal remapped
        if fcol and fcol in df.columns and overrides:
            fine = str(r[fcol]).lower().strip().replace(" ", "_").replace("-", "_")
            if fine in overrides:
                new = canonical_label(overrides[fine])
                if new != canonical_label(r[lcol]):
                    remapped += 1
                return new
        return canonical_label(r[lcol])

    orig_col = fcol if (fcol and fcol in df.columns) else lcol   # finest label available
    rows = [{"source": source, "label": label_for(r), "orig": norm_name(r[orig_col]),
             "path": os.path.join(root, r[pcol]), "split": normalize_split(r[scol])}
            for _, r in df.iterrows()]
    if overrides:
        print(f"[{source}] relabeled {remapped} images using fine-name overrides")
    return rows


def assign_random_splits(items):
    """Stratified train/val/test split for items that have no split yet."""
    rng = random.Random(SEED)
    by_label = defaultdict(list)
    for it in items:
        if it["split"] is None:
            by_label[it["label"]].append(it)
    for group in by_label.values():
        rng.shuffle(group)
        n = len(group)
        if n < 3:
            for it in group:
                it["split"] = "train"
            continue
        n_val = max(1, round(n * VAL_FRAC))
        n_test = max(1, round(n * TEST_FRAC))
        for j, it in enumerate(group):
            it["split"] = "val" if j < n_val else "test" if j < n_val + n_test else "train"


def main():
    items = []
    for source, root in FOLDER_SOURCES.items():
        if os.path.isdir(root):
            items += load_folder_source(source, root)
        else:
            print(f"WARNING: {root} not found, skipping '{source}'")
    for source, cfg in MANIFEST_SOURCES.items():
        if os.path.isdir(cfg["root"]):
            items += load_manifest_source(source, cfg)
        else:
            print(f"WARNING: {cfg['root']} not found, skipping '{source}' "
                  f"(did you run unpack_images.py?)")

    items = [it for it in items if it["label"] not in EXCLUDE_LABELS]
    assign_random_splits(items)

    # ---- Hash every image ----
    good = []
    for it in tqdm(items, desc="Hashing"):
        try:
            img = ImageOps.exif_transpose(Image.open(it["path"])).convert("RGB")
            it["hash"] = str(imagehash.phash(img))
            good.append(it)
        except Exception:
            print(f"Skipping unreadable image: {it['path']}")
    items = good

    # Same photo under different labels -> can't trust it, drop all copies
    labels_per_hash = defaultdict(set)
    for it in items:
        labels_per_hash[it["hash"]].add(it["label"])
    ambiguous = {h for h, labs in labels_per_hash.items() if len(labs) > 1}

    # Sort so train copies are kept first: a duplicate in val/test is the one dropped,
    # which prevents the same image appearing in both train and test.
    random.Random(SEED).shuffle(items)   # so the cap below keeps a random subset
    items.sort(key=lambda d: SPLIT_ORDER.get(d["split"], 9))   # stable: order within a split stays shuffled

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    seen, records = set(), []
    kept_train = defaultdict(int)   # (source, label) -> train images written so far
    dropped = {"ambiguous_label": 0, "duplicate": 0, "capped_train": 0}
    for it in tqdm(items, desc="Writing"):
        h = it["hash"]
        if h in ambiguous:
            dropped["ambiguous_label"] += 1
            continue
        if h in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(h)

        cap = MAX_TRAIN_PER_CLASS.get(it["source"])
        if cap is not None and it["split"] == "train":
            key = (it["source"], it["label"])
            if kept_train[key] >= cap:
                dropped["capped_train"] += 1
                continue
            kept_train[key] += 1

        out_dir = os.path.join(OUTPUT_DIR, it["label"])
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(it["path"]))[0]
        out_name = f"{it['source']}__{stem}.jpg"
        img = ImageOps.exif_transpose(Image.open(it["path"])).convert("RGB")
        img.resize(IMG_SIZE, Image.LANCZOS).save(os.path.join(out_dir, out_name), quality=95)
        records.append({"filepath": f"{it['label']}/{out_name}", "ingredient": it["label"],
                        "source": it["source"], "split": it["split"],
                        "original_label": it.get("orig", it["label"])})

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUTPUT_DIR, "metadata.csv"), index=False)

    # ---- Report ----
    counts = df["ingredient"].value_counts()
    names = sorted(counts.index)
    similar = []
    for n in names:
        for m in difflib.get_close_matches(n, names, n=3, cutoff=0.8):
            if m != n and (m, n) not in similar:
                similar.append((n, m))

    split_counts = df.groupby(["ingredient", "split"]).size().unstack(fill_value=0)
    for s in ("train", "val", "test"):
        if s not in split_counts:
            split_counts[s] = 0
    no_train = split_counts.index[split_counts["train"] == 0].tolist()
    no_val = split_counts.index[split_counts["val"] == 0].tolist()
    no_test = split_counts.index[split_counts["test"] == 0].tolist()
    per_source = df.groupby("source").agg(images=("filepath", "count"),
                                          classes=("ingredient", "nunique"))
    only_one = df.groupby("ingredient")["source"].nunique()
    only_one = only_one[only_one == 1].index

    merged_groups = [f"  {g}: {', '.join(sorted(m))}" for g, m in sorted(GROUP_LOG.items())]
    lines = [
        f"Dropped: {dropped}",
        f"\nMerged into broader classes ({len(GROUP_LOG)} groups) - check these:",
        *merged_groups,
        f"Total images: {len(df)} | classes: {counts.shape[0]}",
        f"Per split: {df['split'].value_counts().to_dict()}",
        f"Images per class: min={counts.min()}, median={int(counts.median())}, max={counts.max()}",
        "\nPer source:", per_source.to_string(),
        f"\nClasses that appear in only ONE source: {len(only_one)}",
        f"\nClasses with NO train images ({len(no_train)}): {no_train}",
        f"Classes with no val images ({len(no_val)}): {no_val}",
        f"Classes with no test images ({len(no_test)}): {no_test}",
        f"\nSimilar class names - merge via SYNONYMS if the same thing ({len(similar)}):",
        *[f"  {a}  ~  {b}" for a, b in similar],
        "\nSmallest classes:",
        *[f"  {k}: {v}" for k, v in counts.tail(15).items()],
    ]
    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(OUTPUT_DIR, "report.txt"), "w") as f:
        f.write(report)


if __name__ == "__main__":
    main()