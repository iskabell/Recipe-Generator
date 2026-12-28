"""
Match a list of ingredients to recipes for the Recipe-Generator project.

Give it the ingredients you have and it ranks the 228,837 Food.com recipes in
recipes_slim.csv.gz by how many of their ingredients you already own.

Run from the repository root (needs only the Python standard library):

    python recipe_matcher.py "chicken, garlic, onion, rice"
    python recipe_matcher.py "eggs, milk, flour" --top 5 --sort share

The smaller AllRecipes set still works:

    python recipe_matcher.py "eggs, milk" --recipes Data/allrecipes_cleaned.csv

Or from Python:

    from recipe_matcher import RecipeMatcher
    matches, unknown = RecipeMatcher.from_csv().match(["eggs", "milk", "flour"])

HOW INGREDIENTS ARE COMPARED
  * Names are cleaned first: lowercase, singular, no packaging or prep words
    ("2 ripe Tomatoes" -> "tomato").
  * A general name and a specific one match, in either direction: "cheese"
    matches "cheddar cheese", "red onion" matches "onion".
  * Foods that only share a word do not match: "butter" is not
    "peanut butter", "milk" is not "coconut milk" (see DISTINCT_FOODS).
  * A bare "pepper" means black pepper, as it does in the recipes. For the
    vegetable, say "bell pepper".

HOW RECIPES ARE RANKED (assumptions for the team to review)
  * sort="count" (default): most of your ingredients used first, then the
    largest fraction of the recipe covered, then rating. Each ingredient you
    give counts once, even if the recipe lists several kinds of it. Food.com ratings with few reviews are pulled toward
    the average, so one 5-star review does not beat hundreds of 4.8s.
  * sort="share": the largest fraction of the recipe covered first. This
    favors short recipes you can nearly make right now.
  * Salt, water and other staples count like any other ingredient, so list
    them if you have them.
"""
import argparse
import csv
import functools
import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECIPES_CSV = ROOT / "recipes_slim.csv.gz"
LABELS_CSV = ROOT / "Data/grocery_store/processed/labels.csv"

AVERAGE_RATING = 4.66    # mean Food.com rating (recipes_cleaning_report.md)
PRIOR_RATINGS = 5        # how many average reviews every recipe starts with

# --------------------------------------------------------------------------
# Word lists used to compare names
# --------------------------------------------------------------------------
# Packaging, size and prep words that do not change what the food is.
NOISE_WORDS = set("""
    a an and or of the to taste about each extra
    bag bottle box bunch can canned carton container cube head jar package
    packet stalk ear inch fluid jigger splash
    cup tablespoon teaspoon tbsp tsp ounce oz pound lb gram kg ml
    large small medium jumbo thick thin whole ripe fresh freshly raw
    chopped diced minced sliced shredded grated crushed crumbled ground melted
    softened beaten peeled unpeeled cubed halved seeded pitted squeezed cut
    drained rinsed packed cooked uncooked prepared refrigerated frozen chilled
    cold warm hot lukewarm boiling finely roughly thinly coarsely lightly
    boneless skinless bone in skin on lean
    unsalted salted unsweetened low reduced fat free nonfat sodium
    leaf root wedge floret kernel half chunk loaf frying dusting optional
    very firmly loosely torn sifted gluten
""".split())

# ...except in these names, where they are part of the food.
FIXED_NAMES = ("hot sauce", "hot pepper", "hot dog", "hot chocolate",
               "whole wheat")

IRREGULAR = {"leaves": "leaf", "halves": "half", "loaves": "loaf",
             "chilies": "chili", "chily": "chili"}   # Food.com data says "chily"
# Words ending in "s" that are already singular.
NOT_PLURAL = {"asparagus", "hummus", "couscous", "molasses", "swiss", "bass",
              "citrus", "schnapps", "octopus", "watercress"}

# Different names for the same food, applied after cleaning.
ALIASES = {
    "pepper": "black pepper",
    "green pepper": "green bell pepper",
    "yellow pepper": "yellow bell pepper",
    "jalapeno": "jalapeno pepper",
    "garlic clove": "garlic",
    "vanilla": "vanilla extract",
    "vanilla essence": "vanilla extract",
    "bread crumb": "breadcrumb",
    "soymilk": "soy milk",
    "scallion": "green onion",
    "spring onion": "green onion",
    "aubergine": "eggplant",
    "courgette": "zucchini",
    "yoghurt": "yogurt",
    "chickpea": "garbanzo bean",
    "powdered sugar": "confectioner sugar",
    "icing sugar": "confectioner sugar",
    "cornflour": "cornstarch",
    "corn starch": "cornstarch",
    "chicken stock": "chicken broth",
    "beef stock": "beef broth",
    "vegetable stock": "vegetable broth",
    "cheddar": "cheddar cheese",
    "feta": "feta cheese",
    "mozzarella": "mozzarella cheese",
    "parmesan": "parmesan cheese",
    "satsuma": "mandarin orange",
    "clementine": "mandarin orange",
    "red grapefruit": "grapefruit",
    "red beet": "beet",
    "half": "half and half",           # "half-and-half" after cleaning
    "butter margarine": "butter",      # the recipe said "butter or margarine"
    "margarine butter": "butter",
}
# "red pepper" is nearly always crushed red pepper in the recipes, but someone
# listing what is in their fridge means the vegetable.
RECIPE_ALIASES = {**ALIASES, "red pepper": "red pepper flake"}
USER_ALIASES = {**ALIASES, "red pepper": "red bell pepper"}

# Foods whose last word is a different food. They only match themselves (and
# more specific versions, such as "creamy peanut butter").
DISTINCT_FOODS = {
    "almond butter", "apple butter", "cashew butter", "cocoa butter",
    "cookie butter", "peanut butter",
    "almond milk", "cashew milk", "coconut milk", "condensed milk",
    "evaporated milk", "oat milk", "rice milk", "sour milk", "soy milk",
    "oat yogurt", "soy yogurt",
    "ice cream", "sour cream", "whipped cream",
    "cream cheese", "cottage cheese", "ricotta cheese",
    "almond flour", "coconut flour", "rice flour",
    "brown sugar", "confectioner sugar",
    "chili oil", "sesame oil", "truffle oil",
    "celery salt", "garlic salt", "onion salt", "seasoned salt",
    "seasoning salt",
    "coconut water", "rose water", "soda water", "sparkling water",
    "tonic water", "blossom water",
    "lemon juice", "lime juice", "pickle juice", "tomato juice", "clam juice",
    "rice wine", "cauliflower rice", "broccoli rice",
    "green bean", "coffee bean", "vanilla bean",
    "sweet potato", "mashed potato", "dried onion", "fried onion",
    "green onion", "sun dried tomato", "candy corn", "corned beef",
    "crystallized ginger", "candied ginger", "pickled ginger",
    "bitter melon", "prickly pear", "mandarin orange",
}

# Words too vague to stand for a specific food: a recipe that just says "sauce"
# is not covered by soy sauce.
VAGUE_NAMES = {"sauce", "white", "fruit", "seasoning", "spice", "powder", "mix",
               "extract", "seed", "nut", "vegetable", "herb"}

# "chicken" matches "chicken breast", but "chicken breast" is not
# "chicken wing".
CUT_WORDS = set("""
    breast thigh wing leg quarter drumstick tenderloin tender shoulder loin
    rib roast steak chop brisket shank chuck sirloin stew meat short flank
    round fillet filet section
""".split())

# Having the first food also gives you the others, but not the reverse.
ALSO_PROVIDES = {
    "lemon": ("lemon juice", "lemon zest", "lemon peel"),
    "lime": ("lime juice", "lime zest", "lime peel"),
    "orange": ("orange juice", "orange zest", "orange peel"),
    "egg": ("egg white", "egg yolk"),
    "pasta": ("spaghetti", "macaroni", "penne", "linguine", "fettuccine",
              "rigatoni", "rotini"),
}


# --------------------------------------------------------------------------
# Cleaning and comparing names
# --------------------------------------------------------------------------
def singular(word):
    if word in IRREGULAR:
        return IRREGULAR[word]
    if word in NOT_PLURAL or len(word) <= 3 or word.endswith(("ss", "us")):
        return word
    if word.endswith("ies") and len(word) > 5 and word != "cookies":
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "oes")):
        return word[:-2]
    return word[:-1] if word.endswith("s") else word


def normalize(name, aliases=USER_ALIASES):
    """'2 ripe Tomatoes, diced' -> 'tomato'. Returns '' if no food is left."""
    text = re.sub(r"\(.*?\)", " ", name.lower()).split(",")[0]
    text = re.sub(r"[^a-z\s]", " ", text)
    # "tomatoes with juice", "butter at room temperature" -> the food itself
    text = re.split(r"\b(?:with|at|as needed)\b", text)[0]
    # "tuna in water", "tomatoes packed in oil" -> the food itself
    text = re.split(r"\b(?:packed )?in (?:\w+ )*(?:juice|oil|water|syrup)\b", text)[0]
    words = [singular(w) for w in text.split()]
    cleaned = " ".join(words)
    keep = {w for food in FIXED_NAMES if food in cleaned for w in food.split()}
    kept = [w for w in words if w in keep or (w not in NOISE_WORDS and len(w) > 1)]
    if not kept and "half" in words:
        kept = ["half"]
    result = " ".join(kept)
    return aliases.get(result, result)


def _ends_with(name, ending):
    return name == ending or name.endswith(" " + ending)


@functools.lru_cache(maxsize=None)
def _distinct_food(name):
    """The DISTINCT_FOODS entry this name is a kind of, or None."""
    name = _without_cut(name)          # "corned beef brisket" -> "corned beef"
    return next((food for food in DISTINCT_FOODS if _ends_with(name, food)), None)


@functools.lru_cache(maxsize=None)
def _without_cut(name):
    words = name.split()
    while len(words) > 1 and words[-1] in CUT_WORDS:
        words.pop()
    return " ".join(words)


def _same_food(have, need):
    if have == need:
        return True
    if need in VAGUE_NAMES or _distinct_food(have) != _distinct_food(need):
        return False
    return (_ends_with(have, need) or _ends_with(need, have)
            or _ends_with(_without_cut(need), have)
            or _ends_with(_without_cut(have), need))


def ingredients_match(have, need):
    """Does owning `have` cover the recipe ingredient `need`? (cleaned names)"""
    if not have or not need:
        return False
    return any(_same_food(food, need)
               for food in (have, *ALSO_PROVIDES.get(have, ())))


# --------------------------------------------------------------------------
# Loading recipes
# --------------------------------------------------------------------------
def _recover_lost_names(raw_ingredients):
    """Names that clean_allrecipes.py lost by cutting at the first comma.

    '2 skinless, boneless chicken breasts' was saved as just 'skinless'. When
    the text before the first comma names no food, use the next part that does.
    """
    names = []
    for raw in raw_ingredients:
        if re.search(r"\bwhole cloves\b", raw.lower()):
            names.append("clove")
            continue
        parts = re.sub(r"\(.*?\)", " ", raw).split(",")
        if len(parts) > 1 and not normalize(parts[0], RECIPE_ALIASES):
            found = (normalize(re.split(r"\s-\s", p)[0], RECIPE_ALIASES)
                     for p in parts[1:])
            names.append(next((name for name in found if name), ""))
    return [name for name in names if name]


@functools.lru_cache(maxsize=None)
def _foodcom_names(raw):
    """Cleaned names for one Food.com ingredient ("salt and pepper" is two)."""
    both = re.fullmatch(r"(.*\bsalt) (?:&|and) (.*\bpepper)", raw)
    parts = both.groups() if both else (raw,)
    # Keep the original if cleaning removes everything ("m&m'").
    return tuple(normalize(part, RECIPE_ALIASES) or part for part in parts)


def foodcom_ingredients(row):
    """Cleaned, de-duplicated ingredient names for one Food.com row."""
    return tuple(dict.fromkeys(name for raw in json.loads(row["ingredients_norm"])
                               for name in _foodcom_names(raw)))


def recipe_ingredients(row):
    """Cleaned, de-duplicated ingredient names for one AllRecipes row."""
    names = [normalize(i, RECIPE_ALIASES) for i in row["ingredients"].split(" | ")]
    if "" in names:
        names += _recover_lost_names(row["ingredients_raw"].split(" | "))
    return tuple(dict.fromkeys(name for name in names if name))


@dataclass(frozen=True)
class Recipe:
    name: str
    ingredients: tuple
    rating: float | None = None
    total_minutes: float | None = None
    n_ratings: int | None = None       # None if the data does not say

    @property
    def rank_rating(self):
        """Rating used for ranking: few reviews are pulled toward the average."""
        if self.rating is None:
            return 0
        if self.n_ratings is None:
            return self.rating
        return ((self.rating * self.n_ratings + AVERAGE_RATING * PRIOR_RATINGS)
                / (self.n_ratings + PRIOR_RATINGS))


@dataclass(frozen=True)
class Match:
    recipe: Recipe
    matched: tuple
    missing: tuple
    used: int                          # how many of the given ingredients it uses

    @property
    def share(self):
        return len(self.matched) / len(self.recipe.ingredients)


def _foodcom_recipe(row):
    return Recipe(
        name=" ".join(row["name"].split()),
        ingredients=foodcom_ingredients(row),
        rating=float(row["avg_rating"]) if row["avg_rating"] else None,
        total_minutes=float(row["minutes"]) if row["minutes"] else None,
        n_ratings=int(float(row["n_ratings"] or 0)),
    )


def _allrecipes_recipe(row):
    return Recipe(
        name=row["recipe_name"],
        ingredients=recipe_ingredients(row),
        rating=float(row["rating"]) if row["rating"] else None,
        total_minutes=float(row["total_minutes"]) if row["total_minutes"] else None,
    )


def load_recipes(path=RECIPES_CSV):
    """Read either recipe file; the columns say which one it is."""
    open_file = gzip.open if str(path).endswith(".gz") else open
    with open_file(path, "rt", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        is_foodcom = "ingredients_norm" in reader.fieldnames
        to_recipe = _foodcom_recipe if is_foodcom else _allrecipes_recipe
        recipes = [to_recipe(row) for row in reader]
    return [r for r in recipes if r.ingredients]


def names_from_classifier(class_names, labels_path=LABELS_CSV):
    """Turn train_ingredient_model.py class names into ingredient names.

    Use this for photo predictions: the class "Pepper" is a bell pepper, not
    the spice, and labels.csv already records that.
    """
    with open(labels_path, newline="", encoding="utf-8") as f:
        names = {row["original_name"]: row["ingredient"] for row in csv.DictReader(f)}
    return [names[c] for c in class_names]


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------
class RecipeMatcher:
    def __init__(self, recipes):
        self.recipes = list(recipes)
        self.vocabulary = {i for r in self.recipes for i in r.ingredients}

    @classmethod
    def from_csv(cls, path=RECIPES_CSV):
        return cls(load_recipes(path))

    def match(self, ingredients, top=10, sort="count"):
        """Return (best matches, the given ingredients that no recipe uses)."""
        if sort not in ("count", "share"):
            raise ValueError(f"sort must be 'count' or 'share', not {sort!r}")

        covered, unknown = {}, []       # covered: recipe name -> given foods
        for item in ingredients:
            have = normalize(item)
            hits = {need for need in self.vocabulary if ingredients_match(have, need)}
            for need in hits:
                covered.setdefault(need, set()).add(have)
            if not hits:
                unknown.append(item)

        matches = []
        for recipe in self.recipes:
            matched = tuple(i for i in recipe.ingredients if i in covered)
            if matched:
                missing = tuple(i for i in recipe.ingredients if i not in covered)
                foods = set().union(*(covered[i] for i in matched))
                # "onion, red onion" for a recipe with one onion is one use.
                used = min(len(foods), len(matched))
                matches.append(Match(recipe, matched, missing, used))

        def rank(m):
            count, share = m.used, m.share
            first = (count, share) if sort == "count" else (share, count)
            return (-first[0], -first[1], -m.recipe.rank_rating, m.recipe.name)

        return sorted(matches, key=rank)[:top], unknown


def main():
    ap = argparse.ArgumentParser(description="Rank recipes by the ingredients you have.")
    ap.add_argument("ingredients", help='comma-separated, e.g. "eggs, milk, flour"')
    ap.add_argument("--top", type=int, default=10, help="number of recipes to show")
    ap.add_argument("--sort", choices=["count", "share"], default="count",
                    help="count = most ingredients matched; share = most complete recipe")
    ap.add_argument("--recipes", type=Path, default=RECIPES_CSV, help="recipe CSV file (may be .gz)")
    args = ap.parse_args()

    items = [i.strip() for i in args.ingredients.split(",") if i.strip()]
    if not items:
        ap.error("list at least one ingredient")
    matches, unknown = RecipeMatcher.from_csv(args.recipes).match(items, args.top, args.sort)

    if unknown:
        print(f"Not used in any recipe (check the spelling): {', '.join(unknown)}\n")
    if not matches:
        print("No recipes matched.")
    for n, m in enumerate(matches, 1):
        rating = f", rated {m.recipe.rating:g}" if m.recipe.rating else ""
        minutes = f", {m.recipe.total_minutes:g} min" if m.recipe.total_minutes else ""
        print(f"{n}. {m.recipe.name}: uses {m.used} of your {len(items)}, covers "
              f"{len(m.matched)} of its {len(m.recipe.ingredients)} ingredients "
              f"({m.share:.0%}){rating}{minutes}")
        print(f"   have: {', '.join(m.matched)}")
        print(f"   need: {', '.join(m.missing) or 'nothing else'}")


if __name__ == "__main__":
    main()
