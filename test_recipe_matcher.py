"""Checks for recipe_matcher.py. Run: python -m unittest test_recipe_matcher"""
import json
import unittest

from recipe_matcher import (RECIPE_ALIASES, ROOT, Recipe, RecipeMatcher,
                            ingredients_match, names_from_classifier, normalize,
                            recipe_ingredients)


def covers(have, need):
    return ingredients_match(normalize(have), normalize(need, RECIPE_ALIASES))


class ComparingTests(unittest.TestCase):
    def test_normalize(self):
        for raw, clean in {"2 ripe Tomatoes, diced": "tomato", "Eggs": "egg",
                           "bay leaves": "bay", "half-and-half": "half and half",
                           "strawberries": "strawberry", "asparagus": "asparagus",
                           "butter at room temperature": "butter", "  ": ""}.items():
            self.assertEqual(normalize(raw), clean, raw)

    def test_should_match(self):
        for have, need in [("cheese", "cheddar cheese"), ("red onion", "onion"),
                           ("chicken", "boneless chicken breast halves"),
                           ("chicken breast", "whole chicken"),
                           ("peanut butter", "creamy peanut butter"),
                           ("lemon", "lemon juice"), ("eggs", "egg whites"),
                           ("pepper", "black pepper"), ("bell pepper", "green bell pepper"),
                           ("red pepper", "red bell pepper"),
                           ("mozzarella", "mozzarella cheese"), ("pasta", "spaghetti"),
                           ("powdered sugar", "confectioners' sugar")]:
            self.assertTrue(covers(have, need), f"{have} / {need}")

    def test_should_not_match(self):
        for have, need in [("butter", "peanut butter"), ("milk", "coconut milk"),
                           ("coconut milk", "milk"), ("potato", "sweet potato"),
                           ("apple", "apple juice"), ("apple", "pineapple"),
                           ("chicken", "chicken broth"), ("egg", "egg noodles"),
                           ("chicken breast", "chicken wings"),
                           ("lemon juice", "lemon"), ("garlic", "garlic powder"),
                           ("bell pepper", "black pepper"), ("pepper", "bell pepper"),
                           ("red pepper", "red pepper"), ("", "salt"),
                           ("sugar", "confectioners' sugar"), ("beef", "corned beef brisket"),
                           ("soy sauce", "hot sauce"), ("soy sauce", "sauce")]:
            self.assertFalse(covers(have, need), f"{have} / {need}")

    def test_recovers_name_lost_at_comma(self):
        row = {"ingredients": "salt | skinless",
               "ingredients_raw": "1 pinch salt | 2 skinless, boneless chicken breasts - cubed"}
        self.assertEqual(recipe_ingredients(row), ("salt", "chicken breast"))


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.matcher = RecipeMatcher([
            Recipe("Stew", ("beef", "carrot", "onion", "potato", "salt", "thyme")),
            Recipe("Fried potato", ("potato", "onion"), rating=4.0),
            Recipe("Roast roots", ("carrot", "potato"), rating=4.5),
            Recipe("Toast", ("bread",)),
        ])

    def names(self, **options):
        matches, _ = self.matcher.match(["potatoes", "onion", "carrots"], **options)
        return [m.recipe.name for m in matches]

    def test_count_share_and_top(self):
        self.assertEqual(self.names(), ["Stew", "Roast roots", "Fried potato"])
        self.assertEqual(self.names(sort="share"), ["Roast roots", "Fried potato", "Stew"])
        self.assertEqual(self.names(top=1), ["Stew"])

    def test_reports_matched_missing_and_unknown(self):
        matches, unknown = self.matcher.match(["bread", "potatoe chipz"])
        self.assertEqual(matches[0].matched, ("bread",))
        self.assertEqual(matches[0].missing, ())
        self.assertEqual(unknown, ["potatoe chipz"])

    def test_duplicates_do_not_inflate_count(self):
        matches, _ = self.matcher.match(["onion", "onions", "red onion"])
        self.assertEqual(len(matches[0].matched), 1)


class ProjectDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = RecipeMatcher.from_csv()

    def test_finds_recipe_from_its_own_ingredients(self):
        for recipe in self.matcher.recipes[::400]:
            matches, _ = self.matcher.match(recipe.ingredients, sort="share", top=None)
            own = next(m for m in matches if m.recipe is recipe)
            self.assertEqual(own.missing, (), recipe.name)

    def test_classifier_names(self):
        classes = json.loads((ROOT / "model_outputs/class_names.json").read_text())
        names = names_from_classifier(classes)
        self.assertEqual(names[classes.index("Pepper")], "bell pepper")
        _, unknown = self.matcher.match(names)
        # These foods really are absent from the recipes.
        self.assertEqual(set(unknown), {"oat yogurt", "oat milk", "soy yogurt", "melon",
                                       "passion fruit"})


if __name__ == "__main__":
    unittest.main()
