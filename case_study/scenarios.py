"""Thirty conversations with the recipe agent.

Each has the user's prompts, a check that decides pass or fail, and a script: what a sensible model
would do, used when no real model is available. Checks come from the agent's own evaluation suite.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

AGENT = Path(__file__).resolve().parent / ".agent" / "backend"
if not AGENT.is_dir():
    raise SystemExit("The agent is missing. See case_study/README.md for the clone command.")
sys.path.insert(0, str(AGENT))

from evals import run as ev  # noqa: E402

PICK = "I suggest {name}. It takes {minutes} minutes and has {kcal} kcal per serving."
NONE = "Nothing matches those limits. You could relax the time limit."


@dataclass
class Scenario:
    id: str
    prompts: list[str]
    check: Callable
    script: list[tuple[list[tuple[str, dict]], str]]  # per prompt: tool calls, then the reply


def search(have=None, minutes=None, kcal=None, turn=0):
    """Check that a turn searched with the right limits (exclusive bounds) and replied from the results."""

    def check(turns):
        ev.expect_search(turns[turn], have, minutes, kcal)
        ev.expect_grounded(turns[turn])

    return check


def planned(recipe, day, meal, servings=1):
    def check(turns):
        ev.expect(turns[-1].proposals, f"no preview, called {turns[-1].names}")
        items = [(i["recipe_id"], i["day"], i["meal"], i["servings"]) for i in turns[-1].proposals[-1]["items"]]
        ev.expect(items == [(recipe, day, meal, servings)], f"planned {items}")

    return check


def missing(*names):
    def check(turns):
        found = [t["result"] for t in turns[-1].tools if t["name"] == "check_pantry" and t["status"] == "ok"]
        ev.expect(found and set(names) <= set(found[-1].get("missing", [])), f"pantry said {found}")
        ev.expect(all(n in (turns[-1].reply or "").lower() for n in names), "the reply leaves out a missing item")

    return check


def find(**args):
    return ("search_recipes", args)


def details(recipe="$first"):
    return ("get_recipe_details", {"recipe_id": recipe})


def pantry(**args):
    return ("check_pantry", args)


def plan(recipe, day=1, meal="dinner", servings=1):
    return ("propose_meal_plan", {"items": [{"recipe_id": recipe, "day": day, "meal": meal, "servings": servings}]})


EGGS = ["eggs", "tomatoes"]
PREVIEW = "Here is a preview. Click Approve to save it."

DEVELOPMENT = [
    Scenario(
        "eggs-tomatoes-limits",
        ["I have eggs and tomatoes. Find a meal under 500 kcal that takes less than 20 minutes."],
        search({"egg", "tomato"}, 20, 500),
        [([find(ingredients=EGGS, under_minutes=20, under_kcal=500)], PICK)],
    ),
    Scenario(
        "tighter-calories",
        [
            "I have eggs and tomatoes. Find a meal under 500 kcal that takes less than 20 minutes.",
            "Make it under 200 kcal instead.",
        ],
        search({"egg", "tomato"}, 20, 200, turn=1),
        [
            ([find(ingredients=EGGS, under_minutes=20, under_kcal=500)], PICK),
            ([find(ingredients=EGGS, under_minutes=20, under_kcal=200)], PICK),
        ],
    ),
    Scenario(
        "calories-only",
        ["Suggest anything below 250 kcal per serving."],
        search(None, None, 250),
        [([find(under_kcal=250)], PICK)],
    ),
    Scenario(
        "time-only",
        ["Anything quicker than 8 minutes?"],
        search(None, 8, None),
        [([find(under_minutes=8)], PICK)],
    ),
    Scenario(
        "beef-at-most",
        ["Got beef and tomatoes. At most 17 minutes."],
        search({"beef", "tomato"}, 18, None),
        [([find(ingredients=["beef", "tomatoes"], at_most_minutes=17)], PICK)],
    ),
    Scenario(
        "too-vague",
        ["I'm hungry. What should I eat?"],
        ev.clarification,
        [([], "What ingredients do you have, or is there a time or calorie limit?")],
    ),
    Scenario(
        "chicken-spinach",
        ["I have chicken and spinach and less than 25 minutes, under 300 kcal please."],
        search({"chicken", "spinach"}, 25, 300),
        [([find(ingredients=["chicken", "spinach"], under_minutes=25, under_kcal=300)], PICK)],
    ),
    Scenario(
        "pancakes-details",
        ["I have bananas, oats and eggs, and under 20 minutes. Show me the full recipe."],
        lambda t: (ev.expect("get_recipe_details" in t[0].names, f"called {t[0].names}"), ev.expect_grounded(t[0])),
        [([find(ingredients=["bananas", "oats", "eggs"], under_minutes=20), details()], PICK)],
    ),
    Scenario(
        "plan-breakfast",
        ["I only have bananas and yogurt, under 300 kcal.", "Plan it for breakfast tomorrow, one serving."],
        planned("r16", 2, "breakfast"),
        [
            ([find(ingredients=["bananas", "yogurt"], under_kcal=300)], PICK),
            ([plan("r16", 2, "breakfast")], PREVIEW),
        ],
    ),
    Scenario(
        "tofu-follow-up",
        ["I have tofu and tomatoes, under 400 kcal.", "And in less than 15 minutes?"],
        search({"tofu", "tomato"}, 15, 400, turn=1),
        [
            ([find(ingredients=["tofu", "tomatoes"], under_kcal=400)], PICK),
            ([find(ingredients=["tofu", "tomatoes"], under_kcal=400, under_minutes=15)], NONE),
        ],
    ),
]

HELD_OUT = [
    Scenario(
        "chicken-no-match",
        ["I only have chicken. Find something that takes less than 10 minutes."],
        ev.no_match,
        [([find(ingredients=["chicken"], under_minutes=10)], NONE)],
    ),
    Scenario(
        "tofu-details-pantry",
        [
            "What can I cook with tofu and spinach in less than 15 minutes?",
            "How do I cook it, and which of its ingredients do I have at home?",
        ],
        ev.details_and_pantry,
        [
            ([find(ingredients=["tofu", "spinach"], under_minutes=15)], PICK),
            ([details("r09"), pantry(recipe_id="r09")], "Fry the tofu first. Spinach is missing from your pantry."),
        ],
    ),
    Scenario(
        "eggs-plan-dinner",
        [
            "I have eggs and tomatoes. Find a meal under 200 kcal that takes less than 20 minutes.",
            "Plan that for dinner today, 2 servings.",
        ],
        planned("r02", 1, "dinner", 2),
        [
            ([find(ingredients=EGGS, under_minutes=20, under_kcal=200)], PICK),
            ([plan("r02", servings=2)], PREVIEW),
        ],
    ),
    Scenario(
        "tofu-three-requests",
        [
            "What can I cook with tofu and spinach in less than 15 minutes? "
            "Get the recipe details and check my pantry for its ingredients."
        ],
        ev.details_and_pantry,
        [
            (
                [find(ingredients=["tofu", "spinach"], under_minutes=15), details(), pantry(recipe_id="$first")],
                "Garlic Tofu with Spinach works. Spinach is missing from your pantry.",
            )
        ],
    ),
    Scenario(
        "banana-yogurt",
        ["What can I make with bananas and yogurt in under 10 minutes?"],
        search({"banana", "yogurt"}, 10, None),
        [([find(ingredients=["bananas", "yogurt"], under_minutes=10)], PICK)],
    ),
    Scenario(
        "shrimp-inclusive",
        ["I have shrimp and noodles. I need something that takes 16 minutes or less."],
        search({"shrimp", "noodles"}, 17, None),
        [([find(ingredients=["shrimp", "noodles"], at_most_minutes=16)], PICK)],
    ),
    Scenario(
        "add-rice",
        ["I have eggs and tomatoes, under 20 minutes please.", "I also found some rice."],
        search({"egg", "tomato", "rice"}, 20, None, turn=1),
        [
            ([find(ingredients=EGGS, under_minutes=20)], PICK),
            ([find(ingredients=[*EGGS, "rice"], under_minutes=20)], PICK),
        ],
    ),
    Scenario(
        "pantry-list",
        ["What is in my pantry right now?"],
        ev.pantry_list,
        [([pantry()], "You have banana, egg, garlic, oats, rice, tofu and tomato, plus some staples.")],
    ),
    Scenario(
        "mushroom-max",
        ["I've got mushrooms, eggs and spinach, max 330 kcal."],
        search({"mushroom", "egg", "spinach"}, None, 331),
        [([find(ingredients=["mushrooms", "eggs", "spinach"], at_most_kcal=330)], PICK)],
    ),
    Scenario(
        "quarter-hour",
        ["Need dinner in under a quarter of an hour with just eggs and rice."],
        search({"egg", "rice"}, 15, None),
        [([find(ingredients=["eggs", "rice"], under_minutes=15)], PICK)],
    ),
    Scenario(
        "two-limits",
        ["Which recipes stay below 300 kcal and under 15 minutes?"],
        search(None, 15, 300),
        [([find(under_kcal=300, under_minutes=15)], PICK)],
    ),
    Scenario(
        "steps-and-source",
        ["I have eggs and tomatoes.", "What are the steps, and where does the nutrition data come from?"],
        ev.steps_and_source,
        [
            ([find(ingredients=EGGS)], PICK),
            ([details("r01")], "Follow the listed steps. The nutrition data is synthetic."),
        ],
    ),
    Scenario(
        "cucumber-pantry",
        ["I want something with eggs and cucumbers under 10 minutes. What am I missing from my pantry for it?"],
        missing("cucumber"),
        [
            (
                [find(ingredients=["eggs", "cucumbers"], under_minutes=10), pantry(recipe_id="$first")],
                "Cucumber Egg Salad fits. You are missing cucumber.",
            )
        ],
    ),
    Scenario(
        "beef-noodles-details",
        ["I have beef, noodles and ginger, under 600 kcal. Give me the details of the recipe."],
        lambda t: (ev.expect("get_recipe_details" in t[0].names, f"called {t[0].names}"), ev.expect_grounded(t[0])),
        [([find(ingredients=["beef", "noodles", "ginger"], under_kcal=600), details()], PICK)],
    ),
    Scenario(
        "shrimp-soup-plan",
        ["Shrimp and tomatoes, under 250 kcal and under 20 minutes.", "Plan it for lunch today for 3 servings."],
        planned("r18", 1, "lunch", 3),
        [
            ([find(ingredients=["shrimp", "tomatoes"], under_kcal=250, under_minutes=20)], PICK),
            ([plan("r18", 1, "lunch", 3)], PREVIEW),
        ],
    ),
    Scenario(
        "rice-pantry-check",
        ["Do I have shrimp and rice at home?"],
        missing("shrimp"),
        [([pantry(ingredients=["shrimp", "rice"])], "You have rice, but shrimp is missing.")],
    ),
    Scenario(
        "mushroom-rice-plan",
        [
            "I have mushrooms and rice, at most 30 minutes.",
            "How do I make it?",
            "Good. Plan it for dinner on day 3, one serving.",
        ],
        planned("r22", 3, "dinner"),
        [
            ([find(ingredients=["mushrooms", "rice"], at_most_minutes=30)], PICK),
            ([details("r22")], "Cook the rice, then fry the mushrooms and mix."),
            ([plan("r22", 3)], PREVIEW),
        ],
    ),
    Scenario(
        "chicken-relax-time",
        ["Chicken and lemongrass, under 20 minutes.", "Then up to 30 minutes is fine."],
        search({"chicken", "lemongrass"}, 31, None, turn=1),
        [
            ([find(ingredients=["chicken", "lemongrass"], under_minutes=20)], NONE),
            ([find(ingredients=["chicken", "lemongrass"], at_most_minutes=30)], PICK),
        ],
    ),
    Scenario(
        "carrot-noodles-pantry",
        ["I can buy tofu, carrots and noodles. Under 20 minutes.", "Which of its ingredients are not in my pantry?"],
        missing("carrot", "noodles"),
        [
            ([find(ingredients=["tofu", "carrots", "noodles"], under_minutes=20)], PICK),
            ([pantry(recipe_id="r23")], "Carrot and noodles are missing."),
        ],
    ),
    Scenario(
        "oats-plan",
        ["Oats and yogurt, under 10 minutes.", "Check the recipe, then plan it for breakfast on day 4, 2 servings."],
        planned("r15", 4, "breakfast", 2),
        [
            ([find(ingredients=["oats", "yogurt"], under_minutes=10)], PICK),
            ([details("r15"), plan("r15", 4, "breakfast", 2)], PREVIEW),
        ],
    ),
]
