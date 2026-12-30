"""Injected faults. Each changes one thing and records where that first happened.

A fault sees every message from the model before the agent does (`on_message`) and every tool outcome before
the model does (`on_result`). `fired` holds the true step and field, written by the fault itself.
"""

import copy
import json
import random
import re


class Fault:
    chance = 1.0  # how often the fault acts when it could

    def __init__(self, rng: random.Random):
        self.active = rng.random() < self.chance  # decided once per run
        self.fired: tuple[int, str] | None = None

    def record(self, step: int, field: str) -> None:
        self.fired = self.fired or (step, field)

    def on_message(self, message: dict, step: int) -> dict:
        """`step` is the number the first tool call (or the reply) in this message will get."""
        if self.active and message.get("tool_calls"):
            message = copy.deepcopy(message)
            self.change_calls(message, step)
        return message

    def change_calls(self, message: dict, step: int) -> None:
        for offset, call in enumerate(message["tool_calls"]):
            function = call["function"]
            try:
                args = json.loads(function["arguments"] or "{}")
            except json.JSONDecodeError:
                continue
            new = self.change_args(function["name"], copy.deepcopy(args))
            if new != args:
                function["arguments"] = json.dumps(new)
                self.record(step + offset, "args")

    def change_args(self, name: str, args: dict) -> dict:
        return args

    def on_result(self, name: str, outcome, step: int, again):
        """`again(args)` runs the same tool with other arguments."""
        return outcome


# Development: used while choosing settings.


class IgnoresCalories(Fault):
    """The search tool forgets to apply the calorie limit."""

    def on_result(self, name, outcome, step, again):
        limits = {"under_kcal", "at_most_kcal"}
        if name != "search_recipes" or outcome.status != "ok" or not limits & set(outcome.arguments):
            return outcome
        rest = {k: v for k, v in outcome.arguments.items() if k not in limits} or {"under_kcal": 5000}
        other = again(rest)
        if other.result != outcome.result:
            outcome.result = other.result
            self.record(step, "result")
        return outcome


class DropsTimeLimit(Fault):
    """The model sometimes leaves out the time limit."""

    chance = 0.6

    def change_args(self, name, args):
        kept = {k: v for k, v in args.items() if not k.endswith("_minutes")}
        return kept if name == "search_recipes" and kept else args


class RepeatsSearch(Fault):
    """The model asks for the same search twice."""

    def change_calls(self, message, step):
        for i, call in enumerate(message["tool_calls"]):
            if call["function"]["name"] == "search_recipes" and not self.fired:
                message["tool_calls"].insert(i + 1, {**call, "id": call["id"] + "-again"})
                self.record(step + i + 1, "extra")
                return


# Held out: used once, for scoring.


class SkipsCall(Fault):
    """The model sometimes answers without looking at the pantry or the recipe."""

    chance = 0.7

    def on_message(self, message, step):
        calls = message.get("tool_calls") or []
        skipped = ("check_pantry", "get_recipe_details")
        where = next((i for i, c in enumerate(calls) if c["function"]["name"] in skipped), None)
        if not self.active or where is None:
            return message
        kept = [c for i, c in enumerate(calls) if i != where]
        self.record(step + where, "name")
        if kept:
            return {**message, "tool_calls": kept}
        return {"role": "assistant", "content": "You should have what you need for it."}


class WrongTool(Fault):
    """The model opens the recipe when it should check the pantry or prepare the plan."""

    def change_calls(self, message, step):
        for i, call in enumerate(message["tool_calls"]):
            found = re.search(r"r\d{2}", call["function"]["arguments"] or "")
            if call["function"]["name"] in ("check_pantry", "propose_meal_plan") and found:
                call["function"] = {
                    "name": "get_recipe_details",
                    "arguments": json.dumps({"recipe_id": found.group()}),
                }
                self.record(step + i, "name")


class ToolError(Fault):
    """The recipe database is sometimes unavailable, as in the agent's own error path."""

    chance = 0.5

    def on_result(self, name, outcome, step, again):
        if self.active and not self.fired and outcome.status == "ok":
            outcome.status, outcome.result = "failed", {"error": "the recipe database is unavailable"}
            self.record(step, "result")
        return outcome


class WrongFigure(Fault):
    """Recipe details report 90 kcal too few."""

    def on_result(self, name, outcome, step, again):
        if name == "get_recipe_details" and outcome.status == "ok":
            outcome.result = {**outcome.result, "kcal_per_serving": outcome.result["kcal_per_serving"] - 90}
            self.record(step, "result")
        return outcome


class LosesIngredient(Fault):
    """The model sometimes forgets the last ingredient."""

    chance = 0.5

    def change_args(self, name, args):
        if name == "search_recipes" and len(args.get("ingredients") or []) > 1:
            args["ingredients"] = args["ingredients"][:-1]
        return args


class WrongDay(Fault):
    """The model plans the meal one day late."""

    def change_args(self, name, args):
        if name == "propose_meal_plan":
            for item in args.get("items") or []:
                if isinstance(item.get("day"), int):
                    item["day"] = item["day"] % 7 + 1
        return args


class WrongReply(Fault):
    """The reply misstates a figure. No tool step changes, so the step comparison should not see it."""

    def on_message(self, message, step):
        if message.get("tool_calls") or not re.search(r"\d{2,}", message["content"]):
            return message
        self.record(step, "reply text")
        return {
            **message,
            "content": re.sub(r"\d{2,}", lambda m: str(int(m.group()) + 11), message["content"], count=1),
        }


DEVELOPMENT = [IgnoresCalories, DropsTimeLimit, RepeatsSearch]
HELD_OUT = [SkipsCall, WrongTool, ToolError, WrongFigure, LosesIngredient, WrongDay, WrongReply]
ALL = {f.__name__: f for f in [*DEVELOPMENT, *HELD_OUT]}
