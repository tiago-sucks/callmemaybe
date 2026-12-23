"""Constrained decoding: the LLM may only pick tokens that are valid."""

import json
from typing import Any, Callable

import numpy as np
from llm_sdk import Small_LLM_Model
from pydantic import BaseModel

from src.models import FunctionCall, FunctionDefinition
from src.rules import get_finished, is_valid

# Safety limit, so that a value can never be generated forever
MAX_TOKENS = 100


class Decoder(BaseModel):
    """Turn a prompt into a function call.

    Attributes:
        llm: The Small_LLM_Model from llm_sdk.
        vocab_ids: IDs of the normal text tokens (no special tokens).
    """

    llm: Any
    vocab_ids: set[int]

    def next_token(
        self, context: list[int], generated: list[int],
        rule: Callable[[str], bool]
    ) -> int:
        """Return the best token that respects the rule."""
        logits = np.array(self.llm.get_logits_from_input_ids(
            context + generated))
        while True:
            best = int(np.argmax(logits))
            if best in self.vocab_ids:
                if rule(self.llm.decode(generated + [best])):
                    return best
            logits[best] = -np.inf  # forbidden: try the next best one

    def choose(self, text: str, options: list[str]) -> str:
        """Let the LLM continue text with exactly one of the options."""
        context = self.llm.encode(text)[0].tolist()
        generated: list[int] = []
        value = ""
        while value not in options:
            generated.append(self.next_token(
                context, generated,
                lambda t: any(option.startswith(t) for option in options)))
            value = self.llm.decode(generated)
        return value

    def write(self, text: str, kind: str) -> str:
        """Let the LLM continue text with a number, integer or string."""
        context = self.llm.encode(text)[0].tolist()
        generated: list[int] = []
        value: str = ""
        for _ in range(MAX_TOKENS):
            generated.append(self.next_token(
                context, generated, lambda t: is_valid(kind, t)))
            value = self.llm.decode(generated)
            finished = get_finished(kind, value)
            if finished is not None:
                return finished
        return value.rstrip("\\")  # too long: we stop here

    def get_value(self, text: str, kind: str) -> Any:
        """Generate one argument and convert it to its Python type."""
        if kind == "boolean":
            return self.choose(text, ["true", "false"]) == "true"
        if kind == "string":
            return json.loads('"' + self.write(text + '"', kind) + '"')
        if kind == "integer":
            return int(self.write(text, kind))
        return float(self.write(text, kind))

    def call(
        self, prompt: str, functions: list[FunctionDefinition]
    ) -> FunctionCall:
        """Choose a function and fill in its arguments for one prompt."""
        # 1. We write the start of the JSON, the LLM chooses the name.
        #    The closing quote marks where the name ends.
        text = build_intro(prompt, functions) + '{"name":"'
        names = [function.name + '"' for function in functions]
        choice = self.choose(text, names)
        function = functions[names.index(choice)]

        # 2. We write the keys, the LLM only writes the values.
        text += choice + ',"parameters":{'
        parameters = {}
        for key, parameter in function.parameters.items():
            text += f'"{key}":'
            parameters[key] = self.get_value(text, parameter.type)
            text += json.dumps(parameters[key], ensure_ascii=False) + ","

        return FunctionCall(
            prompt=prompt, name=function.name, parameters=parameters)


def build_intro(prompt: str, functions: list[FunctionDefinition]) -> str:
    """Build the text shown to the LLM before the JSON."""
    text = "Available functions:\n"
    for function in functions:
        arguments = ", ".join(function.parameters)
        text += f"- {function.name}({arguments}): {function.description}\n"
    text += "\nCall the right function for the request, in JSON.\n"
    text += f"Request: {prompt}\nFunction call: "
    return text


def load_decoder() -> Decoder:
    """Load the LLM and its vocabulary."""
    # On a GPU the SDK needs an extra package (accelerate), so we use the CPU
    llm = Small_LLM_Model(device="cpu")
    with open(llm.get_path_to_vocab_file(), encoding="utf-8") as file:
        vocab = json.load(file)
    return Decoder(llm=llm, vocab_ids=set(vocab.values()))
