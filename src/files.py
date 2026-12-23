"""Read the input files and write the output file."""

import json
from pathlib import Path

from pydantic import TypeAdapter

from src.models import FunctionCall, FunctionDefinition, PromptItem


def load_functions(path: str) -> list[FunctionDefinition]:
    """Read and validate the function definitions.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the content is not valid.
    """
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    functions = TypeAdapter(list[FunctionDefinition]).validate_python(data)
    if not functions:
        raise ValueError("no function is defined")
    return functions


def load_prompts(path: str) -> list[PromptItem]:
    """Read and validate the prompts.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the content is not valid.
    """
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    return TypeAdapter(list[PromptItem]).validate_python(data)


def save_calls(path: str, calls: list[FunctionCall]) -> None:
    """Write the results as JSON, creating the directory if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump([call.model_dump() for call in calls], file, indent=2)
        file.write("\n")
