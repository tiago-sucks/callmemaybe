"""Pydantic classes describing the input and output data."""

from typing import Any, Literal

from pydantic import BaseModel


class Parameter(BaseModel):
    """One argument of a function."""

    type: Literal["number", "integer", "string", "boolean"]


class FunctionDefinition(BaseModel):
    """One function the LLM is allowed to choose."""

    name: str
    description: str = ""
    parameters: dict[str, Parameter] = {}


class PromptItem(BaseModel):
    """One request written in natural language."""

    prompt: str


class FunctionCall(BaseModel):
    """One result: the chosen function and its arguments."""

    prompt: str
    name: str
    parameters: dict[str, Any]
