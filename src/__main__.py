"""Entry point: uv run python -m src."""

import argparse
import sys

from src.decoder import load_decoder
from src.files import load_functions, load_prompts, save_calls


def parse_arguments() -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(prog="python -m src")
    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        default="data/output/function_calls.json")
    return parser.parse_args()


def main() -> int:
    """Run the program and return its exit code."""
    args = parse_arguments()

    path = args.functions_definition
    try:
        functions = load_functions(path)
        path = args.input
        prompts = load_prompts(path)
    except (OSError, ValueError, RecursionError) as error:
        print(f"Error: cannot load '{path}': {error}", file=sys.stderr)
        return 1

    try:
        decoder = load_decoder()
    except Exception as error:
        print(f"Error: cannot load the LLM: {error}", file=sys.stderr)
        return 1

    calls = []
    for number, item in enumerate(prompts, start=1):
        print(f"[{number}/{len(prompts)}] {item.prompt!r}")
        try:
            call = decoder.call(item.prompt, functions)
        except Exception as error:
            print(f"Error: prompt skipped: {error}", file=sys.stderr)
            continue
        print(f"    -> {call.name} {call.parameters}")
        calls.append(call)

    try:
        save_calls(args.output, calls)
    except OSError as error:
        print(f"Error: cannot write output: {error}", file=sys.stderr)
        return 1
    print(f"{len(calls)} result(s) saved in {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
