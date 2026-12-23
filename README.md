*This project has been created as part of the 42 curriculum by tsimao-g.*

# call me maybe

## Description

This program translates a request in natural language into a function call.
For "What is the sum of 2 and 3?" it does not answer 5, it answers:

```json
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

It uses a very small model (Qwen3-0.6B). Such a model often writes broken JSON,
so we use **constrained decoding** to make the structure always correct.

## Instructions

You need [uv](https://docs.astral.sh/uv/). The model is downloaded on the first run.

```
make install      # install the dependencies (uv sync)
make run          # run with the default files
make debug        # run with pdb
make lint         # flake8 and mypy
make clean        # remove the caches
```

### On a 42 computer

The packages and the model take several GB, which can fill your home folder.
To store them in sgoinfre, run this **before** `make install`, in the same
terminal (change the first path if your campus uses another one):

```
export SGOINFRE="/sgoinfre/$USER"
export UV_CACHE_DIR="$SGOINFRE/uv/cache"
export UV_PYTHON_INSTALL_DIR="$SGOINFRE/uv/python"
export UV_PROJECT_ENVIRONMENT="$SGOINFRE/call-me-maybe-venv"
export HF_HOME="$SGOINFRE/huggingface"
```

The exports only last until the terminal is closed. Run them again in each new
terminal before using the program.

## Example usage

```
uv run python -m src

uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

## Algorithm explanation

An LLM reads tokens (pieces of text) and gives a score, called a *logit*, to
every token that could come next. For each token we generate:

1. Ask the LLM for the logits.
2. Take the token with the highest logit.
3. Check whether the text of the value, plus this token, respects the rule.
4. If not, set its logit to minus infinity and go back to step 2.

The result is the same as masking every invalid token first, but we only check
the tokens we need instead of the whole vocabulary (about 150,000 tokens).

The LLM does not write the whole JSON. The braces, keys and commas are always
known, so the program writes them. The LLM only writes the values:

| Value | Rule |
|---|---|
| function name | must be the beginning of an existing name |
| number, integer | must look like a number, ends at `,` or `}` |
| string | must be legal JSON characters, ends at the closing `"` |
| boolean | must be the beginning of `true` or `false` |

## Design decisions

- **The program writes the fixed JSON.** It is always valid, and each token we
  write ourselves saves one slow call to the LLM.
- **Regular expressions for the rules.** They are short and all in one
  file (`src/rules.py`).
- **The vocabulary file** gives the list of normal tokens. Special tokens
  such as `<|im_end|>` are not in it, so they are refused.
- **One token can hold several characters**, such as `",`. So we accept any text
  after the end of a value, and then remove it.
- **`\b` and `\f` are refused in strings.** JSON reads `\b` as "backspace", but
  in a regex the model means "word boundary", so it has to write `\\b`.
- **CPU only.** On an NVIDIA GPU the SDK needs the `accelerate` package, which
  it does not install. The CPU works everywhere.

## Performance analysis

Measured on a laptop, on CPU:

| Test | Correct | Time |
|---|---|---|
| provided prompts | 11/11 | about 1 min 30 |
| moulinette, private set | 10/11 | about 1 min 49 |

The JSON is valid by construction. Accuracy depends on the model.

Known limits:

- The LLM always has to choose a function, even if none matches the request.
- Two functions with similar names can be confused.
- A value is cut after 100 tokens, so one prompt cannot block the program.

## Challenges faced

- **Negative numbers lost their sign and regexes were bad.** The JSON was
  written with spaces (`"a": `). The tokenizer normally joins a space with the
  next word, so ending on a space confused the model. Compact JSON (`"a":`)
  fixed it.
- **Endless strings.** The model sometimes repeated the same characters
  forever. A token limit stops it.
- **Skipped prompts.** Refusing a value that is too long would remove a result
  from the file, so the value is cut instead.

## Testing strategy

- Runs on the provided prompts, and on harder ones: empty prompt, empty string,
  negative and very large numbers, accents, quotes, booleans, no parameters.
- Runs with missing files, broken JSON, wrong structure and unknown types.
- The moulinette.

## Resources

- [Qwen3-0.6B model page](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Hugging Face course: tokenizers](https://huggingface.co/learn/llm-course/chapter6/1)
- [Efficient Guided Generation for LLMs (Outlines paper)](https://arxiv.org/abs/2307.09702)
- [JSON specification](https://www.json.org/json-en.html)

**How AI was used:** Claude Code wrote the code and this README, and
explained the logic to the author, who studied it before the evaluation.
