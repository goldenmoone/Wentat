import json
from pathlib import Path
import re
from typing import Any
from ollama import chat


R_TOOL_NAME = "execute_rscript"
R_CODE_SEPARATOR = "\n##############\n"
MEM_MODEL = "gemma4:31b-cloud"


def _value(item: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a dictionary or an SDK response object."""
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def extract_r_code(messages: list[Any]) -> str:
    """Extract all R code passed to ``execute_rscript`` tool calls.

    ``messages`` may contain live SDK message objects and/or persisted message
    dictionaries. Scripts are returned in call order and separated by an R
    comment divider.
    """
    scripts: list[str] = []

    for message in messages:
        if _value(message, "role") != "assistant":
            continue

        for tool_call in _value(message, "tool_calls", []) or []:
            function = _value(tool_call, "function")
            if function is None or _value(function, "name") != R_TOOL_NAME:
                continue

            arguments = _value(function, "arguments", {})
            if not isinstance(arguments, dict):
                continue
            
            code = arguments.get("code")
            if isinstance(code, str) and code.strip():
                scripts.append(code)

    return R_CODE_SEPARATOR.join(scripts)


def extract_json_result(text: str) -> list[dict[str, Any]]:
    match = re.search(
        r"```json\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if match:
        json_text = match.group(1).strip()
    else:
        json_text = text.strip()

    try:
        result = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "The LLM response did not contain valid JSON."
        ) from exc

    if not isinstance(result, list):
        raise ValueError("Expected a JSON array of function records.")

    required_fields = {
        "function_name",
        "function_code",
        "function_description",
    }

    for index, function in enumerate(result):
        if not isinstance(function, dict):
            raise ValueError(
                f"Function record {index} must be a JSON object."
            )

        missing_fields = required_fields - function.keys()
        if missing_fields:
            raise ValueError(
                f"Function record {index} is missing fields: "
                f"{sorted(missing_fields)}"
            )

    return result


def save_r_code(functions_json: list[dict[str, Any]], directory: str | Path) -> list[Path]:
    """Save each function in a JSON array as ``<function_name>.R``.

    Each record must contain ``function_name``, ``function_description``, and
    ``function_code`` string fields.
    """
    if not isinstance(functions_json, list):
        raise ValueError("functions_json must be a list of function objects")

    output_dir = Path(directory).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for index, function in enumerate(functions_json):
        if not isinstance(function, dict):
            raise ValueError(f"Function record {index} must be a JSON object")

        function_name = function.get("function_name")
        description = function.get("function_description")
        code = function.get("function_code")
        if not all(isinstance(value, str) and value.strip() for value in (function_name, description, code)):
            raise ValueError(
                f"Function record {index} must contain non-empty string fields: "
                "function_name, function_description, and function_code"
            )
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", function_name):
            raise ValueError(f"Invalid function_name for a script filename: {function_name!r}")

        commented_description = "\n".join(
            f"# {line}" if line else "#" for line in description.splitlines()
        )
        script_content = f"# Description:\n{commented_description}\n\n{code.rstrip()}\n"
        script_path = output_dir / f"{function_name}.R"
        script_path.write_text(script_content, encoding="utf-8")
        saved_paths.append(script_path)

    return saved_paths


def get_helper_code(
    code_memory: str,
    model: str = MEM_MODEL,
) -> str:
    helper_messages = [
        {
            "role": "system",
            "content": f"""You are a statistical programming expert, will be asked to write reusable helper/utility function for R code scripts to improve productivity.
                        The rules are: 1. it can be reused at least twice; 2. number of functions is limited to 5, while maximizing repeated chunks reduction."""
        },
        {"role": "user", "content": f"""Here is the R code script for you to summarize helper/utility functions:
                                     {code_memory}
                                    Please orgainze each function in a JSON format with fields function_name, function_code, function_description."""}
    ]
    response = chat(
        model=model,
        messages=helper_messages,
        options={"temperature": 0.2},
        think="medium",
    )
    
    return response.message.content


if __name__ == "__main__":
    file_path = Path("/Users/xinyuechang/Wentat/sessions/Robinhood-4abc6b391b2a/messages.json")
    messages = json.loads(file_path.read_text(encoding="utf-8"))
    code_mem = extract_r_code(messages)
    helper_resp = get_helper_code(code_mem)
    function_res = extract_json_result(helper_resp)
    save_r_code(function_res, "/Users/xinyuechang/Wentat/sessions/Robinhood-4abc6b391b2a/")

