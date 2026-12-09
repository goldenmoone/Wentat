from pathlib import Path
import logging
import subprocess
from typing import Any, Callable
import json
import time

from ollama import chat
from utils import load_saved_schema, find_generated_files


logger = logging.getLogger(__name__)

CHAT_MODEL = "gemma4:31b-cloud"
REVIEW_MODEL = "gpt-oss:20b-cloud"

def get_system_prompt(work_dir: Path) -> str:
    system_prompt = f"""You are a helpful data analyst. The user will add datasets and ask questions about them. Analyze the provided datasets carefully and give concise answers.
    
    Ask 1-2 clarifying questions when necessary, such as when multiple variables match the question or an apparent outlier needs taken care of.

    When the user's question mentions or requests a known dataset but its data schema is not provided, call the load_saved_schema tool before answering or writing analysis code.
    
    If an answer needs calculation, call the execute_rscript tool with executable R code. The code MUST:
    - Read data only from file locations supplied in this conversation.
    - Save produced plots as PNG files under {work_dir / "charts"}.
    - Save intermediate or processed datasets as CSV files under {work_dir / "datasets"}.
    - Print all final numerical results.
    """

    return system_prompt

def get_data_prompt(
        data_name: str, 
        data_path: Path) -> str:
    data_prompt = (
                f"A dataset referred as '{data_name}' was added.\n"
                f"- Location: {data_path}\n"
                # f"- Data schema: {json.dumps(data_schema, indent=2, default=str)}\n"
            )

    return data_prompt

RSCRIPT_TOOL = {
    "type": "function",
    "function": {
        "name": "execute_rscript",
        "description": (
            "Execute R code and return its output. Use this whenever calculations "
            "are needed to answer a data question."
        ),
        "parameters": {
            "type": "object",
            "required": ["code"],
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "A complete executable R script that prints all important results."
                    ),
                }
            },
            "additionalProperties": False,
        },
    },
}

SCHEMA_TOOL = {
    "type": "function",
    "function": {
        "name": "load_saved_schema",
        "description": (
            "Load the saved schema for a dataset whose scehma is not available in conversation"
            "Use it to obtain column names, data types, date formats, and categorical values for generating solution."
        ),
        "parameters": {
            "type": "object",
            "required": ["data_name"],
            "properties": {
                "data_name": {
                    "type": "string",
                    "description": "The dataset name exactly as referred or mentioned in the question.",
                }
            },
            "additionalProperties": False,
        },
    },
}


def execute_rscript(
    code: str,
    work_dir: str | Path,
    keep_script: bool = False,
) -> tuple[str, bool, list[Path], list[Path]]:
    work_dir = Path(work_dir).expanduser().resolve()
    script_path = work_dir / "generated_script.R"

    try:
        script_path.write_text(code, encoding="utf-8")
        started_at = time.time()
        process = subprocess.run(
            ["Rscript", "--vanilla", str(script_path)],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=60,
        )

        result = f"Exit code: {process.returncode}\n"
        charts_dir = work_dir / "charts"
        datasets_dir = work_dir / "datasets"
        images = find_generated_files(charts_dir, started_at)
        datasets = find_generated_files(datasets_dir, started_at)
        sections = []
        if process.stdout:
             sections.append(f"Output:\n{process.stdout}")
        if images:
             sections.append(f"Plots generated: \n{images}")
        if datasets:
             sections.append(f"Datasets generated: \n{datasets}")
        result += "\n".join(sections) if sections else "There is no output produced.\n"
        if process.stderr:
            result += f"Errors or warnings:\n{process.stderr}"
        return result, process.returncode == 0, images, datasets

    except subprocess.TimeoutExpired:
        return "Rscript failed: execution exceeded the 60-second limit.", False, [], []
    except FileNotFoundError:
        return (
            "Rscript failed: Rscript was not found. Install R and ensure "
            "Rscript is available on PATH.",
            False,
            [], [],
        )
    except Exception as exc:
        return f"Rscript failed: {type(exc).__name__}: {exc}", False, [], []
    finally:
        if not keep_script and script_path.exists():
            script_path.unlink()


def get_llm_response(
    messages: list[dict[str, Any] | Any],
    model: str = CHAT_MODEL,
):
    response = chat(
        model=model,
        messages=messages,
        options={"temperature": 0.2},
        tools=[SCHEMA_TOOL, RSCRIPT_TOOL],
        think="low",
    )
    logger.info("llm_response:\n%s", response)
    return response


def get_llm_review(
    user_question: str,
    qa_history: str,
    codes: list[str],
    results: list[str],
    model: str = REVIEW_MODEL,
) -> str:
    review_content = "\n\n".join(
        f"Executed code:\n{code}\nExecution result:\n{result}"
        for code, result in zip(codes, results)
    )
    review_messages = [
        {
            "role": "system",
            "content": f"""You are a statistics expert, will be asked to review analysis code and results based on whether:
                       - data assumptions are reasonable; 
                       - methodologies are appropriate; 
                       - code implementation is correct; 
                       - data results are as expected.
                       If nothing to be modified, reply only a word 'None', otherwise return your suggestions."""
        },
        {"role": "system", "content": f"For your information:\n{qa_history}"},
        {
            "role": "user",
            "content": f"""Question: {user_question}
            Code and results: {review_content} 
            Please give suggestions if something is wrong, reply a word 'None' if everything is correct."""
        },
    ]
    response = chat(
        model=model,
        messages=review_messages,
        options={"temperature": 0.0},
        think="low",
    )
    logger.info("llm_review_response:\n%s", response)
    return response.message.content


def get_answer(
    messages: list[dict[str, Any] | Any],
    qa_history: str,
    user_question: str,
    work_dir: str | Path,
    session_dir: str | Path,
    report_status: Callable[[str], None] | None = None,
) -> tuple[str, set[Path], set[Path]]:
    
    review_times = 0
    image_list: set[Path] = set()
    dataset_list: set[Path] = set()
    tool_calls = []
    for _ in range(5):
    
        codes: list[str] = []
        results: list[str] = []
        all_successful = True
    
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = tool_call.function.arguments
    
            if tool_name == "load_saved_schema":
                if set(arguments) != {"data_name"} or not isinstance(
                    arguments.get("data_name"), str
                ):
                    tool_result = (
                        "Invalid arguments: load_saved_schema requires one "
                        "string argument named 'data_name'."
                    )
                    all_successful = False
                else:
                    dataset_name=arguments["data_name"]
                    if report_status:
                        report_status("Loading data schema")
                    try:
                        schema = load_saved_schema(
                            data_name=dataset_name,
                            session_dir=session_dir,
                        )
                        # tool_result = json.dumps(schema, ensure_ascii=False)
                        messages.append({
                            "role": "system",
                            "content": f"Data schema for {dataset_name}: {json.dumps(schema, indent=2, default=str)}\n"
                        })
                        continue
                    except (FileNotFoundError, KeyError, OSError, json.JSONDecodeError) as exc:
                        tool_result = f"Could not load data schema: {exc}"
                        all_successful = False
            elif tool_name != "execute_rscript":
                tool_result = f"Unknown tool: {tool_name}"
                all_successful = False
            elif set(arguments) != {"code"} or not isinstance(
                arguments.get("code"), str
            ):
                tool_result = (
                    "Invalid arguments: execute_rscript requires one "
                    "string argument named 'code'."
                )
                all_successful = False
            else:
                if report_status:
                    report_status("Running R analysis")
                code = arguments["code"]
                tool_result, success, images, datasets = execute_rscript(
                    code=code,
                    work_dir=work_dir,
                    keep_script=True,
                )
                codes.append(code)
                results.append(tool_result)
                image_list.update(images)
                dataset_list.update(datasets)
                all_successful = all_successful and success
    
            messages.append(
                {
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": tool_result,
                }
            )
    
        if all_successful and codes:
            if report_status:
                report_status("Reviewing analysis")
            review = get_llm_review(user_question, qa_history, codes, results)
            review_times += 1
            if review.lower().strip() != "none":
                messages.append(
                    {"role": "user", "content": f"""An independent reviewer suggested: {review}"""}
                )
                if review_times >= 2:
                    messages.append(
                        {"role": "user", "content": f"Please ask clarifying questions if needed."}
                    )

        if report_status:
            report_status("Preparing answer")
        response = get_llm_response(messages)
        messages.append(response.message)
        tool_calls = response.message.tool_calls or []
            
        if not tool_calls:
            answer = response.message.content
            return answer, image_list, dataset_list


    answer = response.message.content
    return f"The analysis stopped after reaching the five-step tool-call limit.\n{answer}", image_list, dataset_list
    

    
