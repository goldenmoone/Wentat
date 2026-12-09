from pathlib import Path
import pandas as pd
import io, re, os
from ollama import chat
from utils import load_data, generate_basic_schema
from typing import Any, Dict, Callable, List, Optional
import json
import subprocess

WORK_DIR = Path("/Users/xinyuechang/Wentat")
DATA_PATH = "test/finance_data.csv"

system_prompt = f'''You are a helpful data analyst, will be given file path to dataset sequentially. Analyze the provided datasets carefully and give concise answers to questions.
Ask 1-2 clarify questions if needed, such as the following scenarios:
- multiple variables names matched to user's question, not sure which one to use;
- outlier (e.g., extremely low or high) or censoring data is found, not sure if normal or error.

If your answer needs calculation, please call execute_rscript tool with executable R code which MUST follow the rules:
- PLEASE MAKE SURE it only reads data from given file locations;
- If any plot/figure is produced, PLEASE SAVE it under {WORK_DIR / "charts"} as png file;
- If any intermediate/processed data is produced, PLEASE SAVE it under {WORK_DIR / "datasets"} as csv file;
- ALWAYS PRINT OUT the final results.\n
'''
messages = [{"role": "system", "content": system_prompt}]

test_data = load_data(WORK_DIR / DATA_PATH)
data_schema = generate_basic_schema(test_data['data'])
file_prompt = f"""
A dataset is added for your task, please refer the data as test:
- Location: {WORK_DIR / DATA_PATH}
- Data schema: {json.dumps(data_schema, indent=2)} \n
"""
print(file_prompt)
messages.append({"role": "system", "content": file_prompt})

# execute code tool
def execute_rscript(
    code: str,
    work_dir: str | Path,
    keep_script: bool = False,
) -> str:
    work_dir = Path(work_dir)
    script_path = work_dir / "generated_script.R"

    try:
        script_path.write_text(code, encoding="utf-8")

        process = subprocess.run(
            ["Rscript", "--vanilla", str(script_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )

        res_text = f"""Exit code: {process.returncode}\n"""
        if process.stdout:
            res_text += f"""Ouput: {process.stdout}\n"""
        else:
            res_text += f"""There is no output produced.\n"""
        if process.stderr:
            res_text += f"""Error: {process.stderr}"""

        return res_text, process.returncode == 0

    except subprocess.TimeoutExpired:
        return "Rscript failed: execution exceeded the 60-second limit.", False

    except FileNotFoundError:
        return "Rscript failed: the Rscript executable was not found. Install R and ensure Rscript is available on PATH.", False

    except Exception as exc:
        return f"Rscript failed: {type(exc).__name__}: {exc}", False

    finally:
        if not keep_script and script_path.exists():
            script_path.unlink()

# tool calling
RSCRIPT_TOOL = {
    "type": "function",
    "function": {
        "name": "execute_rscript",
        "description": (
            "Execute R code and return its standard output, use this when calculations is needed to answer data questions."
        ),
        "parameters": {
            "type": "object",
            "required": ["code"],
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "A complete executable R script, the script must print important results."
                    ),
                }
            },
            "additionalProperties": False,
        },
    },
}

# call llm to get response
def get_llm_response(
    messages: List[Dict[str, Any]],
    model: str = "gemma4:31b-cloud",
) -> str:
    response = chat(
        model=model,
        messages=messages,
        options={
            "temperature": 0.2,
        },
        tools=[RSCRIPT_TOOL],
        think="low",
    )
    return response

# call an independent review agent to check results
def get_llm_review(
    user_question: str,
    qa_history: str,
    codes: str,
    results: str,
    model: str = "gpt-oss:20b-cloud",
) -> str:
    review_messages = [{"role": "system",
                       "content": f"""You are a statistics expert, will be asked to review analysis code and results based on the following:
                       - if data assumptions are reasonable; 
                       - if methodologies are appropriate; 
                       - if code implementation is correct; 
                       - if data results are as expected.
                       If nothing to be modified, reply only a word 'None', otherwise return your suggestions."""}]
    review_messages.append({"role": "system",
                            "content": f"""For your information:\n{qa_history}"""})
    
    review_content = ""
    for i in range(len(codes)):
        review_content += f"""Executed code: {codes[i]}\n"""
        review_content += f"""Execution result: {results[i]}\n"""
    review_messages.append({"role": "user",
                            "content": f"""Q: {user_question}
                            Code and results: {review_content} 
                            Please review code and results above based on user's question, reply a word 'None' if everything is correct."""})
    
    response = chat(
            model=model,
            messages=review_messages,
            options={
                "temperature": 0.0,
            },
            think="low",
        )
    return response.message.content

##################################################
# start using the agent
##################################################
qa_history = file_prompt


def run_interactive_chat() -> None:
    global qa_history

    print("Interactive data assistant")
    print("Enter 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if user_question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if not user_question:
            continue

        messages.append({"role": "user", "content": user_question})
        res = get_llm_response(messages)

        # Execute tool calls and return their results until the model answers.
        for _ in range(5):
            messages.append(res.message)
            tool_calls = res.message.tool_calls or []

            if not tool_calls:
                answer = res.message.content
                print(f"Assistant: {answer}\n")
                qa_history += f"Q: {user_question}\nA: {answer}\n"
                messages.append({"role": "user", 
                                 "content": "briefly summarize approach and interprete results."})
                res = get_llm_response(messages)
                messages.append(res.message)
                print(res.message.content)
                break

            combined_codes = []
            combined_results = []
            combined_success = True

            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                arguments = tool_call.function.arguments

                if tool_name != "execute_rscript":
                    tool_result = f"Unknown tool: {tool_name}"
                    combined_success = False
                elif set(arguments) != {"code"} or not isinstance(arguments["code"], str):
                    tool_result = (
                        "Invalid arguments: execute_rscript requires one "
                        "string argument named 'code'."
                    )
                    combined_success = False
                else:
                    tool_result, success = execute_rscript(
                        code=arguments["code"],
                        work_dir=work_dir,
                        keep_script=True,
                    )
                    combined_codes.append(arguments["code"])
                    combined_results.append(tool_result)
                    combined_success = combined_success and success
                    print(f"Rscript:\n{tool_result}\n")

                messages.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": tool_result,
                    }
                )

            if combined_success:
                review = get_llm_review(
                    user_question,
                    qa_history,
                    combined_codes,
                    combined_results,
                )
                if review.lower().strip() != "none":
                    messages.append({"role": "user", "content": review})

            res = get_llm_response(messages)
        else:
            print("Assistant: Stopped after reaching the tool-call limit.\n")


if __name__ == "__main__":
    run_interactive_chat()
