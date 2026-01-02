from openai import OpenAI
import os
from dotenv import load_dotenv
from openai.types.chat import ChatCompletionMessage

load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url="https://api.x.ai/v1",
)


def ask_llm_for_answer(
    messages: list,
    file_search: bool = False,
    web_search: bool = False,
):
    tools = []

    if file_search:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "file_search",
                    "description": "Search the file system for relevant documents",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        )

    if web_search:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web for real-time market data",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        )

    response = client.chat.completions.create(
        model="grok-4-fast-reasoning",
        messages=messages,
        temperature=0.3,
        tools=tools if tools else None,
        tool_choice="auto" if tools else None,
    )
    print("---------------LLM Response--------------------------")
    print(response)
    print("---------------LLM Response--------------------------")
    return response.choices[0].message
