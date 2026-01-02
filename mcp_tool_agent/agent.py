from openai import OpenAI

client = OpenAI(
    api_key="",
    base_url="https://api.x.ai/v1",
)

response = client.responses.create(
    model="grok-4-fast-reasoning",
    input=[
        {
            "role": "user",
            "content": "Call the get_current_time tool and return its output",
        }
    ],
    tools=[
        {
            "type": "mcp",
            "server_url": "http://momentously-uncountervailed-nikola.ngrok-free.dev",
            "server_label": "mcp_server",
        }
    ],
)

print(response)
