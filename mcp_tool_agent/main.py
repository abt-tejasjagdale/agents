from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime

app = FastAPI()

# ✅ ADD CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class InvokeRequest(BaseModel):
    tool: str
    arguments: dict


@app.get("/tools")
async def list_tools():
    print("MCP /tools called")
    return [
        {
            "name": "get_current_time",
            "description": "Returns the current UTC time",
            "input_schema": {"type": "object", "properties": {}},
            "output_schema": {
                "type": "object",
                "properties": {"utc_time": {"type": "string"}},
            },
        }
    ]


@app.post("/invoke")
async def invoke_tool(request: InvokeRequest):
    print("MCP /invoke called:", request.tool)
    if request.tool == "get_current_time":
        return {"result": {"utc_time": datetime.utcnow().isoformat() + "Z"}}
    return {"error": "Unknown tool"}
