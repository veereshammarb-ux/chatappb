import os
import json
import urllib.request
from datetime import datetime

from fastapi import FastAPI
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

load_dotenv()

app = FastAPI(title="MyChatApplication")

MAX_TOOL_ITERATIONS = 5

llm = ChatOpenAI(
    model="gemini-2.5-flash",
    temperature=0,
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

@tool
def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def get_bitcoin_price() -> str:
    """Get the current Bitcoin price in USD."""
    try:
        url = "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd"
        with urllib.request.urlopen(url, timeout=10) as response:
            data = json.loads(response.read().decode())
        return f"Bitcoin price is ${data['bitcoin']['usd']} USD"
    except Exception as e:
        return f"Could not fetch Bitcoin price: {e}"

TOOLS = [get_current_time, get_bitcoin_price]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

@app.get("/")
def home():
    return {"message": "MyChatApplication is running"}

@app.get("/chat")
async def aiResponse(query: str):
    if not os.getenv("GEMINI_API_KEY"):
        return {"error": "GEMINI_API_KEY is missing in .env file"}

    try:
        llm_with_tools = llm.bind_tools(TOOLS)
        messages = [
            SystemMessage(content="You are a helpful assistant. Use tools when needed."),
            HumanMessage(content=query),
        ]

        for _ in range(MAX_TOOL_ITERATIONS):
            response = await llm_with_tools.ainvoke(messages)
            messages.append(response)

            if not response.tool_calls:
                return {"response": response.content}

            for tool_call in response.tool_calls:
                selected_tool = TOOLS_BY_NAME.get(tool_call["name"])
                if selected_tool is None:
                    result = f"Unknown tool: {tool_call['name']}"
                else:
                    result = selected_tool.invoke(tool_call["args"])

                messages.append(
                    ToolMessage(content=str(result), tool_call_id=tool_call["id"])
                )

        return {"response": "Tool limit reached, please try again."}

        except Exception as e:
        return {
            "error": str(e),
            "body": str(getattr(e, "body", "")),
            "response": str(getattr(e, "response", "")),
        }