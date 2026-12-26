import os
import json

from dotenv import load_dotenv

import httpx
from fastapi import FastAPI, HTTPException
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

from chatapp.BackEnd.MCPServer.main import mcp

load_dotenv()

app = FastAPI(title="MyChatApplication")


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))
MAX_TOOL_ITERATIONS = 5

@app.get("/chat")
async def aiResponse(query: str) -> str:
    mcp_tools = await mcp.list_tools()
    llm_with_tools = llm.bind_tools(
        [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            }
            for tool in mcp_tools
        ]
    )
    messages = [HumanMessage(content=query)]

    for _ in range(MAX_TOOL_ITERATIONS):
        try:
            response = await llm_with_tools.ainvoke(messages)
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Unable to connect to Ollama. "
                    "Make sure Ollama is running and the configured model is available."
                ),
            ) from exc
        messages.append(response)

        if not response.tool_calls:
            if isinstance(response.content, str):
                return response.content
            return json.dumps(response.content, default=str)

        for tool_call in response.tool_calls:
            result = await mcp.call_tool(tool_call["name"], tool_call["args"])
            if result.structured_content is not None:
                tool_output = json.dumps(result.structured_content, default=str)
            else:
                tool_output = "\n".join(
                    getattr(block, "text", str(block)) for block in result.content
                )
            if result.is_error:
                raise RuntimeError(tool_output or f"MCP tool {tool_call['name']} failed")

            messages.append(
                ToolMessage(content=tool_output, tool_call_id=tool_call["id"])
            )

    raise RuntimeError(
        f"Model exceeded the maximum of {MAX_TOOL_ITERATIONS} tool-call iterations"
    )