import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from graph import agent        # 复用你写好的图
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
# 解决本地跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatReq(BaseModel):
    message: str
    thread_id: str

def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

@app.post("/chat")
def chat(req: ChatReq):
    def gen():
        config = {"configurable": {"thread_id": req.thread_id}}
        for chunk in agent.stream(
            {"messages": [HumanMessage(content=req.message)]},
            config,
            stream_mode="updates",
        ):
            for node, update in chunk.items():
                for msg in update.get("messages",[]):
                    if node == "llm_call" and msg.tool_calls:
                        yield sse({"type": "tool_call",
                                   "calls": [{"name": c["name"], "args": c["args"]} for c in msg.tool_calls]})

                    elif node == "llm_compress":
                        yield sse({"type":"tool_result","content": msg.content})
                    elif node == "llm_call":
                        yield sse({"type": "answer", "content": msg.content})
                    else:
                        print(f"toolfanhui:{msg.content}")
                        yield sse({"type": "tool_result", "content": msg.content})
        yield sse({"type": "done"})
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/history/{thread_id}")
def history(thread_id: str):
    state = agent.get_state({"configurable": {"thread_id": thread_id}})
    msgs = state.values.get("messages", [])
    turns = []
    for m in msgs:
        kind = type(m).__name__
        if kind == "HumanMessage":
            turns.append({"question": m.content, "steps": [], "answer": "", "error": ""})
        elif not turns:
            continue
        elif kind == "AIMessage" and m.tool_calls:
            for c in m.tool_calls:
                turns[-1]["steps"].append(
                    {"kind": "call", "text": f"调用 {c['name']}({json.dumps(c['args'], ensure_ascii=False)})"})
        elif kind == "AIMessage":
            turns[-1]["answer"] = m.content
        elif kind == "ToolMessage":
            turns[-1]["steps"].append({"kind": "result", "text": f"返回：{m.content}"})
    return {"turns": turns}