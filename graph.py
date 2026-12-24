import operator
from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_core.tools import tool
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
# from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
# sqlite持久化
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver


load_dotenv()  # 读取 .env，必须在创建模型之前

model = ChatDeepSeek(
    model="deepseek-flash",   # 改成你在 nanoAgent 里跑通的模型名
    temperature=0,
)


@tool
def get_weather(city: str) -> str:
    """查询某个城市的当前天气"""
    # raise ValueError("服务不可用")
    # return "哈"*600
    return f"{city}今天晴，10 度"


@tool
def add(a: int, b: int) -> int:
    """计算两个整数相加"""
    return a + b


tools = [get_weather, add]
tools_by_name = {t.name: t for t in tools}
model_with_tools = model.bind_tools(tools)



class State(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    summary: str
    summarized_idx: int
    turns_num: int

 

def last_k_turns(messages,k):
    """只保留最近k轮对话()"""
    human_idx = []
    for i,m in enumerate(messages):
        if isinstance(m,HumanMessage):
            human_idx.append(i)
    if len(human_idx) <= k:
        return messages
    return messages[human_idx[-k]:]

def to_text(msgs):
    lines = []
    for m in msgs:
        if isinstance(m,HumanMessage):
            lines.append(f"用户：{m.content}")
        elif isinstance(m,ToolMessage):
            lines.append(f"工具结果：{m.content}")
        elif m.content:
            lines.append(f"助手：{m.content}")
    return "\n".join(lines)


def llm_compress(state: State):
    """先判断有没有超出k轮,需不需要增量摘要"""
    human_idx = [i for i,m in enumerate(state["messages"]) if isinstance(m,HumanMessage)]
    summarized_idx = state.get("summarized_idx",0)
    turns_num = state.get("turns_num",3)
    old_summary = state.get("summary","")
    if len(human_idx) <= turns_num:
        return {
            "summarized_idx":summarized_idx,
            "turns_num":turns_num,
            "summary":old_summary,
        }
    recent = state["messages"][summarized_idx : human_idx[-turns_num]]
    if not recent:
        return {
            "summarized_idx":summarized_idx,
            "summary":old_summary,
        }
    prompt = (
    "你负责维护对话摘要。把【旧摘要】和【新对话】合并成一份新摘要。\n"
    "要求：只写对话里明确出现过的事实（如用户姓名、偏好、已查询的结果）；没有出现的信息不要写，不要写'未提供'。"
    "1. 【用户信息】：用户的姓名、偏好、身份、明确提出的要求。这一部分只增不删，除非用户自己更正。"
    "2. 【对话要点】：不超过 3 句。助手自己给出的百科内容、可以重新查到的数据，不要写进来。"
    "3.总长度控制在 200 字以内。\n\n"
    f"【旧摘要】\n{old_summary or '（无）'}\n\n"
    f"【新对话】\n{to_text(recent)}")
    response = model.invoke([HumanMessage(content=prompt)])
    print("压缩后的返回：",response.content)
    summarized_idx = human_idx[-turns_num]
    return {
        "summary":response.content,
        "summarized_idx":summarized_idx,
        "turns_num":turns_num,
    }
    

def llm_call(state: State):
    """调模型，决定要不要用工具"""
    # print("llm_call 收到的消息条数：", (state["messages"]))
    # for m in state["messages"]:
    #     print(type(m).__name__, "|", m.content)
    recent= last_k_turns(state["messages"],state.get("turns_num", 3))
    print("存档共",len(state["messages"]),"条,发给模型",len(recent),"条")
    system = "你是一个简洁的助手，需要时调用工具。"
    if state.get("summary"):
        system += f"\n\n以下是更早对话的摘要：\n{state["summary"]}"
    msgs = [SystemMessage(content=system)] + recent
    response = model_with_tools.invoke(msgs)
    # print("=== 模型原始返回 ===")
    # print(repr(response))
    return {"messages": [response]}


def tool_node(state: State):
    """执行模型要求的工具"""
    # print("最后一条消息：", state["messages"][-1])
    results = []
    for call in state["messages"][-1].tool_calls:
        if call["name"] not in tools_by_name:
            obs = f"Error: Unknown tool '{call['name']}'"
        else:
            try:
                obs = tools_by_name[call["name"]].invoke(call["args"])
            except Exception as e:
                obs = f"Error:{e}"
        MAX_LEN = 500
        text = str(obs)
        if len(text) > MAX_LEN:
            text = text[:MAX_LEN] + f"\n...Truncated, original text: {len(text)} characters"
        results.append(ToolMessage(text, tool_call_id=call["id"]))
    return {"messages": results}


def should_continue(state: State):
    """条件边：最后一条消息有没有 tool_calls"""
    if state["messages"][-1].tool_calls:
        return "tool_node"
    return END


builder = StateGraph(State)
builder.add_node("llm_compress", llm_compress)
builder.add_node("llm_call", llm_call)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "llm_compress")                                   # 普通边
builder.add_edge("llm_compress","llm_call")                               # 普通边
builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])  # 条件边
builder.add_edge("tool_node", "llm_call")                             # 普通边

# sqlite持久化
conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)
agent = builder.compile(checkpointer=checkpointer)

# agent = builder.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "22"}}
    for q in ["北京天气怎么样", "那上海呢"]:
        try:
            for mode,data in agent.stream({"messages":[HumanMessage(content=q)]},config,stream_mode=["updates","messages"],):
                if mode == "updates":
                    for node_name, update in data.items():
                        print(f"--- 节点A：{node_name} ---")
                        for msg in update.get("messages",[]):
                            print(f"--- 节点B：{node_name} ---")
                            print("内容：", msg.content)
                            print("工具调用：", getattr(msg, "tool_calls", None))
                elif mode == "messages":
                    msg, metadata = data
                    node_name = metadata.get("langgraph_node","未知节点")
                    if node_name == "llm_call":
                        if isinstance(msg.content, str) and msg.content:
                            print(msg.content, end="", flush=True)
        except GraphRecursionError:
            print("任务步骤太多，已停止，请换个问法或拆小一点")


# 非流式输出
# if __name__ == "__main__":
#     config = {"configurable": {"thread_id": "22"}}
#     for q in ["北京天气怎么样", "那上海呢"]:
#         try:
#             for chunk in agent.stream({"messages": [HumanMessage(content=q)],},config,stream_mode="updates",):
#                 for node_name, update in chunk.items():
#                     print(f"--- 节点A：{node_name} ---")
#                     for msg in update.get("messages",[]):
#                         print(f"--- 节点B：{node_name} ---")
#                         print("内容：", msg.content)
#                         print("工具调用：", getattr(msg, "tool_calls", None))
#         except GraphRecursionError:
#             print("任务步骤太多，已停止，请换个问法或拆小一点")



# # updates 模式
# ("updates", {
#     "llm_call": {
#         "messages": [...]
#     }
# })

# # messages 模式
# ("messages", (
#     AIMessageChunk(...),       # 模型生成的消息片段
#     {"langgraph_node": "llm_call"}  # 元数据，包含节点名称
# ))

