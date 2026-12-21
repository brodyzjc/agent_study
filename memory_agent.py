import operator
from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_core.tools import tool
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError



load_dotenv()  # 读取 .env，必须在创建模型之前

model = ChatDeepSeek(
    model="deepseek-flash",   # 改成你在 nanoAgent 里跑通的模型名
    temperature=0,
)


@tool
def get_weather(city: str) -> str:
    """查询某个城市的当前天气"""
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


def llm_call(state: State):
    """调模型，决定要不要用工具"""
    print("llm_call 收到的消息条数：", len(state["messages"]))
    msgs = [SystemMessage(content="你是一个简洁的助手，需要时调用工具。")] + state["messages"]
    response = model_with_tools.invoke(msgs)
    print("=== 模型原始返回 ===")
    print(repr(response))
    return {"messages": [response]}
    # return {"messages": [model_with_tools.invoke(msgs)]}


def tool_node(state: State):
    """执行模型要求的工具"""
    # print("最后一条消息：", state["messages"][-1])
    results = []
    for call in state["messages"][-1].tool_calls:
        if call["name"] not in tools_by_name:
            obs = f"Error: Unknown tool '{call['name']}'"
        else:
            obs = tools_by_name[call["name"]].invoke(call["args"])
        results.append(ToolMessage(content=str(obs), tool_call_id=call["id"]))
    return {"messages": results}


def should_continue(state: State):
    """条件边：最后一条消息有没有 tool_calls"""
    if state["messages"][-1].tool_calls:
        return "tool_node"
    return END


builder = StateGraph(State)
builder.add_node("llm_call", llm_call)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "llm_call")                                   # 普通边
builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])  # 条件边
builder.add_edge("tool_node", "llm_call")                             # 普通边

agent = builder.compile(checkpointer=InMemorySaver())

# if __name__ == "__main__":
#     config = {"configurable": {"thread_id": "1"},"recursion_limit":2}
#     for q in ["北京天气怎么样", "那上海呢"]:
#         result = agent.invoke({"messages": [HumanMessage(content=q)]}, config)
#         print(f"Q: {q}\nA: {result['messages'][-1].content}\n")



# if __name__ == "__main__":
#     config1 = {"configurable": {"thread_id": "1"}}
#     config2 = {"configurable": {"thread_id": "2"}}

#     r1 = agent.invoke({"messages": [HumanMessage(content="北京天气怎么样")]}, config1)
#     print("A1:", r1["messages"][-1].content)

#     r2 = agent.invoke({"messages": [HumanMessage(content="那上海呢")]}, config2)
#     print("A2:", r2["messages"][-1].content)

# if __name__ == "__main__":
#     config1 = {"configurable": {"thread_id": "1"}}
#     config2 = {"configurable": {"thread_id": "2"}}

#     r1 = agent.invoke({"messages": [HumanMessage(content="我叫小明，记住我的名字")]}, config1)
#     print("A1:", r1["messages"][-1].content)

#     r2 = agent.invoke({"messages": [HumanMessage(content="我叫什么名字？")]}, config1)
#     print("同一会话:", r2["messages"][-1].content)

#     r3 = agent.invoke({"messages": [HumanMessage(content="我叫什么名字？")]}, config2)
#     print("新会话:", r3["messages"][-1].content)



if __name__ == "__main__":
    config = {"configurable": {"thread_id": "1"}}
    for q in ["北京天气怎么样", "那上海呢"]:
        try:
            for chunk in agent.stream({"messages": [HumanMessage(content=q)]},config,stream_mode="updates",):
                for node_name, update in chunk.items():
                    msg = update["messages"][-1]
                    print(f"--- 节点：{node_name} ---")
                    print("内容：", msg.content)
                    print("工具调用：", getattr(msg, "tool_calls", None))
        except GraphRecursionError:
            print("任务步骤太多，已停止，请换个问法或拆小一点")



# if __name__ == "__main__":
#     config = {"configurable": {"thread_id": "1"}}
#     for q in ["北京天气怎么样", "那上海呢"]:
#         try:
#             for chunk in agent.stream({"messages": [HumanMessage(content=q)]},config,stream_mode="values",):
                
#                 msg = chunk["messages"][-1]
#                 print(f"当前共 {len(chunk['messages'])} 条消息，最新一条：{type(msg).__name__}")
#                 print(msg.content)
#         except GraphRecursionError:
#             print("任务步骤太多，已停止，请换个问法或拆小一点")

