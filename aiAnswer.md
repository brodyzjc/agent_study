这几行确实写得"高级"，我都对着你的手写版拆开讲。

**1. `[SystemMessage(...)] + state["messages"]`**
这只是 Python 的列表相加：`[a] + [b, c]` 得到 `[a, b, c]`。意思是造一个新列表，system 提示放最前面，后面接上历史消息，然后发给模型。它不会改动 State，system 提示每次都是临时拼上去的。

**2. `Annotated[list[AnyMessage], operator.add]`**
拆成三层：
- `list[AnyMessage]` 是类型，意思是"消息列表"。
- `Annotated[类型, 附加信息]` 是给类型贴一张备注，Python 自己不管备注，LangGraph 会去读它。
- `operator.add` 就是 `a + b` 这个函数，对列表来说是拼接。比如 `operator.add([1,2],[3])` 得到 `[1,2,3]`。

合起来：**节点返回的新消息，用"旧列表 + 新列表"的方式合并进 State**。所以节点只返回新增的几条就够了。如果节点返回完整列表，就会重复拼接。

**3. `ToolMessage(content=str(obs), tool_call_id=call["id"])`**
就是你手写版的 `{"role": "tool", "tool_call_id": ..., "content": ...}`。两点：
- `str(obs)`：工具结果必须是字符串，`add` 返回的是整数，所以要转。
- `tool_call_id`：告诉模型"这是对你哪次请求的回答"，要和请求里的 id 对上。

**4. `checkpointer=InMemorySaver()`**
checkpoint 就是"存档"。图每跑完一步，会把当前 State 存一份。`InMemorySaver` 是存在**内存**里，程序一结束就没了，之后可以换成存数据库的版本。
没有它，每次 `invoke` 都从空 State 开始，所以不记得上一轮。

**5. `thread_id` 不是"第几步"，而是"哪一个会话"**
相当于会话编号。同一个 `thread_id`，就取同一份存档；换一个，就是全新的对话。

**6. `agent.invoke({"messages": [HumanMessage(content=q)]}, config)`**
- 第一个参数是**这一次新增的输入**，只放新的一条用户消息。`HumanMessage(content=q)` 就是 `{"role": "user", "content": q}`。
- 第二个参数 `config` 告诉图用哪个会话的存档。
- 运行时，图先取出这个 thread 的旧 State，再用 reducer 把新消息追加上去，然后开始跑。
- 返回值是跑完后的最终 State，所以用 `result["messages"][-1].content` 取最后一条回答。

**用普通 Python 总结第 4、5、6 点**

```python
sessions = {}   # thread_id -> messages

def invoke(new_msg, thread_id):
    messages = sessions.get(thread_id, [])   # 取旧存档
    messages = messages + [new_msg]          # reducer：追加
    ...跑你的 while 循环，继续 append...
    sessions[thread_id] = messages           # 存档
```

checkpointer 加 thread_id，做的就是这件事。

你可以验证：做文档里的**实验 A**（换成 `thread_id="2"` 再问"那上海呢"）和**实验 B**（删掉 `operator.add`），做完告诉我现象。







**实验 B 的报错是正常现象，而且正好说明 reducer 的作用。**

删掉 `operator.add` 后，`messages` 的合并方式变成**覆盖**。每个节点返回什么，State 里的 `messages` 就变成什么：
- `llm_call` 返回 `[模型回复]`，用户的问题被覆盖掉了。
- `tool_node` 返回 `[工具结果]`，模型那条"我要调用工具"又被覆盖。
- 下一轮发给模型的消息里，工具结果前面没有对应的工具调用请求，DeepSeek 接口会拒绝（我猜是这类 400 错误，你可以把报错贴给我核对）。

**结论**：reducer 保证了每个节点只返回新增的内容，历史会一直保留。做完记得把 `operator.add` 加回去。

**实验 A "没影响"，我猜原因在你改的位置。**
文档里的 `config` 在循环外只定义了一次，两个问题**共用同一个 `config`**。如果你把这行里的 `"1"` 改成 `"2"`，两个问题还是在同一个会话里，所以模型照样记得上一轮。

要看到差别，需要让两个问题用**不同**的会话，把运行部分改成这样：

```python
if __name__ == "__main__":
    config1 = {"configurable": {"thread_id": "1"}}
    config2 = {"configurable": {"thread_id": "2"}}

    r1 = agent.invoke({"messages": [HumanMessage(content="北京天气怎么样")]}, config1)
    print("A1:", r1["messages"][-1].content)

    r2 = agent.invoke({"messages": [HumanMessage(content="那上海呢")]}, config2)
    print("A2:", r2["messages"][-1].content)
```

**期望看到**：第二问换了会话，模型不知道"那上海呢"指什么，会反问你，或者胡乱回答。

再加一个验证，更直观：在两次调用后分别打印 `len(r1["messages"])` 和 `len(r2["messages"])`。第一个会话里有用户问题、工具调用、工具结果、回答共 4 条；第二个会话只有 1 条用户消息加 1 条回答。你可以看看是不是这样。

做完把现象告诉我，再做实验 D（`recursion_limit`）。三个实验做完，LangGraph 的核心就算走通了。



对，这个结果就是对的：**同一个会话记得你叫小明，新会话不记得**，说明记忆在起作用。你说"好像知道了 thread_id"，我用一句话确认一下：**thread_id 就是会话编号，checkpointer 按这个编号存取各自的 `messages`**，相当于前面那个 `sessions` 字典的 key。

用一个问题检验你是不是真懂了：如果你要做一个网页聊天应用，有 100 个用户同时在聊，每个用户的 `thread_id` 应该怎么定？（提示：想想怎么保证两个人的对话不串。）

**补充一点**：`InMemorySaver` 存在内存里，程序一关，所有会话的记忆都没了。做项目时，会换成存数据库的 checkpointer，这样用户第二天回来还能接着聊。这个放到项目 1 里再做。

**接下来两件事**
1. **实验 D（5 分钟）**：调用时加 `recursion_limit`，看会不会报 `GraphRecursionError`：
   ```python
   config = {"configurable": {"thread_id": "9"}, "recursion_limit": 2}
   ```
   再问"北京天气怎么样"。因为一轮完整的工具调用需要 3 步左右，限制为 2 会报错，这就对应你手写版的 `max_iterations`。做完记得改回来。
2. **学流式输出（约 1 小时）**：项目 1 要做 SSE 流式，前端才能实时展示 Agent 在干什么。把 `agent.invoke(...)` 换成 `agent.stream(...)`，观察每执行完一个节点，会输出什么。文档里搜 streaming，试试 `stream_mode="updates"`，这个模式我记得是返回每个节点的更新内容，具体以文档为准。

做完告诉我：`stream` 每一步输出的内容是什么样的？这就是后面前端展示"工具调用步骤"的数据来源。




这个报错**是实验 D 要的结果**，不是你写错了。

**报错在说什么**
`Recursion limit of 2 reached without hitting a stop condition`：图跑了 2 步还没走到 END，被框架强行停掉。

以"北京天气怎么样"为例：
- 第 1 步：`llm_call`（模型决定调天气工具）
- 第 2 步：`tool_node`（执行工具）
- 第 3 步才是 `llm_call` 给出最终回答，但上限只有 2，所以还没跑到就被拦住了

这就是你手写版 `max_iterations` 的作用：防止模型一直调工具、永远不收尾。你手写版是返回 "Max iterations reached"，LangGraph 是抛出 `GraphRecursionError`。

**做完这个实验要做的事**
1. 把 `recursion_limit` 改回去，比如 `10`，再跑一次，确认恢复正常。
2. 测试时换一个新的 `thread_id`，别和刚才出错的那次混在一起，免得旧存档影响观察。

**一个以后会用到的写法**
做项目时不能让用户看到一大串报错，要把它接住：

```python
from langgraph.errors import GraphRecursionError

try:
    result = agent.invoke({"messages": [HumanMessage(content=q)]}, config)
except GraphRecursionError:
    print("任务步骤太多，已停止，请换个问法或拆小一点")
```

这就和你手写版"返回 Max iterations reached"是同一个思路。

**实验 A、B、D 全部做完，LangGraph 的核心概念算走通了。**接下来学流式输出：把 `agent.invoke(...)` 换成 `agent.stream(...)`，试 `stream_mode="updates"`，打印每一步输出了什么，做完告诉我你看到的内容。这是项目 1 里前端展示"工具调用步骤"的数据来源。






对，**返回值的类型变了**。

- `agent.invoke(...)`：跑完整张图，返回**最终 State**，是个字典，所以可以 `result["messages"][-1]`。
- `agent.stream(...)`：返回的是 **generator（生成器）**，不是字典。它是"边跑边吐"的，每执行完一个节点就吐出一份数据，所以你对它用 `[...]` 就报 `'generator' object is not subscriptable`。

**处理生成器的办法是用 `for` 循环遍历它：**

```python
for chunk in agent.stream(
    {"messages": [HumanMessage(content=q)]},
    config,
    stream_mode="updates",
):
    for node_name, update in chunk.items():
        msg = update["messages"][-1]
        print(f"--- 节点：{node_name} ---")
        print("内容：", msg.content)
        print("工具调用：", getattr(msg, "tool_calls", None))
```

**`stream_mode="updates"` 下，每个 `chunk` 的形状**（我记得是这样，你打印出来核对一下）：

```python
{"llm_call": {"messages": [AIMessage(...)]}}
{"tool_node": {"messages": [ToolMessage(...)]}}
{"llm_call": {"messages": [AIMessage(...)]}}
```

也就是 `{节点名: 这个节点返回的更新}`，正好对应前面说的"节点只返回更新"。

**你要观察的**：问"北京天气怎么样"，看输出的顺序是不是 `llm_call`（要调工具）→ `tool_node`（工具结果）→ `llm_call`（最终回答）。每一步 `content` 和 `tool_calls` 分别是什么？

**顺带两个提醒**
- 你贴的那行里有 `result['message']`，应该是 `'messages'`，而且引号、括号看着像是混进了中文符号，注意都用英文的。
- 如果你还想要"最终回答"，就取**最后一个** `llm_call` 的 `msg.content`，或者继续用 `invoke`。`stream` 是为了看过程，项目里前端要实时展示的就是这些中间步骤。

跑完把你看到的输出贴给我，我帮你对照每一步，然后再想怎么把它送到前端。




**`stream` 本身不需要改节点**，`llm_call` 的 return 保持原样就行，但有一处要核对：返回字典的键必须是 `"messages"`（带 s），要和 State 里的字段名一致。你这里写的是 `"message"`，如果代码里真是这样，会报错，大概率只是打字时漏了 s。变量名也看一下，`msgs` 和 `mags` 前后要一致。

**想看大模型原始返回，有两种办法**

**1. 在节点里打印（最直接）**
```python
def llm_call(state: State):
    msgs = [SystemMessage(content="你是一个简洁的助手，需要时调用工具。")] + state["messages"]
    response = model_with_tools.invoke(msgs)
    print("=== 模型原始返回 ===")
    print(repr(response))
    return {"messages": [response]}
```
`repr(response)` 会把所有字段都打出来。

**2. 在 stream 循环里打印**
```python
for chunk in agent.stream({"messages": [HumanMessage(content=q)]}, config, stream_mode="updates"):
    for node_name, update in chunk.items():
        print(node_name, repr(update["messages"][-1]))
```

**你会看到的是一个 `AIMessage` 对象**，常见字段有（具体以你打印出来的为准）：
- `content`：模型说的文字。要调用工具时，常常是空字符串。
- `tool_calls`：列表，每项有 `name`、`args`、`id`，对应你手写版里的 `tool_call.function.name / arguments / id`。
- `response_metadata`：模型名、结束原因（如 `tool_calls` 或 `stop`）、token 用量等。
- `id`：这条消息自己的编号。

**观察题**：问"北京天气怎么样"，第一次 `llm_call` 的 `content` 和 `tool_calls` 各是什么？第二次呢？这和你手写版里 `message.content`、`message.tool_calls` 是不是一一对应？

另外，如果之后想看"一个字一个字"流出来的效果，用的是 `stream_mode="messages"`，那是项目 1 做前端流式时才需要，现在先不用管。

把打印出来的 `AIMessage` 贴给我，我帮你逐个字段对照。


1 我问北京天气怎么样    调用llm
2 llm返回我要调weather 调用tool
3 tool_node返回回答    调用llm
4 llm返回回答           没有调用tool，end输出
5 问那上海呢            调用llm
6 llm返回我要调weather 调用tool
7 tool_node返回回答    调用llm
8 llm返回回答           没有调用tool，end输出            




对，你这个存法是对的。同一个 `thread_id` 下，`messages` 里最后会依次有这 8 条：用户问题 → AI 要调工具 → 工具结果 → AI 回答，然后第二问再来一遍。第二问能用上第一问的内容，就是因为这 8 条是接着存的。

**为什么要加 `stream_mode="updates"`**

`stream` 有几种模式，区别是**每次吐出来什么**：

| 模式 | 每次吐出什么 | 适合 |
|---|---|---|
| `values` | 每一步之后的**完整 State**（整个 `messages`） | 想看当前全貌 |
| `updates` | 只吐**这个节点返回的更新**，形如 `{节点名: 更新}` | 想知道"谁刚做了什么" |
| `messages` | 模型**一个 token 一个 token** 流出的文字 | 打字机效果 |

我印象中不写时默认是 `values`，具体以文档为准。

**这里选 `updates`，因为你现在想看的是每一步的变化**：哪个节点跑了、它返回了什么。用 `values` 的话，每一步都会把整个历史重复吐一遍，越到后面越长，很难看出这一步新增了什么。

**对应到项目 1 的前端**
- `updates`：用来展示"Agent 正在调用 get_weather → 工具返回了什么"，也就是步骤的可视化。
- `messages`：用来做最终回答的逐字输出。

**5 分钟验证**：把同一个问题分别用 `stream_mode="values"` 和 `"updates"` 跑一次，每个 chunk 打印 `len(...)` 或直接打印出来，对比两者每一步输出的区别。做完告诉我你看到了什么，我们就可以开始规划项目 1 的最小版本了。




这个报错正说明了 `values` 和 `updates` 的区别：**两种模式吐出的 chunk 形状不一样**，你的循环还是按 `updates` 的写法在取。

**`updates` 模式**，chunk 是 `{节点名: 更新}`：
```python
{"llm_call": {"messages": [AIMessage(...)]}}
```
所以要先 `.items()` 拿到节点名和更新，再取 `update["messages"]`。

**`values` 模式**，chunk 就是**完整的 State**，没有节点名这一层：
```python
{"messages": [HumanMessage, AIMessage, ToolMessage, ...]}
```

你原来的循环：
```python
for node_name, update in chunk.items():
    msg = update["messages"][-1]
```
在 `values` 下，`chunk.items()` 得到的是 `("messages", [...消息列表...])`，所以 `update` 其实是那个**列表**，对列表用 `["messages"]` 就报 `list indices must be integers or slices, not str`。

**改成这样：**
```python
for chunk in agent.stream(
    {"messages": [HumanMessage(content=q)]},
    config,
    stream_mode="values",
):
    msg = chunk["messages"][-1]          # 直接取，没有节点名这一层
    print(f"当前共 {len(chunk['messages'])} 条消息，最新一条：{type(msg).__name__}")
    print(msg.content)
```

**观察点**：
- 每个 chunk 里的 `messages` 条数是不是一路变多？
- 第一个 chunk 是不是就是你刚发的那条用户消息本身？
- 第二问时，一开始的条数是不是已经有上一轮的 4 条了？这就是 checkpointer 在起作用。

对比 `updates`：同样的问题，`updates` 每次只告诉你"这一步新增了什么"，`values` 每次都把整个历史再给你一遍。你测完就能看出，为什么展示步骤用 `updates` 更合适。

做完告诉我对比的感受，我们就开始规划项目 1 的最小版本：FastAPI 接口加 SSE 流式，把 `updates` 里的每一步推给前端。


对，你已经看出关键差别了：`updates` 每一步只给"这一步新增了什么"，所以能直接拿来展示步骤，这正是项目 1 前端要的数据。LangGraph 核心这一块走通了，可以开始项目 1。

**项目 1 最小版本（MVP）**，只做三件事：
1. **后端**：FastAPI 一个 `/chat` 接口，把 `agent.stream(..., stream_mode="updates")` 的每一步，用 SSE 推给前端。
2. **前端**：一个 Vue 聊天页，实时显示"调用了什么工具 → 工具返回了什么 → 最终回答"。
3. **会话**：前端生成一个 `thread_id`，每次请求带上，保证多轮对话。

**第一步先写后端（约 1 小时）**，骨架如下，你先读懂每一行再写：

```python
import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from memory_agent import agent        # 复用你写好的图

app = FastAPI()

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
                for msg in update["messages"]:
                    if node == "llm_call" and msg.tool_calls:
                        yield sse({"type": "tool_call",
                                   "calls": [{"name": c["name"], "args": c["args"]} for c in msg.tool_calls]})
                    elif node == "llm_call":
                        yield sse({"type": "answer", "content": msg.content})
                    else:
                        yield sse({"type": "tool_result", "content": msg.content})
        yield sse({"type": "done"})
    return StreamingResponse(gen(), media_type="text/event-stream")
```

**几点说明**
- SSE 的格式是每条消息以 `data: ...` 开头，**以两个换行结尾**，这是协议要求。
- 这里 `from memory_agent import agent` 能直接用，是因为你的运行代码在 `if __name__ == "__main__":` 里面，导入时不会执行。
- 运行：`uvicorn main:app --reload`，用 FastAPI 自带的 `/docs` 页面试，或用 `curl -N` 看流式输出。
- **前端提醒**：浏览器自带的 `EventSource` 只支持 GET，你这个是 POST，要用 `fetch` 读 `response.body` 的流来解析。这块你是前端，应该比后端更熟。

**先别管**：数据库存档、登录、漂亮样式、逐字输出，这些都放后面。

写完后，用 `curl` 或 `/docs` 测一次，把看到的输出贴给我，我帮你确认格式对不对，再做前端页面。




好，就平铺。`uv init myproj` 默认就是这种结构，不用改。

**现在做这几步**

1. **准备文件**：把 `memory_agent.py` 复制一份，改名 `graph.py`，放在项目根目录。里面的 `if __name__ == "__main__":` 测试代码可以留着，导入时不会执行。
2. **安装依赖**：
   ```
   uv add fastapi uvicorn langgraph langchain-deepseek langchain-core python-dotenv
   ```
   如果之前已经用 pip 装过，在 uv 项目里还是要用 `uv add` 重新装一次，这样依赖会记录进 `pyproject.toml`。
3. **改写 `main.py`**：`uv init` 自带的 `main.py` 里有个示例函数，把里面的内容全部替换成我上一条给你的 FastAPI 代码，导入那一行写 `from graph import agent`。
4. **`.env`**：放在项目根目录，里面是 `DEEPSEEK_API_KEY=...`。
5. **启动**：
   ```
   uv run uvicorn main:app --reload
   ```
6. **测试**：浏览器打开 `http://127.0.0.1:8000/docs`，找到 `/chat`，点 Try it out，填入：
   ```json
   {"message": "北京天气怎么样", "thread_id": "t1"}
   ```
   `/docs` 页面对流式输出的展示不一定好，更直观的是新开一个终端，用 curl 看（Windows PowerShell 里 `curl` 是别名，建议用 `curl.exe`）：
   ```
   curl.exe -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d "{\"message\":\"北京天气怎么样\",\"thread_id\":\"t1\"}"
   ```
   PowerShell 里引号转义比较麻烦，不行的话告诉我，我换一种测试方式。

**期望看到**，依次出现：
```
data: {"type": "tool_call", ...}
data: {"type": "tool_result", ...}
data: {"type": "answer", ...}
data: {"type": "done"}
```

跑通后，再用同一个 `thread_id` 问一句"那上海呢"，确认会话是连续的。出了报错或输出长得不一样，把内容贴给我。




对，你已经看出关键差别了：`updates` 每一步只给"这一步新增了什么"，所以能直接拿来展示步骤，这正是项目 1 前端要的数据。LangGraph 核心这一块走通了，可以开始项目 1。

**项目 1 最小版本（MVP）**，只做三件事：
1. **后端**：FastAPI 一个 `/chat` 接口，把 `agent.stream(..., stream_mode="updates")` 的每一步，用 SSE 推给前端。
2. **前端**：一个 Vue 聊天页，实时显示"调用了什么工具 → 工具返回了什么 → 最终回答"。
3. **会话**：前端生成一个 `thread_id`，每次请求带上，保证多轮对话。

**第一步先写后端（约 1 小时）**，骨架如下，你先读懂每一行再写：

```python
import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from memory_agent import agent        # 复用你写好的图

app = FastAPI()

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
                for msg in update["messages"]:
                    if node == "llm_call" and msg.tool_calls:
                        yield sse({"type": "tool_call",
                                   "calls": [{"name": c["name"], "args": c["args"]} for c in msg.tool_calls]})
                    elif node == "llm_call":
                        yield sse({"type": "answer", "content": msg.content})
                    else:
                        yield sse({"type": "tool_result", "content": msg.content})
        yield sse({"type": "done"})
    return StreamingResponse(gen(), media_type="text/event-stream")
```

**几点说明**
- SSE 的格式是每条消息以 `data: ...` 开头，**以两个换行结尾**，这是协议要求。
- 这里 `from memory_agent import agent` 能直接用，是因为你的运行代码在 `if __name__ == "__main__":` 里面，导入时不会执行。
- 运行：`uvicorn main:app --reload`，用 FastAPI 自带的 `/docs` 页面试，或用 `curl -N` 看流式输出。
- **前端提醒**：浏览器自带的 `EventSource` 只支持 GET，你这个是 POST，要用 `fetch` 读 `response.body` 的流来解析。这块你是前端，应该比后端更熟。

**先别管**：数据库存档、登录、漂亮样式、逐字输出，这些都放后面。

写完后，用 `curl` 或 `/docs` 测一次，把看到的输出贴给我，我帮你确认格式对不对，再做前端页面。

uv add fastapi uvicorn langgraph langchain-deepseek langchain-core python-dotenv
uv run uvicorn main:app --reload


先把思路讲清楚，再做实验。

**要解决的问题**
你的 `llm_call` 每次都把 State 里**全部**历史发给模型，对话越长，每次越贵、越慢，还容易丢重点。办法是**只发一部分**，存档里的完整历史不动。

**最简单的办法：只保留最近 K 轮**
一"轮"从一条 `HumanMessage` 开始，到下一条 `HumanMessage` 之前结束，里面可能有工具调用和工具结果。**按轮截，不按条数截**，能保证"AI 要调工具"和"工具结果"不会被拆开。这就是前面我问你的第一个问题：只留工具结果、丢掉对应的调用请求，接口会报错。

**1. 在 `graph.py` 里加一个函数**
```python
def last_k_turns(messages, k=3):
    """只保留最近 k 轮对话（从第 k 个最近的用户消息开始）"""
    human_idx = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(human_idx) <= k:
        return messages
    return messages[human_idx[-k]:]
```
`HumanMessage` 你已经导入过了。

**2. 改 `llm_call`**
```python
def llm_call(state: State):
    recent = last_k_turns(state["messages"], k=3)
    print("存档共", len(state["messages"]), "条，发给模型", len(recent), "条")
    msgs = [SystemMessage(content="你是一个简洁的助手，需要时调用工具。")] + recent
    response = model_with_tools.invoke(msgs)
    return {"messages": [response]}
```
注意：只改了"发给模型的那一份"，`return` 的新消息还是追加进存档，所以 `/history` 接口和页面还原不受影响。

**3. 实验（10 分钟）**
先把 `k` 临时改成 `2`，然后**新开一个对话**：
1. 说"我叫小明"
2. 问"北京天气怎么样"
3. 问"3 加 4 等于几"
4. 问"我叫什么名字"

观察终端里的打印：第 4 问时，存档有多少条、发给模型多少条？模型还记得"小明"吗？

**你会发现**：窗口外的内容模型就**真的看不到了**，会忘记名字。这就是窗口截断的代价。做完实验把 `k` 改回 `3` 或 `5`，并想一下两个问题：
1. 为什么只发最近 K 轮，存档里不能顺便删掉旧消息？（提示：你现在的 `operator.add` 和 `/history` 接口）
2. 如果想让模型即使在窗口外也记得"我叫小明"，有什么办法？

第二个问题的答案，就是下一步：**摘要压缩**，把窗口外的旧内容总结成几句话，放进 system 提示里。先把窗口截断做完，做完告诉我实验现象。




想法是对的：**旧摘要 + 刚滑出窗口的那一轮 → 新摘要**，这叫增量摘要，是常见做法，每次要总结的内容很短。要改的有两处：

**1. 切片下标写反了**
- `human_idx[-k]` 是**窗口的起点**（最近 k 轮里最早那轮的开头）。
- 刚滑出窗口的那一轮，从倒数第 k+1 个用户消息开始，到窗口起点结束：

```python
messages[human_idx[-(k+1)] : human_idx[-k]]
```
你写的 `human_idx[-k+1]` 是 `human_idx[-(k-1)]`，位置在窗口**里面**，起点比终点还靠后，切出来是空的。

用 k=2、4 个用户问题（T1 到 T4）验证：窗口是 T3、T4，刚滑出去的是 T2，也就是 `human_idx[-3]` 到 `human_idx[-2]`。

**2. `llm_call` 一次提问会被调用多次**
一次用户提问要经过"调模型 → 调工具 → 再调模型"，`llm_call` 会执行 2 次以上。如果摘要写在 `llm_call` 里，每次都会发现"有一轮滑出窗口"，同一轮被重复摘要进去。

**两个办法一起用：**
- **State 里再加一个 `summarized_idx: int`**，记录"已经摘要到存档的第几条"。每次只摘要 `messages[summarized_idx : human_idx[-k]]`，如果为空就跳过，摘要完把 `summarized_idx` 更新成 `human_idx[-k]`。这样重复调用不会重复摘要，历史里已经有很多条（比如你现在的 20 多条）时也能一次补上。
- **把摘要做成一个独立节点**，放在图的入口：
  ```
  START → summarize → llm_call →（有 tool_calls？）→ tool_node → 回到 llm_call
  ```
  工具循环回的是 `llm_call`，不经过 `summarize`，所以每次用户提问只摘要一次。这也是练习"节点各干一件事"的好机会。

**其他细节**
- State 加两个字段：`summary: str`、`summarized_idx: int`。它们没有 reducer，节点返回新值就是**覆盖**，正合适。第一次运行时它们不存在，读取用 `state.get("summary", "")`。
- 摘要节点要返回这两个字段的新值，`llm_call` 只负责把 `summary` 拼进 system 提示。
- 把要摘要的那段消息**先转成纯文字**再交给模型，比如每条写成 `用户：...`、`助手：...`、`工具结果：...`。直接塞带 `tool_calls` 的原始消息，可能因为调用没有对应结果而被接口拒绝。
- 摘要提示词要写明：**合并旧摘要和新内容，保留用户的姓名、偏好和重要事实**，几句话即可。

**验收**：`k=2`，新对话里说"我叫小明"，再聊 3 到 4 轮别的，最后问"我叫什么名字"，模型应该答得出来，因为名字在摘要里。同时打印 `summary`，看它有没有包含"小明"。

先按这个设计自己写，写完把代码贴给我，我帮你看。想先看一眼骨架的话告诉我。



摘要已经在工作，"小明"也保住了，上下文管理这一项做通了。看你的终端输出，我有三点观察。

**1. 摘要在慢慢"走样"，值得现在就修**
- 第 1 次：`用户自称小明`，信息准确。
- 第 2 次：`小明曾获助手表示可帮忙查天气…`，已经变成含糊的句子，**"用户自称小明"被稀释了**。
- 第 3 次：`助手曾告知小明可帮忙…`，加上山东的面积、人口、东明县的历史，**摘要在变长，而且塞满了助手自己的百科回答**。

原因是摘要每次都在"旧摘要 + 新内容"上重写，模型倾向于把新内容当重点。对话再长，用户的姓名、偏好这类关键事实可能被挤掉。

**改法：把摘要分成两部分，提示词里写明优先级**
```
1. 【用户信息】：用户的姓名、偏好、身份、明确提出的要求。这一部分只增不删，除非用户自己更正。
2. 【对话要点】：不超过 3 句。助手自己给出的百科内容、可以重新查到的数据，不要写进来。
总长度控制在 200 字以内。
```
这样即使后面聊了很多，"用户叫小明"也稳稳留在第一部分。改完用长一点的对话再测一次，对比摘要是否还在变长。

**2. 代价**：窗口一滑出，每次提问就多调用一次模型来写摘要，延迟和成本都会增加。现在不用管，但这是真实取舍，面试时能讲："摘要压缩用额外一次调用换更长的有效记忆"。可优化的方向是攒够一批再摘要，不是每轮都做。

**3. 把这一块提交**
`git add .`、`git commit`、`git push`，提交信息可以写"add history window and summary compression"。

**接下来做 B：逐字输出（约 1 小时）**
现在最终回答是整段一次性出现。目标是让它像打字机一样一个字一个字出现。

**后端思路**
- `stream` 同时开两种模式：`stream_mode=["updates", "messages"]`。传列表后，每次迭代拿到的是 `(模式名, 数据)` 的二元组。
- `updates` 照旧，用来发"调用、返回"这些步骤。
- `messages` 返回 `(消息片段, 元数据)`，每个 token 一条。元数据里有产生它的节点名，我印象中字段是 `langgraph_node`，打印出来核对。
- **一定要按节点过滤**，只处理 `llm_call` 产生的片段。否则 `llm_compress` 写摘要时的 token 也会推到页面上，你的摘要会出现在聊天里。
- 取出片段的 `content`，非空就发一个新类型的事件：`{"type": "token", "content": ...}`。

**前端思路**
- 收到 `token` 就 `turn.answer += ev.content`。
- 最终的 `answer` 事件仍然保留，用来覆盖成完整文本，保证和存档一致。

**先自己想两个问题**
1. 调用工具那一轮，模型返回的消息 `content` 往往是空的，这时 `token` 事件会发生什么？需要处理吗？
2. 最后既有逐字的 `token`，又有整段的 `answer`，页面上会不会显示两遍？

**一个不确定的点**：`llm_call` 里我们用的是 `model_with_tools.invoke(...)`，不是 `stream`。我印象中 LangGraph 在 Python 3.11 及以上能自动抓到节点内部模型的 token，你的版本是 3.12，应该可以。如果跑起来一个 token 都收不到，去官方文档搜 streaming LLM tokens，或者把现象发我。

先改摘要提示词、提交代码，再开始 B。写好后端部分，贴给我看。



后端写对了，你的观察也对：

- **只有 `llm_call` 产生 token**。`tool_node` 只是执行函数，不调模型，所以没有 token；`llm_compress` 虽然调了模型，但被你的 `node_name == "llm_call"` 过滤掉了，摘要不会漏到聊天里。
- **`updates` 和 `messages` 各管一摊**：步骤（调用、返回）走 `updates`，回答的逐字走 `messages`。
- 第 4 轮触发压缩也对，窗口是 3 轮，第 4 个问题才会有内容滑出去。

**回答我上次留的两个问题**
1. 工具调用那一轮的 `content` 通常是空字符串，`if msg.content` 把它过滤了，所以没有 token 事件，不用处理。
2. 页面不会显示两遍：你前端 `answer` 事件用的是 `turn.answer = ev.content`，是**覆盖**，token 追加的内容会被完整文本替换，结果一致。

**有两处值得再改**

**1. 工具调用前如果模型先说了一句话，会残留在回答里**
有时模型调用工具前会先输出一句"我来查一下"。这句话会作为 `token` 追加进 `turn.answer`，工具返回后第二次 `llm_call` 的 token 又接在后面，最终回答前面会多出一段。`answer` 事件最后会覆盖，所以只是过程中显示错乱。在前端 `tool_call` 分支里清空一下：
```js
if (ev.type === "tool_call") {
  turn.answer = "";   // 清掉工具调用前的临时文字
  ...
}
```

**2. 出错时前端没有反馈**
`gen()` 里如果抛出异常（比如递归超限、模型接口出错），流会直接断掉，页面一直"思考中"。包一层：

```python
def gen():
    try:
        ...原有循环...
    except GraphRecursionError:
        yield sse({"type": "error", "content": "任务步骤太多，已停止"})
    except Exception as e:
        yield sse({"type": "error", "content": f"服务出错：{e}"})
    yield sse({"type": "done"})
```
前端加一个分支：`else if (ev.type === "error") turn.error = ev.content;`。需要在 `main.py` 里导入 `GraphRecursionError`。

**收尾提交**
把 `print(msg.content, end="")`、`print(f"toolfanhui:...")` 这类调试打印删掉，然后：
```
git add .
git commit -m "add summary compression and token streaming"
git push
```
顺便把 README 补上：项目介绍、环境要求（uv、Node.js）、后端和前端启动命令、`.env` 怎么建，再加一个不含真实 Key 的 `.env.example`。

**项目 1 到这里就完成了**，面试能讲的点有：LangGraph 状态图、工具异常和结果截断、SQLite 持久化、窗口加摘要的上下文管理、SSE 步骤加 token 双流。

**下一步：项目 2，RAG（金融文档问答）**
先读，不写代码：
1. ai-agent-book 第 3 章的 RAG 基础部分
2. All-in-RAG 前几章：文档切分、Embedding、向量库、检索

读的时候想三个问题：
- RAG 和你刚做的"摘要记忆"，各自解决什么问题？
- 文档为什么要切成块，切得太大、太小分别会怎样？
- Embedding 是什么，和你前面学的 Attention 里的向量有什么关系？

读完用自己的话回来告诉我。