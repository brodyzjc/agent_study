from graph import agent

config = {"configurable": {"thread_id": "bbfbf81f-0748-472c-a2c2-d769f690f5c6"}}
state = agent.get_state(config)

for m in state.values["messages"]:
    print(type(m).__name__, "|", m.content)


# 查id
# import os
# import sqlite3

# db_path = os.path.abspath("checkpoints.db")
# print("数据库路径：", db_path)

# conn = sqlite3.connect(db_path)
# rows = conn.execute("select distinct thread_id from checkpoints").fetchall()
# print("库里实际有的 thread_id：", rows)

# 排查
# from graph import agent, conn

# tid = "bbfbf81f-0748-472c-a2c2-d769f690f5c6"
# config = {"configurable": {"thread_id": tid}}

# print("1. agent 连的库：", conn.execute("PRAGMA database_list").fetchall())
# print("2. 该会话存档行数：", conn.execute(
#     "select count(*) from checkpoints where thread_id=?", (tid,)).fetchone())
# print("3. thread_id 长度：", len(tid), "| 首尾是否有空格：", tid != tid.strip())

# state = agent.get_state(config)
# print("4. values 的键：", list(state.values.keys()))
# print("5. config：", state.config)

# history = list(agent.get_state_history(config))
# print("6. 历史存档数：", len(history))

# for m in state.values["messages"]:
#     print(type(m).__name__, "|", m.content)