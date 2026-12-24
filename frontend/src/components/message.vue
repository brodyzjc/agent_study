<script setup>
import { ref, nextTick } from "vue";
import { onMounted } from "vue";

const API = "http://127.0.0.1:8000/chat";

// const threadId = ref(crypto.randomUUID());
const threadId = ref(localStorage.getItem("threadId") || crypto.randomUUID());
localStorage.setItem("threadId", threadId.value);
const input = ref("");
const sending = ref(false);
const turns = ref([]); // 每一轮：{ question, steps: [], answer, error }
const listEl = ref(null);

onMounted(async()=>{
    try{
        const res =await fetch(`http://127.0.0.1:8000/history/${threadId.value}`)
        if(res.ok){
            turns.value =(await res.json()).turns
            scrollDown()
        }
    }catch(e){
        console.log("报错:",e)
    }
})

async function scrollDown() {
  await nextTick();
  if (listEl.value) listEl.value.scrollTop = listEl.value.scrollHeight;
}

// 用 fetch 读 SSE 流（EventSource 只支持 GET，这里是 POST）
async function streamChat(message, onEvent) {
  const res = await fetch(API, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, thread_id: threadId.value }),
  });
  if (!res.ok) throw new Error(`请求失败：HTTP ${res.status}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const parts = buf.split("\n\n"); // 一个事件以两个换行结尾
    buf = parts.pop(); // 最后一段可能不完整，留到下次
    for (const p of parts) {
      if (p.startsWith("data: ")) onEvent(JSON.parse(p.slice(6)));
    }
  }
}

async function send() {
  const text = input.value.trim();
  if (!text || sending.value) return;
  input.value = "";
  sending.value = true;

  turns.value.push({ question: text, steps: [], answer: "", error: "" });
  const turn = turns.value[turns.value.length - 1]; // 取响应式对象
  scrollDown();

  try {
    await streamChat(text, (ev) => {
      if (ev.type === "tool_call") {
        turn.answer = ""  //清理掉工具调用前的临时回答
        for (const c of ev.calls) {
          turn.steps.push({
            kind: "call",
            text: `调用 ${c.name}(${JSON.stringify(c.args)})`,
          });
        }
      } else if (ev.type === "tool_result") {
        turn.steps.push({ kind: "result", text: `返回：${ev.content}` });
      } else if (ev.type === "answer") {
        turn.answer = ev.content;
      } else if (ev.type === "token"){
        turn.answer += ev.content;
      } else if(ev.type === "error"){
        turn.error = ev.content;
      }
      scrollDown();
    });
  } catch (e) {
    turn.error = `出错了：${e.message}。请确认后端已启动（${API}）。`;
  } finally {
    sending.value = false;
    scrollDown();
  }
}

function newChat() {
  if (sending.value) return;
//   threadId.value = crypto.randomUUID();
  threadId.value = crypto.randomUUID();
  localStorage.setItem("threadId", threadId.value);
  turns.value = [];
}
</script>

<template>
  <div class="app">
    <header>
      <h1>Agent 助手</h1>
      <button class="ghost" :disabled="sending" @click="newChat">新对话</button>
    </header>

    <main ref="listEl">
      <p v-if="!turns.length" class="empty">
        试试问：北京天气怎么样？或者：3 加 4 等于几？
      </p>

      <section v-for="(t, i) in turns" :key="i" class="turn">
        <div class="q">{{ t.question }}</div>

        <ul v-if="t.steps.length" class="steps">
          <li v-for="(s, j) in t.steps" :key="j" :class="s.kind">
            {{ s.text }}
          </li>
        </ul>

        <div v-if="t.answer" class="a">{{ t.answer }}</div>
        <div v-else-if="!t.error && sending && i === turns.length - 1" class="wait">
          思考中…
        </div>
        <div v-if="t.error" class="err">{{ t.error }}</div>
      </section>
    </main>

    <footer>
      <input
        v-model="input"
        :disabled="sending"
        placeholder="输入问题，按回车发送"
        @keydown.enter="send"
      />
      <button :disabled="sending || !input.trim()" @click="send">发送</button>
    </footer>
  </div>
</template>

<style>
:root {
  --bg: #fafaf8;
  --panel: #ffffff;
  --text: #1f2328;
  --muted: #6b7280;
  --line: #e2e2dc;
  --accent: #2f5bd8;
  --call: #8a5a00;
  --call-bg: #fff6e0;
  --result: #0f6b4f;
  --result-bg: #e8f6ef;
  --err: #b42318;
  color-scheme: light dark;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #16181c;
    --panel: #1f2227;
    --text: #e8eaed;
    --muted: #9aa0a6;
    --line: #30343b;
    --accent: #7f9cf5;
    --call: #f0c674;
    --call-bg: #3a3220;
    --result: #7fd4b0;
    --result-bg: #1d3329;
    --err: #ff8a80;
  }
}

* { box-sizing: border-box; }
html, body, #app { height: 100%; margin: 0; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif;
  line-height: 1.6;
}

.app {
  max-width: 760px;
  height: 100%;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  background: var(--panel);
  border-left: 1px solid var(--line);
  border-right: 1px solid var(--line);
}

header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 14px 20px;
  border-bottom: 1px solid var(--line);
}
header h1 { margin: 0; font-size: 18px; }

main { flex: 1; overflow-y: auto; padding: 20px; }
.empty { color: var(--muted); text-align: center; margin-top: 60px; }

.turn { margin-bottom: 24px; }
.q {
  display: inline-block;
  max-width: 85%;
  padding: 8px 14px;
  background: var(--accent);
  color: #fff;
  border-radius: 14px 14px 4px 14px;
  margin-left: auto;
  display: block;
  width: fit-content;
}

.steps {
  list-style: none;
  margin: 10px 0 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.steps li {
  font-size: 13px;
  padding: 6px 10px;
  border-radius: 8px;
  word-break: break-all;
}
.steps li.call { color: var(--call); background: var(--call-bg); }
.steps li.result { color: var(--result); background: var(--result-bg); }

.a { margin-top: 10px; white-space: pre-wrap; }
.wait { margin-top: 10px; color: var(--muted); }
.err { margin-top: 10px; color: var(--err); }

footer {
  display: flex;
  gap: 10px;
  padding: 14px 20px;
  border-top: 1px solid var(--line);
}
footer input {
  flex: 1;
  padding: 10px 12px;
  font-size: 15px;
  color: var(--text);
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 8px;
}
footer input:focus-visible,
button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

button {
  padding: 10px 18px;
  font-size: 15px;
  color: #fff;
  background: var(--accent);
  border: none;
  border-radius: 8px;
  cursor: pointer;
}
button:disabled { opacity: 0.5; cursor: not-allowed; }
button.ghost {
  color: var(--text);
  background: transparent;
  border: 1px solid var(--line);
  padding: 6px 12px;
  font-size: 14px;
}
</style>
