# AI 影子评审圆桌

## 已跑通
- `roundtable-v2.html`：单文件前端，输入议题 → 10 位专家围桌发言 → 点「整合结论」出 PMO 整合。
- `server.mjs`：本地编排服务器（零依赖 Node 18+），真实 LLM 专家 + PMO 整合，前端只显示对话。

## 启动真实 LLM 模式
```bash
cd ~/Desktop/树根互联/AI影子评审圆桌
LLM_API_URL=https://api.deepseek.com/v1/chat/completions \
LLM_API_KEY=你的key \
LLM_MODEL=deepseek-chat \
node server.mjs
```
然后浏览器打开 http://localhost:8787/

不启动 server 时，直接双击 `roundtable-v2.html` 走本地仿真模式（用于看交互）。

## 可选：Web Search
```bash
SEARCH_API_URL=你的搜索API地址 \
SEARCH_API_KEY=你的搜索key \
node server.mjs
```
配置后，每位专家发言前会把最新检索结果注入其 prompt。

## 文件
- `roundtable-v2.html` — 前端（输入框 + 圆桌交互 + 整合按钮）
- `server.mjs` — 后端编排器（10 专家 + PMO）
- `pilot-2experts.html` — 早期 2 专家小样（内容已融入 v2）
- `target-dossier.md` — 三一数采靶子材料包
