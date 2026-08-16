// AI 影子评审圆桌 · 自由讨论编排服务器 v5（零依赖，Node 18+）
// 用法：
//   LLM_API_URL=https://api.deepseek.com/v1/chat/completions \
//   LLM_API_KEY=sk-xxx \
//   LLM_MODEL=deepseek-chat \
//   node server.mjs
// 然后浏览器打开 http://localhost:8787/
//
// v5 在 v4 基础上新增：
// - 指向式对话：intent 输出 target（内部 id 归一化为姓名），同轮串行发言，后说者可见先说者
// - 逐条重复拦截：每条发言与「历史 + 同轮前几位」做相似度检测，≥0.65 只跳过撞车的人
// - 空条件票单列「条件缺失待人工复核」，不计入附条件通过；票数由代码统计
// - 数字锚定全链路：轮次纪要 / 一页纸 / 分歧 / 终版总览统一检测、重试、替换「待验证」
// - 手动结束讨论（POST /api/stop）+ 90s LLM 超时与重试
//
// v4 在 v3 基础上新增：
// - PMO 禁发观点/禁编数字；所有 agent 数字带来源（无来源标「估算/待验证」）
// - 发言清洗「我没有新增内容/仅提醒/仅强调/仅补充」前缀；意图检查禁止此类假沉默
// - 票数与票型由代码确定性统计，LLM 不再数票（只归纳条件）
// - 总结页终版总览（decision_path / merged_conditions / merged_red_lines / next_steps）
// - 德尔菲-lite：未关闭点优先反馈 + 共识前最终确认轮 + 少数派理由进入分歧清单
// - 投票缺字段自动重试 + 兜底标记
// - 一页纸输出为固定分段的纯文本

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = process.env.PORT || 8787;
const LLM_API_URL = process.env.LLM_API_URL;
const LLM_API_KEY = process.env.LLM_API_KEY;
const LLM_MODEL = process.env.LLM_MODEL || 'deepseek-chat';
const SEARCH_API_URL = process.env.SEARCH_API_URL; // 可选
const SEARCH_API_KEY = process.env.SEARCH_API_KEY;
const MAX_ROUNDS = 50;
const TEMPERATURE = 0.4;
const DUP_SIMILARITY = 0.65;

const NUM_RULE = '数字纪律：任何具体数字必须带来源或依据；没有来源就标注「估算/待验证」；给不出依据时只给区间并说明假设。禁止编造数字。';
const PMO_RULE = '你是项目经理：负责路由、控场、记录与整合。你不发表技术/商业观点，不给专家预设答案，不投票。';

const SESSIONS_DIR = path.join(__dirname, 'sessions');
fs.mkdirSync(SESSIONS_DIR, { recursive: true });

const sessions = new Map();

function loadExpertConfig() {
  const raw = JSON.parse(fs.readFileSync(path.join(__dirname, 'experts.json'), 'utf8'));
  const experts = raw.map(e => ({
    ...e,
    role: `你是${e.name}。身份：${e.identity}。你只管：${(e.manage || []).join('；')}。你不管（不要替其他专家发言）：${(e.notManage || []).join('；')}。你的评分卡（判断对错的标准）：${(e.scorecard || []).map((s, i) => `${i + 1}. ${s}`).join('；')}。红线：${e.redline}。说话口吻：${e.tone}。`
  }));
  const route = experts.map(e => ({ ids: [e.id], kw: (e.routeKeywords || []).map(k => String(k).toLowerCase()) }));
  return { experts, route };
}

const EXPERT_CONFIG = loadExpertConfig();
const EXPERTS = EXPERT_CONFIG.experts;
const EXPERT_MAP = Object.fromEntries(EXPERTS.map(e => [e.id, e]));
const ROUTE_KEYWORDS = EXPERT_CONFIG.route;

// ---------- 会话持久化 ----------

function sessionFile(id) { return path.join(SESSIONS_DIR, `${id}.json`); }

function persistSession(session) {
  try {
    const tmp = sessionFile(session.id) + '.tmp';
    fs.writeFileSync(tmp, JSON.stringify(session, null, 2));
    fs.renameSync(tmp, sessionFile(session.id));
  } catch (e) {
    console.error('persist session failed:', e.message);
  }
}

function deleteSessionFile(id) {
  try { fs.unlinkSync(sessionFile(id)); } catch {}
}

function loadSessions() {
  let files = [];
  try { files = fs.readdirSync(SESSIONS_DIR); } catch { return; }
  for (const f of files) {
    if (!f.endsWith('.json')) continue;
    try {
      const s = JSON.parse(fs.readFileSync(path.join(SESSIONS_DIR, f), 'utf8'));
      if (s && s.id && Array.isArray(s.convo) && Array.isArray(s.rounds)) sessions.set(s.id, s);
    } catch {}
  }
}

function createSession(topic) {
  const id = crypto.randomUUID();
  const session = {
    id,
    topic,
    createdAt: Date.now(),
    convo: [],
    rounds: [],
    overall: null,
    stopRequested: false
  };
  sessions.set(id, session);
  persistSession(session);
  return session;
}

function publicSummaries(session) {
  return session.rounds.filter(r => r.pmo).map(r => ({ question: r.question, votes: r.votes, pmo: r.pmo }));
}

function pendingRoundIndexes(session) {
  return session.rounds.map((r, i) => (r.pmo ? null : i)).filter(i => i !== null);
}

// ---------- LLM 基础 ----------

async function llmChat(system, user, maxTokens = 300, jsonMode = false, attempt = 1) {
  if (!LLM_API_KEY) throw new Error('LLM_API_KEY 未配置');
  const body = {
    model: LLM_MODEL,
    messages: [{ role: 'system', content: system }, { role: 'user', content: user }],
    temperature: TEMPERATURE
  };
  if (maxTokens) body.max_tokens = maxTokens;
  if (jsonMode) body.response_format = { type: 'json_object' };
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 90000); // 90s 超时，防挂死
  try {
    const res = await fetch(LLM_API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${LLM_API_KEY}` },
      body: JSON.stringify(body),
      signal: controller.signal
    });
    if (!res.ok) throw new Error(`LLM API ${res.status}: ${await res.text()}`);
    const data = await res.json();
    return data.choices?.[0]?.message?.content || '';
  } catch (e) {
    const retryable = e.name === 'AbortError' || /fetch failed|network|ECONN/i.test(String(e && e.message || e));
    if (attempt < 2 && retryable) {
      return llmChat(system, user, maxTokens, jsonMode, attempt + 1);
    }
    throw new Error(e.name === 'AbortError' ? 'LLM 请求超时（90s），请重试' : String(e && e.message || e));
  } finally {
    clearTimeout(timer);
  }
}

function parseJson(text) {
  try { return JSON.parse(text); } catch {}
  const cleaned = String(text || '').replace(/```json/gi, '').replace(/```/g, '').trim();
  const mo = cleaned.match(/\{[\s\S]*\}/);
  if (mo) { try { return JSON.parse(mo[0]); } catch {} }
  const ma = cleaned.match(/\[[\s\S]*\]/);
  if (ma) { try { return JSON.parse(ma[0]); } catch {} }
  return null;
}

function pushAndPersist(session, msg) {
  session.convo.push(msg);
  persistSession(session);
}

function convoText(convo) {
  return convo.map(m => `${m.speaker}${m.target ? `（回应 ${m.target}）` : ''}：${m.text}`).join('\n');
}

function textSimilarity(a, b) {
  const grams = s => {
    const t = String(s || '').replace(/[^\u4e00-\u9fa5a-zA-Z0-9]/g, '');
    const set = new Set();
    for (let i = 0; i < t.length - 1; i++) set.add(t.slice(i, i + 2));
    return set;
  };
  const A = grams(a), B = grams(b);
  if (!A.size || !B.size) return 0;
  let n = 0;
  for (const x of A) if (B.has(x)) n++;
  return n / (A.size + B.size - n);
}

function cleanSpeech(text) {
  let t = String(text || '').trim();
  // 剥离正文开头的"XX专家："串台词
  t = t.replace(/^[^：:\n]{1,20}?专家[：:]\s*/, '');
  // 剥离"我没有新增内容。仅提醒/仅强调/仅补充："这类假沉默前缀
  for (let i = 0; i < 3; i++) {
    const next = t.replace(/^((我(?:没有|无)新增内容)[。，：:、]?\s*|(?:仅|只是)(?:提醒|强调|补充|说明|问)[：:]\s*)+/, '');
    if (next === t) break;
    t = next;
  }
  return t.trim();
}

async function webSearch(topic) {
  if (!SEARCH_API_URL || !SEARCH_API_KEY) return null;
  try {
    const res = await fetch(SEARCH_API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${SEARCH_API_KEY}` },
      body: JSON.stringify({ query: topic })
    });
    if (!res.ok) return null;
    return await res.json();
  } catch { return null; }
}

// ---------- 分层记忆 ----------

function contextForRound(session, roundIndex, useEnd = false) {
  const parts = [`议题：${session.topic}`];
  const notes = [];
  for (let i = 0; i < roundIndex; i++) {
    const r = session.rounds[i];
    if (!r || !r.note) continue;
    const q = r.question === session.topic ? '原始议题' : r.question;
    const open = (r.note.open_points && r.note.open_points.length)
      ? (' 未关闭：' + r.note.open_points.join('；')) : '';
    notes.push(`第${i + 1}轮（${q}）纪要：${r.note.summary}${open}`);
  }
  if (notes.length) parts.push('此前各轮纪要：\n' + notes.join('\n'));
  const r = session.rounds[roundIndex];
  const slice = useEnd ? session.convo.slice(r.start, r.end) : session.convo.slice(r.start);
  parts.push('本轮讨论完整记录：\n' + convoText(slice));
  return parts.join('\n\n');
}

function routeExperts(text) {
  const t = String(text || '').toLowerCase();
  const ids = new Set();
  for (const rule of ROUTE_KEYWORDS) {
    if (rule.kw.some(k => t.includes(k))) rule.ids.forEach(id => ids.add(id));
  }
  return ids.size ? [...ids] : null;
}

// ---------- Prompt 函数 ----------

async function pmoOpening(topic) {
  const system = `${PMO_RULE} 用不超过80字重述议题，并宣布讨论规则：大家自由发言，相关就说话，不相关或没新意见就沉默；有不同意见直接提；可以互相回答。只做重述和宣布规则，不要给建议，不要出现任何数字。`;
  const text = await llmChat(system, `议题：${topic}`, 120, false);
  return text.trim();
}

async function pmoFollowupOpening(question) {
  const system = `${PMO_RULE} 这是同一场圆桌讨论的补充环节。第一句必须完整重述这个新问题（原样包含问题的关键词），然后宣布：基于此前全部讨论继续，相关就说话，不相关或没新意见就沉默；有不同意见直接提。只重述问题并宣布规则，不提供方案建议、不给出任何数字、不替专家回答。禁止输出「（沉默）」或「无新意见」这类内容。不超过90字。`;
  const text = await llmChat(system, `新问题：${question}`, 160, false);
  const cleaned = text.trim();
  // 代码级兜底：开场必须包含问题的核心关键词，否则用固定模板，防止模型只讲规则不复述问题
  const probe = question.replace(/[？?。，,、\s]/g, '').slice(0, Math.min(10, question.length));
  const keyProbe = probe.slice(0, Math.min(6, probe.length));
  const containsQuestion = keyProbe.length >= 2 ? cleaned.includes(keyProbe) : false;
  const qClean = question.replace(/[。？?！!、，,\s]+$/, ''); // 避免模板拼出「？。」双标点
  if (cleaned.length < 20 || /^[（(]?沉默[）)]?$/.test(cleaned) || !containsQuestion) {
    return `新问题：${qClean}。请大家基于此前全部讨论继续，相关就说话，不相关或没新意见就沉默，有不同意见直接提。`;
  }
  return cleaned;
}

async function intentBatchCheck(expertPool, topic, contextText, round, isFollowup, lastSpeakerNames, mode = 'normal') {
  const roster = expertPool.map(ex => `${ex.id} ${ex.name}：${ex.role}`).join('\n');
  const firstRoundBias = (round === 1)
    ? (isFollowup
      ? '这是本轮补充讨论的第 1 轮。你已经看过此前各轮纪要。如果这个新问题与你的领域相关，默认发言，给出针对新问题的专业判断。注意：如果补充内容是一句判断或反馈而不是问句（例如「时间太长了」「成本太高」），相关专家必须直接给出评估或应对建议，不要等一个问句。'
      : '这是第 1 轮讨论，还没有任何人发言。如果议题与你的领域相关，默认发言，给出你的初步专业判断。')
    : `这是第 ${round} 轮讨论。只有在以下情况才发言：
1. 你有尚未被说过的实质补充、专业判断或不同意见；
2. 你发现风险/反对点，且还没人提；
3. 有人向你提问，或你能回答别人刚提出的问题；
4. 你能把讨论往前推一步。
如果内容已被说透、与你无关、只是复述或换说法，就保持沉默。`;
  const rescueLine = '这是一次全量复核：刚才被征询的相关专家都选择沉默。请以最严格标准复查每位专家——只有确有被遗漏的实质内容（新视角、新风险、被漏掉的方法组合）才 speak:true；换说法复述、总结共识都不算。';
  const confirmLine = '这是一次最终确认轮：请检查当前讨论形成的结论，是否还有必须提出的最终异议或关键遗漏。同意、复述、总结共识、补充措辞，全部保持沉默；只有确有实质异议或遗漏才 speak:true。';
  const modeLine = mode === 'rescue' ? rescueLine : (mode === 'confirm' ? confirmLine : firstRoundBias);
  const substantiveLine = `「未被说过的实质内容」判定（分层，不要一刀切）：
- 已被提及但未展开的观点，继续深入其实现方式/前提/边界/风险 = 实质内容，允许发言；
- 从不同领域视角看同一件事（例如工程实现 vs 验证方法 vs 成本口径），即使结论一致也算不同层面的实质补充；
- 已说透的结论换说法复述、总结已有共识 = 不是实质内容，必须 silence。`;
  const system = `你是一场圆桌自由讨论的主持人助理，负责判断谁该发言。下面是候选专家及其职责边界：
${roster}

硬性规则：
- 每位专家只能在自己的职责边界内发言；话题落到其他专家领域时一律 silence，禁止替其他专家发言。你的 point 必须落在你自己的「只管」清单内；即使你有想法，越界也必须 speak:false。
- 只有存在「尚未被说过的实质内容」时才 speak:true。复述、换说法、总结已有共识、把别人刚说的话重新包装，都不算新内容，一律 speak:false。
${substantiveLine}
- 没有实质增量时必须完全沉默，禁止用「我没有新增内容」「仅提醒」「仅强调」「仅补充」开头再发言。
- 如果要提的点里包含具体数字，但没有依据，就不要提该数字，或只给区间并标「估算/待验证」。
- 相关才说话；不相关、没新意见、已被说透就沉默。
- target 只填你真正在回应的专家姓名；回应项目经理/主持人、或没有特定对象时留空；不要默认填最后一位发言者。
- 如果你刚刚被某位专家直接回应或质疑，且你认为需要澄清、反驳或补充关键信息，优先发言；认为对方说对了、没有实质内容要加，就保持沉默。
- 如果多位专家可能说同一件事，只让能给出不同层面/不同领域增量的人 speak:true；同义观点只保留最相关的一位，避免两个人各说一遍几乎相同的话。
${lastSpeakerNames && mode !== 'confirm' ? `- 刚发过言的是：${lastSpeakerNames}。如果他们确实有未说完的内容、或突然想到新的实质内容，可以继续发言；但如果只是换说法重复，必须 speak:false。` : ''}
${modeLine}

输出 JSON 数组（不要输出任何其他文字）：
[{"id":"t1","speak":true或false,"point":"一句话要点，不超过20字","target":"回应对象姓名，没有就留空"}, ... 每位候选专家一条]`;
  const user = `当前议题：${topic}\n\n${contextText}\n\n现在这 ${expertPool.length} 位专家里，谁有必要发言？`;
  const text = await llmChat(system, user, 700, true);
  const arr = parseJson(text);
  return expertPool.map(ex => {
    const hit = (Array.isArray(arr) && arr.find(x => x.id === ex.id)) || {};
    const rawTarget = String(hit.target || '').trim();
    let target = EXPERT_MAP[rawTarget] ? EXPERT_MAP[rawTarget].name : rawTarget; // 模型可能填内部 id，归一化成姓名
    if (/项目经理|主持人/.test(target)) target = ''; // 回应主持人不算指向专家，留空
    return { id: ex.id, name: ex.name, speak: Boolean(hit.speak), point: hit.point || '', target };
  });
}

async function generateSpeech(expert, topic, contextText, target) {
  const system = `${expert.role}
你正在参加一场圆桌自由讨论。不要自我介绍，直接说观点。可以补充、反驳、回答问题、提出风险或建议。围绕当前对话继续说。
硬性规则：
1. 只在你自己的职责边界内发言；话题落入其他专家领域时不要展开，更不要替他们发言。
2. 别人已经说透的结论不要换说法重复；但允许继续深入：展开实现方式、前提、边界、风险，或从你的领域补一个不同层面，都算实质增量。
3. ${target ? `你本轮主要在回应：${target}。直接讲你的增量、纠正或反对，不要用「同意他」「我补充一点」「我完全同意」这类客套开头；反对可以明说「不认同他的观点」，其余情况直接进入内容。` : '你本轮没有指定回应对象。直接讲你的观点、风险或反对，不要用「同意XX专家」这类客套开头；有独立观点就说独立观点。'}
4. 禁止用「我没有新增内容」「仅提醒」「仅强调」「仅补充」开头再说话；不要把别人的名字写成「某某专家：」这种标题式开头。
5. ${NUM_RULE}
不超过90字。`;
  const user = `当前议题：${topic}\n\n${contextText}\n${target ? `\n你主要在回应：${target}` : ''}\n\n请发言：`;
  const text = await llmChat(system, user, 180, false);
  return cleanSpeech(text);
}

function voteBucket(v) {
  return v.needs_review ? 'review' : (v.verdict || 'conditional');
}

function verdictDistribution(votes) {
  const counts = {};
  votes.forEach(v => { const k = voteBucket(v); counts[k] = (counts[k] || 0) + 1; });
  const labels = { support: '支持', conditional: '附条件通过', reject: '反对', abstain: '弃权', review: '条件缺失待人工复核' };
  return Object.entries(counts).map(([k, n]) => `${n} 票${labels[k] || k}`).join('，') + `，共 ${votes.length} 票`;
}

function minorityReport(votes) {
  const counts = {};
  votes.forEach(v => { const k = voteBucket(v); counts[k] = (counts[k] || 0) + 1; });
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  if (entries.length <= 1) return '本场投票票型一致，无少数派。';
  const majority = entries[0][0];
  const minority = votes.filter(v => voteBucket(v) !== majority);
  const label = v => (v.needs_review ? '条件缺失待人工复核' : (v.verdict || 'conditional'));
  return minority.map(v => `${v.name}投「${label(v)}」，异议：${(v.objections || []).join('；') || '未说明'}`).join('\n');
}

async function finalVote(expert, topic, followup, contextText) {
  const system = `${expert.role}
讨论已结束。现在进行影子投票。基于完整对话记录，输出你的最终评审 JSON：
{"verdict":"support或conditional或reject或abstain","top_points":[""],"objections":[""],"conditions":[""],"red_lines":[""],"question_for_pmo":""}
要求：
- 每个数组至少 1 条；条件必须具体可复核；红线必须可执行；反对票必须写清什么条件下可重提。
- 只在你自己的职责边界内给条件，不要替其他专家开条件。
- ${NUM_RULE}`;
  const user = `当前议题：${topic}${followup ? `\n本轮补充问题：${followup}` : ''}\n\n${contextText}`;
  let text = await llmChat(system, user, 400, true);
  let parsed = parseJson(text);
  if (!parsed || !parsed.verdict) {
    text = await llmChat(system, user + '\n\n上次输出格式无效，请严格只输出 JSON 对象。', 400, true);
    parsed = parseJson(text);
  }
  parsed = parsed || {};
  const verdict = parsed.verdict || 'conditional';
  const needs = ['top_points', 'objections', 'conditions', 'red_lines'];
  const missing = needs.some(k => !Array.isArray(parsed[k]) || parsed[k].length === 0);
  if (missing) {
    const retryUser = user + `\n\n上次输出有数组为空。请结合你的职责边界和完整对话记录重新输出：
- conditions 至少 1 条「具体可复核」的条件（示例："在仿真环境中完成同步接口验证并输出验证报告"）；
- red_lines 至少 1 条「可执行」的红线（示例："未通过仿真验证前，禁止上实机测试"）；
- top_points 与 objections 各至少 1 条。
禁止输出空数组，禁止编造没有依据的数字。`;
    const text2 = await llmChat(system, retryUser, 500, true);
    const p2 = parseJson(text2);
    if (p2 && p2.verdict) parsed = p2;
  }
  const arr = k => (Array.isArray(parsed[k]) && parsed[k].length ? parsed[k].map(String) : ['未给出，待人工复核']);
  const missingArrays = needs.filter(k => !Array.isArray(parsed[k]) || parsed[k].length === 0);
  return {
    id: expert.id,
    name: expert.name,
    verdict,
    top_points: arr('top_points'),
    objections: arr('objections'),
    conditions: arr('conditions'),
    red_lines: arr('red_lines'),
    question_for_pmo: String(parsed.question_for_pmo || ''),
    needs_review: missingArrays.length > 0 // 空条件票不计入「附条件通过」，单列待人工复核
  };
}

function normalizeDisputes(items) {
  return (items || []).map(x => {
    if (typeof x === 'string') return x.trim();
    if (x && typeof x === 'object') {
      const parts = [x.point, x.topic, x.title, x.issue, x.question].find(v => typeof v === 'string' && v.trim());
      const reason = [x.reason, x.detail, x.against, x.for_, x.argument].find(v => typeof v === 'string' && v.trim());
      if (parts && reason) return `${parts}：${reason}`;
      if (parts) return parts;
      if (reason) return reason;
    }
    return '';
  }).filter(Boolean).slice(0, 3);
}

// ---------- 数字锚定：输出里的数字必须能在输入中找到，找不到视为编造 ----------

function numberTokens(text) {
  const tokens = new Set();
  const re = /\d+(?:\.\d+)?(?:万|亿|千|百|%|小时|个月|月|年|人|台|条|个|次|ms|cm|m)?/g;
  let m;
  while ((m = re.exec(String(text || '')))) {
    const t = m[0];
    if (/^\d{1,2}$/.test(t)) continue; // 跳过纯序号（1. 2. 3.）
    tokens.add(t);
  }
  return [...tokens];
}

function checkFabricatedNumbers(outputText, sourceText) {
  const allowed = new Set(numberTokens(sourceText));
  return numberTokens(outputText).filter(t => !allowed.has(t));
}

function scrubFabricatedNumbers(text, violations) {
  if (!violations || !violations.length) return String(text || '');
  let out = String(text || '');
  for (const v of violations) out = out.split(v).join('（待验证）');
  return out;
}

async function pmoIntegrate(topic, followup, contextText, votes) {
  const dist = verdictDistribution(votes);
  const minority = minorityReport(votes);
  const system = `${PMO_RULE}
基于完整对话和影子投票结果，输出 JSON：
{"disputes":["2-3个最大分歧，必须是字符串数组，每条格式为：争议点：双方理由"],"conditions_summary":"所有专家条件的归纳，不超过150字","one_pager":"投决会一页纸全文","brainstorm":["3个脑暴选项，必须是字符串数组"]}
规则：
- 票数不需要你数，用户输入里的「票数统计」是权威值，原样引用。
- conditions_summary 必须与票数统计一致：如果存在「条件缺失待人工复核」票，必须写明「另有 N 票条件缺失待人工复核」；禁止写「所有专家附条件通过」「全员附条件通过」这类与统计矛盾的说法。
- disputes 必须覆盖输入里的少数派异议（如有）。
- one_pager 输出纯文本，严格按以下分段，不要使用 markdown 标题符号：
背景：…
结论：…
复核条件：1. … 2. … 3. …
资源：…
承诺：…
不批风险：…
- ${NUM_RULE}`;
  const user = `议题：${topic}${followup ? `\n本轮补充问题：${followup}` : ''}

票数统计（权威，直接引用）：${dist}
少数派报告：${minority}

${contextText}

影子投票结果：\n${JSON.stringify(votes)}`;
  let text = await llmChat(system, user, 1000, true);
  let parsed = parseJson(text);
  if (!parsed || !parsed.one_pager) {
    text = await llmChat(system, user + '\n\n上次输出无效，请严格只输出 JSON 对象。', 1000, true);
    parsed = parseJson(text);
  }
  parsed = parsed || {};
  const fallbackPager = `背景：${topic}。\n结论：${dist}，建议附条件推进。\n复核条件：1. 未关闭点闭环后复核；2. 数据与安全红线持续监控；3. 试点先行。\n资源：试点预算分期解锁。\n承诺：各领域按边界提交书面承诺。\n不批风险：条件不满足或红线触发即暂停。`;

  // 数字锚定：检测输出中对话/投票里从未出现过的数字，重试一次，仍违规就替换为「待验证」
  const anchorOutput = [parsed.one_pager, parsed.conditions_summary, (parsed.disputes || []).join(' ')].filter(Boolean).join(' ');
  const anchorSource = `${user}\n${dist}`;
  let violations = checkFabricatedNumbers(anchorOutput, anchorSource);
  if (violations.length) {
    const warn = `\n\n上一版输出中出现了以下在讨论记录和投票里从未出现的数字，属于编造：${violations.join('、')}。请重新输出，禁止使用这些数字；只能用记录中已有的数字或标注「待验证」。`;
    const retried = parseJson(await llmChat(system, user + warn, 1000, true));
    if (retried && retried.one_pager) parsed = retried;
    violations = checkFabricatedNumbers([parsed.one_pager, parsed.conditions_summary, (parsed.disputes || []).join(' ')].filter(Boolean).join(' '), anchorSource);
  }
  const scrub = s => scrubFabricatedNumbers(s, violations);
  let condSummary = String(parsed.conditions_summary || '条件未单独归纳，见复核条件。').slice(0, 200);
  if (dist.includes('条件缺失') && /所有专家附条件通过|全员附条件通过|全部附条件通过/.test(condSummary)) {
    condSummary = '部分专家条件缺失，详见票型统计与投票明细。';
  }
  // 剥掉 LLM 把代码已给出的票数又重复念一遍的开头（如「9票附条件通过…共10票。9票附条件通过…」）
  condSummary = condSummary.replace(/^(?:\s*\d+\s*票[^。]*?。)+/, '').trim();
  if (!condSummary) condSummary = '条件详见各专家投票明细。';

  return {
    disputes: normalizeDisputes(parsed.disputes).map(scrub),
    vote_summary: `${dist}。${scrub(condSummary)}`,
    one_pager: scrub(String(parsed.one_pager || fallbackPager).trim()),
    brainstorm: (parsed.brainstorm || []).map(x => typeof x === 'string' ? scrub(x) : '').filter(Boolean)
  };
}

async function generateRoundNote(topic, contextText) {
  const system = `你是项目经理的记录员。基于本轮讨论，输出 JSON：{"summary":"不超过120字：本轮新增的实质结论/分歧/决策点","open_points":["尚未关闭的问题，0-3条，每条不超过30字"]}。不要复述历史，只记本轮新增内容。${NUM_RULE}`;
  const user = `当前议题：${topic}\n\n${contextText}`;
  let text = await llmChat(system, user, 260, true);
  let parsed = parseJson(text) || {};
  // 轮次纪要同样做数字锚定：没在讨论里出现过的数字不能进入纪要，防止污染后续轮次与一页纸
  const noteText = () => [parsed.summary, ...(parsed.open_points || [])].filter(Boolean).join(' ');
  let violations = checkFabricatedNumbers(noteText(), contextText);
  if (violations.length) {
    const warn = `\n\n上一版纪要出现了讨论中从未出现的数字：${violations.join('、')}。请重新输出，只能使用讨论中已有的数字。`;
    const retried = parseJson(await llmChat(system, user + warn, 260, true));
    if (retried && retried.summary) parsed = retried;
    violations = checkFabricatedNumbers(noteText(), contextText);
  }
  const scrub = s => scrubFabricatedNumbers(s, violations);
  return {
    summary: scrub(String(parsed.summary || '').slice(0, 160) || '本轮未形成新的实质结论。'),
    open_points: (parsed.open_points || []).map(String).slice(0, 3).map(scrub)
  };
}

async function pmoOverallIntegrate(session) {
  const summarized = session.rounds.filter(r => r.pmo);
  if (!summarized.length) return null;
  const feed = summarized.map((r, i) => `第${i + 1}轮（${r.question}）：\n票型：${r.pmo.vote_summary}\n最大分歧：${(r.pmo.disputes || []).join('；') || '无'}\n一页纸：${r.pmo.one_pager}`).join('\n\n');
  const system = `${PMO_RULE}
你是整场圆桌讨论的总结官。基于各轮总结，输出终版总览 JSON：
{"final_conclusion":"一段话（不超过120字）：最终结论","decision_path":["每一轮问题+结论变化，字符串"],"merged_conditions":["跨轮去重合并后的复核条件，最多8条"],"merged_red_lines":["跨轮去重合并后的红线，最多6条"],"open_questions":["仍未关闭的问题，最多5条"],"next_steps":["给投决会的下一步建议，3条"]}
规则：只基于输入，不编造数字；合并时去掉重复表述；每条不超过60字。`;
  const user = `议题：${session.topic}\n\n各轮总结：\n${feed}`;
  let text = await llmChat(system, user, 1000, true);
  let parsed = parseJson(text);
  if (!parsed || !parsed.final_conclusion) {
    text = await llmChat(system, user + '\n\n上次输出无效，请严格只输出 JSON 对象。', 1000, true);
    parsed = parseJson(text);
  }
  parsed = parsed || {};
  const overallFields = [parsed.final_conclusion, parsed.decision_path, parsed.merged_conditions, parsed.merged_red_lines, parsed.open_questions, parsed.next_steps].flat().filter(Boolean).join(' ');
  let violations = checkFabricatedNumbers(overallFields, user);
  if (violations.length) {
    const warn = `\n\n上一版总览出现了输入中从未出现的数字：${violations.join('、')}。请重新输出，禁止使用这些数字；只能用输入中已有的数字。`;
    const retried = parseJson(await llmChat(system, user + warn, 1000, true));
    if (retried && retried.final_conclusion) parsed = retried;
    violations = checkFabricatedNumbers([parsed.final_conclusion, parsed.decision_path, parsed.merged_conditions, parsed.merged_red_lines, parsed.open_questions, parsed.next_steps].flat().filter(Boolean).join(' '), user);
  }
  const scrub = s => scrubFabricatedNumbers(s, violations);
  return {
    final_conclusion: scrub(String(parsed.final_conclusion || '见最新一轮一页纸结论。').slice(0, 200)),
    decision_path: (parsed.decision_path || []).map(String).map(scrub),
    merged_conditions: (parsed.merged_conditions || []).map(String).map(scrub),
    merged_red_lines: (parsed.merged_red_lines || []).map(String).map(scrub),
    open_questions: (parsed.open_questions || []).map(String).map(scrub),
    next_steps: (parsed.next_steps || []).map(String).map(scrub)
  };
}

function pickSpeakers(want) {
  const score = (w) => (w.target ? 2 : 0) + (/反对|风险|质疑|不同|不行|问题/.test(w.point || '') ? 1 : 0);
  return want.sort((a, b) => score(b) - score(a)).slice(0, 3);
}

// ---------- 讨论引擎 ----------

async function runDiscussionEngine({ session, followup = null, hooks = {} }) {
  const emit = hooks.emit || (() => {});
  const isAborted = hooks.isAborted || (() => false);
  const checkAlive = () => {
    if (isAborted()) {
      const err = new Error('客户端已断开');
      err.aborted = true;
      throw err;
    }
  };

  const roundIndex = session.rounds.length;
  const round = {
    question: followup || session.topic,
    start: session.convo.length,
    end: session.convo.length,
    note: null,
    votes: null,
    pmo: null,
    status: 'discussed'
  };
  session.rounds.push(round);
  const topic = session.topic;
  const activeTopic = followup || topic;

  emit('phase', followup
    ? { phase: 'r1', label: 'R1 补充问题', body: followup }
    : { phase: 'r1', label: 'R1 议题与材料', body: topic });
  const opening = followup ? await pmoFollowupOpening(followup) : await pmoOpening(topic);
  const openingMsg = { phase: 'r1', speaker: '项目经理', text: opening, followup: followup || undefined };
  session.convo.push(openingMsg);
  emit('message', openingMsg);

  const search = await webSearch(activeTopic);
  const searchText = search ? ('补充检索结果：' + JSON.stringify(search).slice(0, 1500)) : '';

  let expertPool = EXPERTS;
  if (followup) {
    const matched = routeExperts(followup);
    if (matched && matched.length >= 3) expertPool = EXPERTS.filter(ex => matched.includes(ex.id));
  }
  const pruned = expertPool.length < EXPERTS.length;

  const stopNow = () => {
    if (!session.stopRequested) return false;
    session.stopRequested = false;
    const msg = { phase: 'r2', speaker: '项目经理', text: '主持人要求结束讨论，本轮到此为止。' };
    pushAndPersist(session, msg);
    emit('message', msg);
    return true;
  };

  let silentRounds = 0;
  let duplicateRounds = 0;
  let roundNum = 0;
  let lastSpeakerIds = [];
  let rescueUsed = false;
  let pendingConfirm = false;

  while (roundNum < MAX_ROUNDS) {
    checkAlive();
    if (stopNow()) break;
    roundNum++;
    const ctx = contextForRound(session, roundIndex) + (searchText ? '\n' + searchText : '');
    const lastNames = lastSpeakerIds.map(id => EXPERT_MAP[id]?.name || id).join('、');

    let want = [];
    if (pendingConfirm) {
      // 德尔菲-lite：第一次沉默后，做一次全量最终确认，真没异议才共识
      pendingConfirm = false;
      emit('phase', { phase: 'r2', round: roundNum, label: 'R2 自由讨论', body: `第 ${roundNum} 轮：最终确认，有无异议或遗漏。` });
      emit('confirm', { round: roundNum, thinking: EXPERTS.map(ex => ex.id) });
      const confirmIntentions = await intentBatchCheck(EXPERTS, activeTopic, ctx, roundNum, Boolean(followup), lastNames, 'confirm');
      want = confirmIntentions.filter(i => i.speak); // 最终异议允许刚发过言的人提出
    } else {
      emit('phase', { phase: 'r2', round: roundNum, label: 'R2 自由讨论', body: `第 ${roundNum} 轮：${expertPool.length} 位相关专家正在判断是否发言。` });
      emit('intent', { round: roundNum, thinking: expertPool.map(ex => ex.id) });
      const intentions = await intentBatchCheck(expertPool, activeTopic, ctx, roundNum, Boolean(followup), lastNames);
      if (stopNow()) break;
      want = intentions.filter(i => i.speak); // 不强制冷却：未说完/有新实质内容可继续说，重复由相似度检测兜底

      if (want.length === 0 && pruned && !rescueUsed) {
        rescueUsed = true;
        emit('rescue', { round: roundNum, thinking: EXPERTS.map(ex => ex.id) });
        const rescueIntentions = await intentBatchCheck(EXPERTS, activeTopic, ctx, roundNum, Boolean(followup), lastNames, 'rescue');
        want = rescueIntentions.filter(i => i.speak);
      }
    }
    if (stopNow()) break;

    if (want.length === 0) {
      silentRounds++;
      const msg = { phase: 'r2', speaker: '项目经理', text: `第 ${roundNum} 轮无人发言。` };
      pushAndPersist(session, msg);
      emit('message', msg);
      if (silentRounds >= 2) break;
      pendingConfirm = true;
      continue;
    }
    silentRounds = 0;
    const speakers = pickSpeakers(want);
    emit('speak', { round: roundNum, ids: speakers.map(sp => sp.id) });
    checkAlive();
    // 同轮串行生成：后说的专家能看到前面刚说的发言；逐条重复检测，撞车就跳过该条
    const priorTexts = session.convo.slice(Math.max(round.start, session.convo.length - 8)).filter(m => m.id).map(m => m.text);
    const speeches = [];
    const spoken = [];
    let roundDraft = '';
    for (const sp of speakers) {
      const ctxWithDraft = roundDraft ? `${ctx}\n\n本轮前面几位刚说完（可以承接或反驳，但必须有你自己的增量）：\n${roundDraft}` : ctx;
      const speech = await generateSpeech(sp, activeTopic, ctxWithDraft, sp.target || '');
      const sims = priorTexts.map(t => textSimilarity(t, speech)).concat(speeches.map(t => textSimilarity(t, speech)));
      const maxSim = sims.length ? Math.max(...sims) : 0;
      if (maxSim >= DUP_SIMILARITY) {
        const skipMsg = { phase: 'r2', speaker: '项目经理', text: `${sp.name} 的发言与已有内容重复，跳过。` };
        pushAndPersist(session, skipMsg);
        emit('message', skipMsg);
        continue;
      }
      speeches.push(speech);
      spoken.push(sp);
      roundDraft += `${sp.name}：${speech}\n`;
    }
    spoken.forEach((sp, i) => {
      const msg = { phase: 'r2', speaker: sp.name, id: sp.id, text: speeches[i], target: sp.target || '' };
      pushAndPersist(session, msg);
      emit('message', msg);
    });
    lastSpeakerIds = spoken.map(sp => sp.id);
    const skippedCount = speakers.length - spoken.length;
    if (skippedCount > 0) {
      duplicateRounds++;
      if (duplicateRounds >= 2) break;
    } else {
      duplicateRounds = 0;
    }
  }

  round.end = session.convo.length;
  checkAlive();

  emit('phase', { phase: 'note', label: '轮次纪要', body: '正在生成本轮轻量纪要，供后续追问接力…' });
  const note = await generateRoundNote(activeTopic, contextForRound(session, roundIndex) + (searchText ? '\n' + searchText : ''));
  round.note = note;
  round.status = 'discussed';
  persistSession(session);
  emit('note', { roundIndex, note });

  return { topic, followup, roundIndex, note, transcript: session.convo };
}

// ---------- 总结（点击时按需生成） ----------

async function generateRoundSummary(session, roundIndex, hooks = {}) {
  const emit = hooks.emit || (() => {});
  const isAborted = hooks.isAborted || (() => false);
  const round = session.rounds[roundIndex];
  if (!round) throw new Error('round 不存在');
  const followup = round.question === session.topic ? null : round.question;
  emit('summary_round', { roundIndex, question: round.question });
  const ctx = contextForRound(session, roundIndex, true);
  const votes = await Promise.all(EXPERTS.map(async ex => {
    if (isAborted()) { const e = new Error('客户端已断开'); e.aborted = true; throw e; }
    const v = await finalVote(ex, session.topic, followup, ctx);
    emit('vote', { roundIndex, vote: v });
    return v;
  }));
  const pmo = await pmoIntegrate(session.topic, followup, ctx, votes);
  round.votes = votes;
  round.pmo = pmo;
  round.status = 'summarized';
  persistSession(session);
  emit('round_done', { roundIndex, question: round.question, votes, pmo });
  return { roundIndex, votes, pmo };
}

async function ensureOverall(session, hooks = {}) {
  const emit = hooks.emit || (() => {});
  if (!session.overall && session.rounds.some(r => r.pmo)) {
    emit('overall_start', {});
    const overall = await pmoOverallIntegrate(session);
    session.overall = overall;
    persistSession(session);
    emit('overall', { overall });
    return overall;
  }
  return session.overall;
}

// ---------- HTTP ----------

function sendJson(res, code, obj) {
  res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(obj));
}

function sendSseEvent(res, event, data) {
  if (res.destroyed || res.writableEnded) return;
  res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

function openSse(res) {
  res.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache, no-transform',
    'Connection': 'keep-alive',
    'X-Accel-Buffering': 'no'
  });
  res.write('retry: 3000\n\n');
  const heartbeat = setInterval(() => {
    if (!res.destroyed && !res.writableEnded) res.write(': ping\n\n');
  }, 15000);
  const cleanup = () => clearInterval(heartbeat);
  res.on('close', cleanup);
  return cleanup;
}

function isAlive(res) { return !res.destroyed && !res.writableEnded; }

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://localhost:${PORT}`);

  if (req.method === 'GET' && (url.pathname === '/' || url.pathname === '/index.html')) {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(fs.readFileSync(path.join(__dirname, 'roundtable-v2.html')));
    return;
  }
  if (req.method === 'GET' && (url.pathname === '/experts.json' || url.pathname === '/api/experts')) {
    res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(fs.readFileSync(path.join(__dirname, 'experts.json')));
    return;
  }
  if (req.method === 'GET' && url.pathname === '/api/health') {
    sendJson(res, 200, { ok: true, live: Boolean(LLM_API_KEY) });
    return;
  }
  if (req.method === 'GET' && url.pathname === '/api/sessions') {
    sendJson(res, 200, [...sessions.values()].map(s => ({
      id: s.id, topic: s.topic, createdAt: s.createdAt,
      roundCount: s.rounds.length, summarized: pendingRoundIndexes(s).length === 0
    })));
    return;
  }
  if (req.method === 'GET' && url.pathname.startsWith('/api/session/')) {
    const sid = decodeURIComponent(url.pathname.slice('/api/session/'.length));
    const s = sessions.get(sid);
    if (!s) { sendJson(res, 404, { error: 'session 不存在' }); return; }
    sendJson(res, 200, {
      id: s.id, topic: s.topic, createdAt: s.createdAt,
      transcript: s.convo, rounds: s.rounds, overall: s.overall,
      summaries: publicSummaries(s), pendingSummaries: pendingRoundIndexes(s)
    });
    return;
  }
  if (req.method === 'POST' && url.pathname === '/api/stop') {
    let body = '';
    req.on('data', c => body += c);
    req.on('end', () => {
      try {
        const { session: sid } = JSON.parse(body || '{}');
        const s = sessions.get(sid);
        if (!s) { sendJson(res, 404, { error: 'session 不存在' }); return; }
        s.stopRequested = true;
        sendJson(res, 200, { ok: true });
      } catch (e) {
        sendJson(res, 500, { error: String(e && e.message || e) });
      }
    });
    return;
  }
  if (req.method === 'DELETE' && url.pathname.startsWith('/api/session/')) {
    const sid = decodeURIComponent(url.pathname.slice('/api/session/'.length));
    const s = sessions.get(sid);
    if (!s) { sendJson(res, 404, { ok: false }); return; }
    sessions.delete(s.id);
    deleteSessionFile(s.id);
    sendJson(res, 200, { ok: true });
    return;
  }
  if (req.method === 'POST' && url.pathname === '/api/start') {
    if (!LLM_API_KEY) { sendJson(res, 503, { error: 'LLM_API_KEY 未配置' }); return; }
    let body = '';
    req.on('data', c => body += c);
    req.on('end', async () => {
      try {
        const { topic, session: sessionId, summarize = true } = JSON.parse(body || '{}');
        if (!topic) throw new Error('topic 缺失');
        let session, followup = null;
        if (sessionId) {
          session = sessions.get(sessionId);
          if (!session) throw new Error('session 不存在，请重新开始');
          followup = topic;
        } else {
          session = createSession(topic);
        }
        const result = await runDiscussionEngine({ session, followup });
        if (summarize !== false) {
          const summary = await generateRoundSummary(session, result.roundIndex);
          result.votes = summary.votes;
          result.pmo = summary.pmo;
          result.overall = await ensureOverall(session);
        }
        result.session = session.id;
        result.topic = session.topic;
        result.followup = followup;
        result.pendingSummaries = pendingRoundIndexes(session);
        sendJson(res, 200, result);
      } catch (e) {
        sendJson(res, 500, { error: String(e && e.message || e) });
      }
    });
    return;
  }
  if (req.method === 'GET' && url.pathname === '/api/stream') {
    if (!LLM_API_KEY) { sendJson(res, 503, { error: 'LLM_API_KEY 未配置' }); return; }
    const topic = (url.searchParams.get('topic') || '').trim();
    if (!topic) { sendJson(res, 400, { error: 'topic 缺失' }); return; }
    const sessionId = (url.searchParams.get('session') || '').trim();
    let session, followup = null;
    if (sessionId) {
      session = sessions.get(sessionId);
      if (!session) { sendJson(res, 404, { error: 'session 不存在，请刷新页面重新开始' }); return; }
      followup = topic;
    } else {
      session = createSession(topic);
    }
    const cleanup = openSse(res);
    sendSseEvent(res, 'session', {
      id: session.id,
      topic: session.topic,
      mode: followup ? 'followup' : 'new',
      followup,
      summaries: publicSummaries(session),
      pendingSummaries: pendingRoundIndexes(session),
      overall: session.overall
    });
    try {
      const result = await runDiscussionEngine({
        session,
        followup,
        hooks: {
          emit: (type, payload) => sendSseEvent(res, type, payload),
          isAborted: () => !isAlive(res)
        }
      });
      result.session = session.id;
      result.topic = session.topic;
      result.followup = followup;
      result.summaries = publicSummaries(session);
      result.pendingSummaries = pendingRoundIndexes(session);
      result.overall = session.overall;
      sendSseEvent(res, 'done', result);
      cleanup();
      res.end();
    } catch (e) {
      cleanup();
      if (isAlive(res)) {
        if (!e.aborted) sendSseEvent(res, 'fail', { message: String(e && e.message || e) });
        res.end();
      }
    }
    return;
  }
  if (req.method === 'GET' && url.pathname === '/api/summary/stream') {
    if (!LLM_API_KEY) { sendJson(res, 503, { error: 'LLM_API_KEY 未配置' }); return; }
    const sessionId = (url.searchParams.get('session') || '').trim();
    const session = sessionId ? sessions.get(sessionId) : null;
    if (!session) { sendJson(res, 404, { error: 'session 不存在' }); return; }
    const pending = pendingRoundIndexes(session);
    const cleanup = openSse(res);
    try {
      if (pending.length) {
        sendSseEvent(res, 'summary_start', { total: pending.length, rounds: pending });
        for (const idx of pending) {
          await generateRoundSummary(session, idx, {
            emit: (type, payload) => sendSseEvent(res, type, payload),
            isAborted: () => !isAlive(res)
          });
        }
      }
      const overall = await ensureOverall(session, {
        emit: (type, payload) => sendSseEvent(res, type, payload),
        isAborted: () => !isAlive(res)
      });
      sendSseEvent(res, 'done', { summaries: publicSummaries(session), pendingSummaries: [], overall });
      cleanup();
      res.end();
    } catch (e) {
      cleanup();
      if (isAlive(res)) {
        if (!e.aborted) sendSseEvent(res, 'fail', { message: String(e && e.message || e) });
        res.end();
      }
    }
    return;
  }
  sendJson(res, 404, { error: 'not found' });
});

loadSessions();

server.listen(PORT, () => {
  console.log(`AI 影子评审圆桌服务器 v5 已启动：http://localhost:${PORT}`);
  console.log(`LLM live: ${LLM_API_KEY ? 'YES' : 'NO'}`);
  console.log(`Web search: ${SEARCH_API_URL ? 'YES' : 'NO'}`);
  console.log(`已恢复会话数：${sessions.size}`);
});
