#!/usr/bin/env node
/**
 * Semantic Similarity Rating (SSR) Synthetic Consumer Panel for NeuroSlim.
 *
 * Implements arXiv:2510.08338 ("LLMs Reproduce Human Purchase Intent via
 * Semantic Similarity Elicitation of Likert Ratings", PyMC Labs):
 *   1. Show real product/paywall screenshots (+ optional text stimulus) to a panel
 *      of synthetic personas grounded in NeuroSlim's prod + PostHog audience data.
 *   2. Elicit free-text consumer reactions via Z.ai multimodal LLM (glm-5.3-flash).
 *   3. Embed free-text reactions + 6 sets of 5-point Russian Likert anchors
 *      (via Z.ai embedding-3, OpenAI embeddings, or local n-gram fallback).
 *   4. Compute per-set cosine similarities, subtract min similarity, apply
 *      temperature scaling, and average across all 6 anchor sets -> PMF P(1..5),
 *      expected score E[1..5], and Top-2-Box P(4)+P(5).
 *   5. Cluster qualitative objections & compare A vs B variants.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const PRESETS_DIR = path.join(REPO_ROOT, 'presets', 'default');
const DEFAULT_OUT_ROOT = path.resolve(process.cwd(), 'runs');

const DEFAULT_ZAI_BASE_URL = (process.env.ZAI_BASE_URL || 'https://api.z.ai/api/paas/v4/').replace(/\/?$/, '/');
const DEFAULT_CHAT_MODEL = process.env.SSR_MODEL || process.env.ZAI_MODEL || 'glm-5.3-flash';
const DEFAULT_EMBED_MODEL = process.env.ZAI_EMBEDDING_MODEL || 'embedding-3';

const MODEL_ALIASES = {
  hydrogen: 'gemini-4-hydrogen',
  'gemini-4-hydrogen': 'gemini-4-hydrogen',
  argon: 'gemini-4-argon',
  carbon: 'gemini-4-carbon',
  neon: 'gemini-4-neon',
};

function resolveModelAndProvider(rawModel, rawProvider) {
  const key = String(rawModel || DEFAULT_CHAT_MODEL).trim();
  const model = MODEL_ALIASES[key.toLowerCase()] || key;
  const provider = rawProvider
    ? String(rawProvider).trim().toLowerCase()
    : /^gemini-/i.test(model)
      ? 'gemini'
      : 'zai';
  return { model, provider };
}

function parseArgs(argv) {
  const args = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const k = a.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) {
        args[k] = true;
      } else {
        args[k] = next;
        i++;
      }
    } else {
      args._.push(a);
    }
  }
  return args;
}

function loadDotEnvIfPresent() {
  const candidates = [
    path.join(process.cwd(), '.env.ssr'),
    path.join(process.cwd(), '.env'),
    path.join(REPO_ROOT, '.env.ssr'),
    path.join(REPO_ROOT, '.env'),
  ];
  for (const p of candidates) {
    if (!fs.existsSync(p)) continue;
    const lines = fs.readFileSync(p, 'utf8').split(/\r?\n/);
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const eq = trimmed.indexOf('=');
      if (eq <= 0) continue;
      const key = trimmed.slice(0, eq).trim();
      const val = trimmed.slice(eq + 1).trim().replace(/^["']|["']$/g, '');
      if (!process.env[key]) process.env[key] = val;
    }
  }
}

function loadStimulusImages(inputPath, maxImages = 12) {
  if (!inputPath) return [];
  const abs = path.resolve(inputPath);
  if (!fs.existsSync(abs)) {
    throw new Error(`Stimulus path not found: ${abs}`);
  }
  const stat = fs.statSync(abs);
  const files = stat.isDirectory()
    ? fs
        .readdirSync(abs)
        .filter((f) => /\.(png|jpe?g|webp)$/i.test(f))
        .sort()
        .slice(0, maxImages)
        .map((f) => path.join(abs, f))
    : [abs];

  return files.map((file) => {
    const ext = path.extname(file).slice(1).toLowerCase();
    const mime = ext === 'jpg' || ext === 'jpeg' ? 'image/jpeg' : ext === 'webp' ? 'image/webp' : 'image/png';
    const b64 = fs.readFileSync(file).toString('base64');
    return { name: path.basename(file), mime, b64, dataUrl: `data:${mime};base64,${b64}` };
  });
}

async function fetchJson(url, apiKey, payload, retries = 3) {
  let lastErr;
  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      const res = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify(payload),
      });
      const text = await res.text();
      if (!res.ok) {
        const err = new Error(`HTTP ${res.status} from ${url}: ${text.slice(0, 300)}`);
        err.status = res.status;
        // Retry on 429 or 5xx
        if ((res.status === 429 || res.status >= 500) && attempt < retries) {
          await new Promise((r) => setTimeout(r, 1500 * attempt));
          lastErr = err;
          continue;
        }
        throw err;
      }
      return JSON.parse(text);
    } catch (e) {
      lastErr = e;
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 1500 * attempt));
      }
    }
  }
  throw lastErr;
}

async function fetchGeminiGenerateContent({
  geminiKey,
  model,
  systemPrompt,
  userText,
  images = [],
  temperature = 0.7,
  maxOutputTokens = 1200,
  retries = 3,
}) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(geminiKey)}`;
  const parts = [{ text: userText }];
  for (const img of images) {
    parts.push({ inlineData: { mimeType: img.mime, data: img.b64 } });
  }
  const payload = {
    systemInstruction: { parts: [{ text: systemPrompt }] },
    contents: [{ role: 'user', parts }],
    generationConfig: {
      temperature,
      maxOutputTokens: Math.max(maxOutputTokens, 4096),
      thinkingConfig: { thinkingLevel: 'LOW' },
    },
  };

  let lastErr;
  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const text = await res.text();
      if (!res.ok) {
        const err = new Error(`HTTP ${res.status} from Gemini (${model}): ${text.slice(0, 300)}`);
        err.status = res.status;
        if ((res.status === 429 || res.status >= 500) && attempt < retries) {
          await new Promise((r) => setTimeout(r, 1500 * attempt));
          lastErr = err;
          continue;
        }
        throw err;
      }
      const parsed = JSON.parse(text);
      const outParts = parsed.candidates?.[0]?.content?.parts || [];
      const joined = outParts
        .filter((p) => typeof p.text === 'string' && !p.thought)
        .map((p) => p.text)
        .join('')
        .trim();
      return joined;
    } catch (e) {
      lastErr = e;
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 1500 * attempt));
      }
    }
  }
  throw lastErr;
}

async function callChatCompletion({
  provider,
  apiKey,
  geminiKey,
  baseUrl,
  model,
  systemPrompt,
  userText,
  images = [],
  temperature = 0.7,
  maxTokens = 1200,
}) {
  if (provider === 'gemini') {
    return fetchGeminiGenerateContent({
      geminiKey,
      model,
      systemPrompt,
      userText,
      images,
      temperature,
      maxOutputTokens: maxTokens,
    });
  }
  const userContent = images.length
    ? [
        { type: 'text', text: userText },
        ...images.map((img) => ({ type: 'image_url', image_url: { url: img.dataUrl } })),
      ]
    : userText;
  const data = await fetchJson(`${baseUrl}chat/completions`, apiKey, {
    model,
    temperature,
    reasoning_effort: 'low',
    max_tokens: maxTokens,
    messages: [
      { role: 'system', content: systemPrompt },
      { role: 'user', content: userContent },
    ],
  });
  return String(data.choices?.[0]?.message?.content || '').trim();
}

async function elicitReaction({ mode = 'purchase', productName = 'Product', provider, apiKey, geminiKey, baseUrl, model, persona, images, contextText }) {
  let systemPrompt;
  let userText;
  if (mode === 'ux') {
    systemPrompt =
      `Ты участвуешь в UX/UI и дизайн-ревью мобильного продукта (${productName}). ` +
      `Отвечай строго от первого лица в своей роли, конкретно и по делу (4–6 предложений). ` +
      `НЕ ставь числовых оценок и НЕ используй шкалы от 1 до 5 — честно опиши, ` +
      `как воспринимается визуальная иерархия, типографика, отступы, контраст, ясность за 3 секунды, ` +
      `удобство на экране телефона и доверие к интерфейсу; назови 1–2 сильные стороны и 1–2 конкретных недочёта.\n\n` +
      `Твоя роль:\n` +
      `- Профиль: ${persona.role}\n` +
      `- Устройство: ${persona.device}\n` +
      `- Главный фокус проверки: ${persona.focus}`;

    userText =
      (contextText ? `Контекст экрана/флоу: ${contextText}\n\n` : '') +
      `Посмотри на представленные экраны ${productName}` +
      (images.length ? ` (скриншоты приложены)` : '') +
      `. Дай честное дизайн/UX-ревью со своей позиции: что работает хорошо, что мешает или выглядит слабо, и какое общее впечатление от качества UI/UX?`;
  } else {
    const goalMap = {
      lose: `похудеть с ${persona.weightKg} кг до ${persona.targetKg} кг`,
      maintain: `удержать вес (${persona.weightKg} кг) и наладить питание`,
      gain: `набрать мышечную массу с ${persona.weightKg} кг до ${persona.targetKg} кг`,
    };
    systemPrompt =
      `Ты реальный пользователь в России. Отвечай строго от первого лица, ` +
      `естественным разговорным языком (3–5 предложений). НЕ ставь числовых оценок и ` +
      `НЕ используй шкалы от 1 до 5 — просто честно расскажи, что ты чувствуешь, глядя ` +
      `на показанный экран, что тебя привлекает или смущает, и готов(а) ли ты совершить ` +
      `целевое действие (перейти / попробовать / оформить подписку) или закроешь экран.\n\n` +
      `Твой профиль:\n` +
      `- Пол: ${persona.gender === 'ж' ? 'женский' : 'мужской'}, возраст: ${persona.age} лет, город: ${persona.city}\n` +
      `- Цель: ${goalMap[persona.goal] || persona.goal}\n` +
      `- Доход: ${persona.income}, скептицизм к подпискам/автосписаниям: ${persona.skepticism}\n` +
      `- Канал входа: ${persona.channel}\n` +
      `- Контекст: ${persona.backstory}`;

    const imageHint = images.length ? ' (на прикреплённых скриншотах)' : '';
    userText = contextText
      ? `${contextText}\n\nПосмотри на экран${imageHint} и честно напиши свою реакцию: как ты это воспринимаешь, будешь ли действовать дальше и почему?`
      : `Посмотри на этот экран ${productName}${imageHint}. Честно напиши свою реакцию: готов(а) ли ты сейчас продолжить / попробовать / оплатить, или откажешься, и почему?`;
  }

  return callChatCompletion({
    provider,
    apiKey,
    geminiKey,
    baseUrl,
    model,
    systemPrompt,
    userText,
    images,
    temperature: 0.7,
    maxTokens: 1200,
  });
}

// --- Embeddings + SSR math (arXiv:2510.08338) -------------------------------

function cosineSim(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return na > 0 && nb > 0 ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
}

/** Fallback character 3-gram TF vector when no embedding API is available. */
function localCharNgramVector(text, vocab) {
  const norm = text.toLowerCase().replace(/[^а-яёa-z0-9₽\s]/gi, ' ').replace(/\s+/g, ' ').trim();
  const counts = new Map();
  for (let i = 0; i <= norm.length - 3; i++) {
    const g = norm.slice(i, i + 3);
    counts.set(g, (counts.get(g) || 0) + 1);
  }
  const vec = new Float64Array(vocab.length);
  for (let i = 0; i < vocab.length; i++) {
    vec[i] = counts.get(vocab[i]) || 0;
  }
  return vec;
}

async function embedWithGemini(texts, geminiKey) {
  const vectors = [];
  const batchSize = 50;
  for (let i = 0; i < texts.length; i += batchSize) {
    const slice = texts.slice(i, i + batchSize);
    const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents?key=${encodeURIComponent(geminiKey)}`;
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        requests: slice.map((text) => ({
          model: 'models/gemini-embedding-001',
          taskType: 'SEMANTIC_SIMILARITY',
          content: { parts: [{ text: text || ' ' }] },
        })),
      }),
    });
    const raw = await res.text();
    if (!res.ok) throw new Error(`HTTP ${res.status} from Gemini embeddings: ${raw.slice(0, 300)}`);
    const parsed = JSON.parse(raw);
    const embs = parsed.embeddings || [];
    if (embs.length !== slice.length) throw new Error('Unexpected Gemini embeddings count');
    for (const e of embs) vectors.push(e.values);
  }
  return { provider: 'gemini:gemini-embedding-001', vectors };
}

async function embedTexts(texts, { apiKey, baseUrl, embedModel }) {
  // 1. Prefer Gemini multilingual semantic-similarity embeddings if GEMINI_API_KEY is available
  if (process.env.GEMINI_API_KEY) {
    try {
      return await embedWithGemini(texts, process.env.GEMINI_API_KEY);
    } catch (e) {
      console.warn(`[SSR] Gemini embeddings failed (${e.message}); trying next provider.`);
    }
  }
  // 2. Try OpenAI embeddings if OPENAI_API_KEY is set
  if (process.env.OPENAI_API_KEY) {
    try {
      const res = await fetchJson(
        'https://api.openai.com/v1/embeddings',
        process.env.OPENAI_API_KEY,
        { model: 'text-embedding-3-small', input: texts },
        2
      );
      const sorted = [...(res.data || [])].sort((a, b) => a.index - b.index);
      return { provider: 'openai:text-embedding-3-small', vectors: sorted.map((x) => x.embedding) };
    } catch (e) {
      console.warn(`[SSR] OpenAI embeddings failed (${e.message}); trying next provider.`);
    }
  }
  // 3. Try Z.ai /embeddings (OpenAI-compatible)
  try {
    const vectors = [];
    const batchSize = 16;
    for (let i = 0; i < texts.length; i += batchSize) {
      const slice = texts.slice(i, i + batchSize);
      const res = await fetchJson(`${baseUrl}embeddings`, apiKey, {
        model: embedModel,
        input: slice,
      }, 2);
      const sorted = [...(res.data || [])].sort((a, b) => a.index - b.index);
      if (sorted.length !== slice.length) throw new Error('Unexpected embeddings count');
      for (const item of sorted) vectors.push(item.embedding);
    }
    return { provider: `zai:${embedModel}`, vectors };
  } catch (e) {
    console.warn(`[SSR] Embedding API (${embedModel}) unavailable (${e.message}); falling back to local char-3gram cosine.`);
    const vocabSet = new Set();
    for (const t of texts) {
      const norm = t.toLowerCase().replace(/[^а-яёa-z0-9₽\s]/gi, ' ').replace(/\s+/g, ' ').trim();
      for (let i = 0; i <= norm.length - 3; i++) vocabSet.add(norm.slice(i, i + 3));
    }
    const vocab = [...vocabSet];
    return { provider: 'local:char-3gram-fallback', vectors: texts.map((t) => localCharNgramVector(t, vocab)) };
  }
}

/**
 * Core SSR mapping from arXiv:2510.08338 Eq. (7)-(9):
 * For each anchor set m:
 *   s_r = cos(e_response, e_{anchor, m, r}) for r in 1..5
 *   w_r = max(0, s_r - min(s))^(1 / T)
 *   p_{m, r} = w_r / sum(w)   (uniform fallback if all equal)
 * Final PMF = mean_m(p_{m, r}).
 */
function ssrPmf(responseVec, anchorSetVecs, temperature = 1.0) {
  const acc = [0, 0, 0, 0, 0];
  for (const setVecs of anchorSetVecs) {
    const sims = setVecs.map((av) => cosineSim(responseVec, av));
    const minSim = Math.min(...sims);
    const shifted = sims.map((s) => Math.max(0, s - minSim));
    const powered = shifted.map((d) => (d > 0 ? Math.pow(d, 1 / temperature) : 0));
    const sum = powered.reduce((a, b) => a + b, 0);
    const pmf = sum > 0 ? powered.map((v) => v / sum) : [0.2, 0.2, 0.2, 0.2, 0.2];
    for (let i = 0; i < 5; i++) acc[i] += pmf[i];
  }
  const m = anchorSetVecs.length;
  const meanPmf = acc.map((v) => v / m);
  const expected = meanPmf.reduce((s, p, idx) => s + p * (idx + 1), 0);
  const top2Box = meanPmf[3] + meanPmf[4]; // P(4) + P(5)
  return { pmf: meanPmf, expected, top2Box };
}

async function synthesizeObjections({ mode = 'purchase', productName = 'Product', provider, apiKey, geminiKey, baseUrl, model, results }) {
  const sample = results
    .map((r) =>
      mode === 'ux'
        ? `- [${r.persona.lens} | ${r.persona.role} | ${r.persona.device} | E=${r.expected.toFixed(2)}]: ${r.reaction}`
        : `- [${r.persona.gender},${r.persona.age},скепсис:${r.persona.skepticism},E=${r.expected.toFixed(2)}]: ${r.reaction}`
    )
    .join('\n');
  const systemPrompt =
    mode === 'ux'
      ? `Ты Principal Product Designer и UX Lead. Проанализируй ответы панели UX/UI-ревьюеров (дизайнеры, CRO, доступность, конечные пользователи) по экранам ${productName} и выдай строго структурированный отчёт на русском:\n(1) P0 — критичные UX/UI-проблемы (с примерной долей упоминаний), которые портят доверие, путают или мешают действию,\n(2) P1 — улучшения визуальной иерархии, типографики, отступов, контраста и мобильной эргономики,\n(3) Что уже сделано сильно (что НЕ ломать при редизайне),\n(4) Топ-3 конкретные правки дизайна с максимальным эффектом.`
      : `Ты продуктовый исследователь. Проанализируй ответы синтетической панели пользователей ${productName} и выдай строго структурированный краткий отчёт на русском: (1) Топ-4 возражения против оплаты с примерной долей, (2) Топ-3 драйвера покупки, (3) 3 конкретных правки экрана/оффера для роста конверсии.`;
  return callChatCompletion({
    provider,
    apiKey,
    geminiKey,
    baseUrl,
    model,
    systemPrompt,
    userText: sample,
    temperature: 0.3,
    maxTokens: 2500,
  });
}

async function runPanel({
  mode = 'purchase',
  productName = 'Product',
  personasPath = '',
  anchorsPath = '',
  label,
  stimulusPath,
  contextText,
  limit,
  concurrency,
  temperature,
  provider,
  apiKey,
  geminiKey,
  baseUrl,
  model,
  embedModel,
}) {
  const personasFile = personasPath
    ? path.resolve(personasPath)
    : path.join(PRESETS_DIR, mode === 'ux' ? 'personas-ux.json' : 'personas.json');
  const anchorsFile = anchorsPath
    ? path.resolve(anchorsPath)
    : path.join(PRESETS_DIR, mode === 'ux' ? 'anchors-ux.json' : 'anchors.json');
  const personasData = JSON.parse(fs.readFileSync(personasFile, 'utf8'));
  const anchorsData = JSON.parse(fs.readFileSync(anchorsFile, 'utf8'));
  const personas = personasData.personas.slice(0, limit);
  const images = loadStimulusImages(stimulusPath);

  console.log(`[${label}] Running ${personas.length} personas (mode=${mode}) on ${provider}:${model} (${images.length} screenshot(s))...`);

  const reactions = new Array(personas.length);
  let cursor = 0;
  async function worker() {
    while (cursor < personas.length) {
      const idx = cursor++;
      const p = personas[idx];
      const text = await elicitReaction({ mode, productName, provider, apiKey, geminiKey, baseUrl, model, persona: p, images, contextText });
      reactions[idx] = text;
      const tag = mode === 'ux' ? p.lens : `${p.gender},${p.age}`;
      process.stdout.write(`  [${label}] ${idx + 1}/${personas.length} ${p.id} (${tag}) done\n`);
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, personas.length) }, () => worker()));

  // Embed all anchor statements + all reactions in one batch pipeline
  const flatAnchors = anchorsData.anchorSets.flatMap((s) => s.statements);
  const allTexts = [...flatAnchors, ...reactions];
  const { provider: embedProvider, vectors } = await embedTexts(allTexts, { apiKey, baseUrl, embedModel });

  const anchorSetVecs = [];
  let offset = 0;
  for (const s of anchorsData.anchorSets) {
    anchorSetVecs.push(vectors.slice(offset, offset + s.statements.length));
    offset += s.statements.length;
  }
  const reactionVecs = vectors.slice(offset);

  const items = personas.map((persona, i) => {
    const score = ssrPmf(reactionVecs[i], anchorSetVecs, temperature);
    return { persona, reaction: reactions[i], ...score };
  });

  const meanPmf = [0, 1, 2, 3, 4].map((k) => items.reduce((s, x) => s + x.pmf[k], 0) / items.length);
  const meanExpected = items.reduce((s, x) => s + x.expected, 0) / items.length;
  const meanTop2 = items.reduce((s, x) => s + x.top2Box, 0) / items.length;

  const bySegment = (pred) => {
    const sub = items.filter(pred);
    if (!sub.length) return null;
    return {
      n: sub.length,
      meanExpected: sub.reduce((s, x) => s + x.expected, 0) / sub.length,
      top2Box: sub.reduce((s, x) => s + x.top2Box, 0) / sub.length,
    };
  };

  const segments =
    mode === 'ux'
      ? {
          designer: bySegment((x) => x.persona.lens === 'designer'),
          cro: bySegment((x) => x.persona.lens === 'cro'),
          accessibility: bySegment((x) => x.persona.lens === 'accessibility'),
          enduser: bySegment((x) => x.persona.lens === 'enduser'),
        }
      : {
          female: bySegment((x) => x.persona.gender === 'ж'),
          male: bySegment((x) => x.persona.gender === 'м'),
          lose: bySegment((x) => x.persona.goal === 'lose'),
          otherGoal: bySegment((x) => x.persona.goal !== 'lose'),
          highSkepticism: bySegment((x) => x.persona.skepticism === 'высокий'),
          lowSkepticism: bySegment((x) => x.persona.skepticism === 'низкий'),
          yandexDirect: bySegment((x) => /директ|реклам/i.test(x.persona.channel || '')),
          organic: bySegment((x) => !/директ|реклам/i.test(x.persona.channel || '')),
        };

  const synthesis = await synthesizeObjections({ mode, productName, provider, apiKey, geminiKey, baseUrl, model, results: items });

  return {
    mode,
    label,
    provider,
    model,
    embedProvider,
    temperature,
    n: items.length,
    images: images.map((i) => i.name),
    meanPmf,
    meanExpected,
    meanTop2,
    segments,
    synthesis,
    items,
  };
}

function formatReportMd(res, compareB = null) {
  const pct = (v) => `${(v * 100).toFixed(1)}%`;
  const isUx = res.mode === 'ux';
  const titlePrefix = isUx ? 'SSR UX/UI Design Review Report' : 'SSR Synthetic Panel Report';
  const metricLabel = isUx ? 'Expected UX/UI Quality (1..5)' : 'Expected Purchase Intent (1..5)';
  const panelDesc = isUx
    ? `N=${res.n} UX/UI panel (designer / cro / accessibility / enduser)`
    : `N=${res.n} (80% F / 20% M, 85% lose — calibrated to prod SQLite + PostHog)`;
  const lines = [
    `# ${titlePrefix} — ${res.label}${compareB ? ` vs ${compareB.label}` : ''}`,
    '',
    `- **Method:** Semantic Similarity Rating (arXiv:2510.08338), 6 Russian ${isUx ? 'UX/UI' : 'Likert'} anchor sets, T=${res.temperature}`,
    `- **LLM:** \`${res.model}\` | **Embeddings:** \`${res.embedProvider}\` | **Panel:** ${panelDesc}`,
    ...(isUx ? [] : [`- **Prod baseline:** Trial→Paid = 8.0%, Welcome→Checkout = 8.0%`]),
    '',
  ];

  const renderSummary = (r) => {
    lines.push(`## ${r.label} (${r.images.join(', ') || 'text only'})`);
    lines.push('');
    lines.push(`- **${metricLabel}:** **${r.meanExpected.toFixed(2)}**`);
    lines.push(`- **Top-2-Box P(4)+P(5):** **${pct(r.meanTop2)}**`);
    lines.push(
      `- **PMF (1..5):** ` +
        r.meanPmf.map((p, i) => `${i + 1}:${pct(p)}`).join(' · ')
    );
    lines.push('');
    lines.push(`| ${isUx ? 'Lens' : 'Segment'} | N | Mean (1..5) | Top-2-Box |`);
    lines.push('|---|---:|---:|---:|');
    for (const [k, v] of Object.entries(r.segments)) {
      if (v) lines.push(`| ${k} | ${v.n} | ${v.meanExpected.toFixed(2)} | ${pct(v.top2Box)} |`);
    }
    lines.push('');
    lines.push(isUx ? '### Design & UX Audit Synthesis' : '### Qualitative Synthesis');
    lines.push(r.synthesis);
    lines.push('');
  };

  renderSummary(res);
  if (compareB) {
    renderSummary(compareB);
    const dScore = compareB.meanExpected - res.meanExpected;
    const dTop2 = compareB.meanTop2 - res.meanTop2;
    const pairedDeltas = [];
    const mapB = new Map(compareB.items.map((x) => [x.persona.id, x]));
    let winsB = 0;
    let winsA = 0;
    let ties = 0;
    for (const itemA of res.items) {
      const itemB = mapB.get(itemA.persona.id);
      if (!itemB) continue;
      const diff = itemB.expected - itemA.expected;
      pairedDeltas.push(diff);
      if (diff > 0.05) winsB++;
      else if (diff < -0.05) winsA++;
      else ties++;
    }
    const nP = pairedDeltas.length;
    const meanD = nP ? pairedDeltas.reduce((s, d) => s + d, 0) / nP : 0;
    const variance = nP > 1 ? pairedDeltas.reduce((s, d) => s + (d - meanD) ** 2, 0) / (nP - 1) : 0;
    const se = nP > 1 ? Math.sqrt(variance / nP) : 0;
    const tStat = se > 0 ? meanD / se : 0;

    lines.push('## A vs B Paired Delta');
    lines.push('');
    lines.push(`- **Δ Expected Score (B − A):** ${dScore >= 0 ? '+' : ''}${dScore.toFixed(2)} ± ${se.toFixed(2)} (paired t = ${tStat.toFixed(2)})`);
    lines.push(`- **Δ Top-2-Box (B − A):** ${dTop2 >= 0 ? '+' : ''}${pct(dTop2)}`);
    lines.push(`- **Per-persona wins (N=${nP}):** B > A: **${winsB}** · A > B: **${winsA}** · Tie (|Δ|≤0.05): **${ties}**`);
    lines.push('');
  }

  return lines.join('\n');
}

// --- Direct Head-to-Head Pairwise A/B (counterbalanced order) ----------------

function binomialTwoSidedPValue(k, n) {
  if (n <= 0) return 1.0;
  const tail = Math.min(k, n - k);
  let logFact = [0];
  for (let i = 1; i <= n; i++) logFact.push(logFact[i - 1] + Math.log(i));
  const prob = (i) => Math.exp(logFact[n] - logFact[i] - logFact[n - i] - n * Math.log(2));
  let p = 0;
  for (let i = 0; i <= tail; i++) p += prob(i);
  return Math.min(1.0, 2 * p);
}

async function elicitPairwiseChoice({
  mode = 'purchase',
  productName = 'Product',
  provider,
  apiKey,
  geminiKey,
  baseUrl,
  model,
  persona,
  images1,
  images2,
  contextText,
}) {
  const goalMap = {
    lose: `похудеть с ${persona.weightKg} кг до ${persona.targetKg} кг`,
    maintain: `удержать вес (${persona.weightKg} кг) и наладить питание`,
    gain: `набрать мышечную массу с ${persona.weightKg} кг до ${persona.targetKg} кг`,
  };
  const systemPrompt =
    mode === 'ux'
      ? `Ты участвуешь в парном UX/UI A/B-сравнении двух экранов ${productName}.\n` +
        `Профиль: ${persona.role} | Устройство: ${persona.device} | Фокус: ${persona.focus}.\n` +
        `Тебе показаны два варианта: Вариант 1 (первые ${images1.length} скриншота) и Вариант 2 (следующие ${images2.length} скриншота).\n` +
        `Строго в первой строке напиши: ВЫБОР: 1 (если лучше Вариант 1), ВЫБОР: 2 (если лучше Вариант 2) или ВЫБОР: 0 (если абсолютно одинаково).\n` +
        `Со второй строки кратко (2–3 предложения) объясни, почему ты выбрал(а) этот вариант.`
      : `Ты реальный пользователь в России. Тебе показывают два варианта экрана продукта ${productName}: Вариант 1 (первые ${images1.length} скриншота) и Вариант 2 (следующие ${images2.length} скриншота).\n` +
        `Строго в первой строке напиши: ВЫБОР: 1 (если Вариант 1 сильнее убеждает совершить целевое действие), ВЫБОР: 2 (если Вариант 2 сильнее убеждает) или ВЫБОР: 0 (если абсолютно всё равно).\n` +
        `Со второй строки от первого лица кратко (2–3 предложения) объясни, что именно перевесило.\n\n` +
        `Твой профиль:\n` +
        `- Пол: ${persona.gender === 'ж' ? 'женский' : 'мужской'}, возраст: ${persona.age} лет, город: ${persona.city}\n` +
        `- Цель: ${goalMap[persona.goal] || persona.goal}\n` +
        `- Доход: ${persona.income}, скептицизм к подпискам/автосписаниям: ${persona.skepticism}\n` +
        `- Как попал(а): ${persona.channel}\n` +
        `- Контекст: ${persona.backstory}`;

  const userText =
    (contextText ? `${contextText}\n\n` : '') +
    `Сравни Вариант 1 (изображение 1${images1.length > 1 ? `..${images1.length}` : ''}) и Вариант 2 (изображение ${images1.length + 1}${images2.length > 1 ? `..${images1.length + images2.length}` : ''}). Какой из двух вариантов с большей вероятностью убедит тебя действовать дальше?`;

  const raw = await callChatCompletion({
    provider,
    apiKey,
    geminiKey,
    baseUrl,
    model,
    systemPrompt,
    userText,
    images: [...images1, ...images2],
    temperature: 0.5,
    maxTokens: 600,
  });

  const m = raw.match(/ВЫБОР\s*:\s*([012])/i);
  const pickedSlot = m ? Number(m[1]) : 0;
  const reason = raw.replace(/^.*ВЫБОР\s*:\s*[012].*\n?/i, '').trim() || raw;
  return { pickedSlot, reason, raw };
}

async function runPairwiseAB({
  mode = 'purchase',
  productName = 'Product',
  personasPath = '',
  labelA = 'Variant A',
  labelB = 'Variant B',
  pathA,
  pathB,
  provider,
  apiKey,
  geminiKey,
  baseUrl,
  model,
  limit = 60,
  concurrency = 12,
  contextText = '',
}) {
  const personaFile = personasPath
    ? path.resolve(personasPath)
    : path.join(PRESETS_DIR, mode === 'ux' ? 'personas-ux.json' : 'personas.json');
  const personasData = JSON.parse(fs.readFileSync(personaFile, 'utf8'));
  const personas = personasData.personas.slice(0, limit);
  const imagesA = loadStimulusImages(pathA);
  const imagesB = loadStimulusImages(pathB);
  if (!imagesA.length || !imagesB.length) {
    throw new Error('ab mode requires images for both --a and --b');
  }

  console.log(
    `[ab: ${labelA} vs ${labelB}] Running ${personas.length} personas (mode=${mode}, counterbalanced order) on ${provider}:${model}...`
  );

  const items = new Array(personas.length);
  let cursor = 0;
  async function worker() {
    while (cursor < personas.length) {
      const idx = cursor++;
      const p = personas[idx];
      // Counterbalance: even idx sees (A, B), odd idx sees (B, A)
      const swapped = idx % 2 === 1;
      const { pickedSlot, reason } = await elicitPairwiseChoice({
        mode,
        productName,
        provider,
        apiKey,
        geminiKey,
        baseUrl,
        model,
        persona: p,
        images1: swapped ? imagesB : imagesA,
        images2: swapped ? imagesA : imagesB,
        contextText,
      });
      let winner = 'tie';
      if (pickedSlot === 1) winner = swapped ? 'B' : 'A';
      else if (pickedSlot === 2) winner = swapped ? 'A' : 'B';
      items[idx] = { persona: p, swapped, pickedSlot, winner, reason };
      const tag = mode === 'ux' ? p.lens : `${p.gender},${p.age}`;
      process.stdout.write(`  [ab] ${idx + 1}/${personas.length} ${p.id} (${tag}) -> ${winner}\n`);
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, personas.length) }, () => worker()));

  const tally = (sub) => {
    const a = sub.filter((x) => x.winner === 'A').length;
    const b = sub.filter((x) => x.winner === 'B').length;
    const tie = sub.filter((x) => x.winner === 'tie').length;
    const decisive = a + b;
    return {
      n: sub.length,
      a,
      b,
      tie,
      winRateB: decisive > 0 ? b / decisive : 0.5,
      pValue: binomialTwoSidedPValue(b, decisive),
    };
  };

  const overall = tally(items);
  const bySeg = (pred) => {
    const sub = items.filter(pred);
    return sub.length ? tally(sub) : null;
  };
  const segments =
    mode === 'ux'
      ? {
          designer: bySeg((x) => x.persona.lens === 'designer'),
          cro: bySeg((x) => x.persona.lens === 'cro'),
          accessibility: bySeg((x) => x.persona.lens === 'accessibility'),
          enduser: bySeg((x) => x.persona.lens === 'enduser'),
        }
      : {
          female: bySeg((x) => x.persona.gender === 'ж'),
          male: bySeg((x) => x.persona.gender === 'м'),
          lose: bySeg((x) => x.persona.goal === 'lose'),
          otherGoal: bySeg((x) => x.persona.goal !== 'lose'),
          highSkepticism: bySeg((x) => x.persona.skepticism === 'высокий'),
          lowSkepticism: bySeg((x) => x.persona.skepticism === 'низкий'),
          yandexDirect: bySeg((x) => /директ|реклам/i.test(x.persona.channel || '')),
          organic: bySeg((x) => !/директ|реклам/i.test(x.persona.channel || '')),
        };

  const sample = items
    .map((r) => `- [Выбрал ${r.winner} | ${r.persona.gender || r.persona.lens},${r.persona.age || ''},${r.persona.channel || ''}]: ${r.reason}`)
    .join('\n');
  const synthesis = await callChatCompletion({
    provider,
    apiKey,
    geminiKey,
    baseUrl,
    model,
    systemPrompt:
      'Ты продуктовый исследователь. Проанализируй результаты прямого парного A/B-теста и выдай краткий структурированный отчёт на русском: (1) Главные причины, почему выбирали B, (2) Главные причины, почему выбирали A, (3) Какой вариант победил и какую 1–2 точечные правки стоит перенести из проигравшего варианта в победителя.',
    userText: `Итог: A=${overall.a}, B=${overall.b}, Tie=${overall.tie} (p=${overall.pValue.toFixed(4)}).\n\nОтветы панели:\n${sample}`,
    temperature: 0.3,
    maxTokens: 1200,
  });

  return { mode, labelA, labelB, provider, model, overall, segments, synthesis, items };
}

function formatPairwiseMd(res) {
  const pct = (v) => `${(v * 100).toFixed(1)}%`;
  const sig = res.overall.pValue < 0.01 ? '✅ p < 0.01' : res.overall.pValue < 0.05 ? '✅ p < 0.05' : '⚪ not significant';
  const lines = [
    `# Direct Head-to-Head A/B Report — ${res.labelA} vs ${res.labelB}`,
    '',
    `- **Method:** Counterbalanced direct A/B choice (50% A→B, 50% B→A), two-sided exact binomial sign test`,
    `- **LLM:** \`${res.model}\` | **Panel:** N=${res.overall.n} (mode=${res.mode})`,
    '',
    `## Overall Result`,
    '',
    `- **${res.labelA} (A):** **${res.overall.a}** (${pct(res.overall.a / res.overall.n)})`,
    `- **${res.labelB} (B):** **${res.overall.b}** (${pct(res.overall.b / res.overall.n)})`,
    `- **Tie:** ${res.overall.tie} (${pct(res.overall.tie / res.overall.n)})`,
    `- **B Share (excl. ties):** **${pct(res.overall.winRateB)}** | **p-value:** \`${res.overall.pValue.toFixed(4)}\` (${sig})`,
    '',
    `| Segment | N | A | B | Tie | B Win Rate | p-value |`,
    `|---|---:|---:|---:|---:|---:|---:|`,
  ];
  for (const [k, v] of Object.entries(res.segments)) {
    if (v) lines.push(`| ${k} | ${v.n} | ${v.a} | ${v.b} | ${v.tie} | ${pct(v.winRateB)} | ${v.pValue.toFixed(3)} |`);
  }
  lines.push('', '## Qualitative Synthesis', res.synthesis, '');
  return lines.join('\n');
}

// --- Reference-Anchored Visual Design Critique (UIClip / UICrit / UXBench) ---

async function runReferenceCritique({
  label = 'design-critique',
  stimulusPath,
  refPath,
  provider,
  apiKey,
  geminiKey,
  baseUrl,
  model,
  contextText = '',
}) {
  const refImages = loadStimulusImages(refPath, 4);
  const ourImages = loadStimulusImages(stimulusPath, 4);
  if (!refImages.length) {
    throw new Error('critique requires --ref <references-dir-or-png> with at least 1 reference image');
  }
  if (!ourImages.length) {
    throw new Error('critique requires --stimulus <our-screen.png>');
  }

  console.log(
    `[critique: ${label}] Comparing ${ourImages.length} candidate screen(s) against ${refImages.length} reference(s) on ${provider}:${model}...`
  );

  const systemPrompt =
    'Ты Staff Product Designer из Apple / Airbnb / Linear. Тебе даны эталонные референсы дизайна (первые изображения) и наш текущий экран (последние изображения).\n' +
    'НЕ ставь числовых оценок и НЕ пиши общую воду. Дай жёсткий, предметный разбор на русском строго по 6 пунктам:\n' +
    '1. **Разрыв с референсами (почему наш экран выглядит проще/дешевле):** 3–5 конкретных визуальных отличий с указанием точного элемента на экране.\n' +
    '2. **Визуальный якорь и фокус за 3 секунды:** куда падает взгляд, что конкурирует за внимание, что лишнее.\n' +
    '3. **Типографика, плотность текста и ритм отступов:** конкретные проблемы размеров, переносов, воздуха и выравнивания.\n' +
    '4. **Поверхности, цвет, контраст и глубина:** рамки, фоны карточек, акценты, тени, читаемость.\n' +
    '5. **Интерактивные элементы и CTA:** удобство большого пальца, визуальная иерархия главной кнопки.\n' +
    '6. **Топ-5 конкретных правок кода (элемент → проблема → точная правка CSS/HTML/Vue):** готовый список действий, чтобы приблизить экран к уровню референсов.';

  const refRange = refImages.length === 1 ? '1' : `1..${refImages.length}`;
  const ourStart = refImages.length + 1;
  const ourEnd = refImages.length + ourImages.length;
  const ourRange = ourImages.length === 1 ? `${ourStart}` : `${ourStart}..${ourEnd}`;

  const userText =
    (contextText ? `Контекст задачи: ${contextText}\n\n` : '') +
    `Эталонные референсы — изображения ${refRange} (${refImages.map((i) => i.name).join(', ')}).\n` +
    `Наш текущий экран — изображения ${ourRange} (${ourImages.map((i) => i.name).join(', ')}).\n\n` +
    `Разбери наш экран в сравнении с референсами и дай 5 точных правок для следующей итерации.`;

  const critique = await callChatCompletion({
    provider,
    apiKey,
    geminiKey,
    baseUrl,
    model,
    systemPrompt,
    userText,
    images: [...refImages, ...ourImages],
    temperature: 0.3,
    maxTokens: 2000,
  });

  const md = [
    `# Reference-Anchored Design Critique — ${label}`,
    '',
    `- **LLM:** \`${model}\``,
    `- **References (${refImages.length}):** ${refImages.map((i) => `\`${i.name}\``).join(', ')}`,
    `- **Candidate (${ourImages.length}):** ${ourImages.map((i) => `\`${i.name}\``).join(', ')}`,
    '',
    critique,
    '',
  ].join('\n');

  return { label, model, refs: refImages.map((i) => i.name), candidates: ourImages.map((i) => i.name), critique, md };
}

function printHelp() {
  console.log(`Usage:
  node scripts/ssr-panel/ssr.mjs run --stimulus <dir-or-png> [options]
  node scripts/ssr-panel/ssr.mjs compare --a <dirA> --b <dirB> [options]
  node scripts/ssr-panel/ssr.mjs ab --a <dirA> --b <dirB> [options]
  node scripts/ssr-panel/ssr.mjs critique --ref <refs-dir-or-png> --stimulus <our-png> [options]

Options:
  --mode <purchase|ux>  Evaluation mode: purchase (60 consumer personas) or ux (20 UX/UI reviewers)
  --stimulus <path>     PNG file or directory of PNG screenshots
  --ref <path>          Reference screenshots dir or file (for critique mode)
  --context "<text>"    Extra scenario context shown to personas
  --context-a "<text>"  Variant A context for compare (optional)
  --context-b "<text>"  Variant B context for compare (optional)
  --limit <N>           Number of personas (default: 20 run/compare, 60 ab; max: 60 purchase / 20 ux)
  --concurrency <N>     Parallel requests (default: 4; max: 20)
  --temp <float>        SSR temperature T (default: 1.0)
  --model <id>          Chat model (default: glm-5.3-flash; supports gemini-4-hydrogen / alias: hydrogen)
  --provider <name>     Provider override: gemini | zai (auto-detected from --model)
  --embed-model <id>    Fallback Z.ai embedding model (default: embedding-3; prefers gemini-embedding-001)
  --name <label>        Report label

Env keys (in environment or gitignored .env.ssr):
  GEMINI_API_KEY        Required for --model gemini-* (e.g. gemini-4-hydrogen) and preferred for embeddings
  ZAI_API_KEY           Required for Z.ai models (e.g. glm-5.3-flash)
`);
}

loadDotEnvIfPresent();
const args = parseArgs(process.argv.slice(2));
const cmd = args._[0];

if (!cmd || args.help) {
  printHelp();
  process.exit(0);
}

const { model: resolvedModel, provider: resolvedProvider } = resolveModelAndProvider(args.model, args.provider);
const apiKey = process.env.ZAI_API_KEY || '';
const geminiKey = process.env.GEMINI_API_KEY || '';

if (resolvedProvider === 'gemini' && !geminiKey) {
  console.error('Missing GEMINI_API_KEY. Set GEMINI_API_KEY in environment or .env.ssr (gitignored).');
  process.exit(2);
}
if (resolvedProvider !== 'gemini' && !apiKey) {
  console.error('Missing ZAI_API_KEY. Set ZAI_API_KEY in environment or .env.ssr (gitignored).');
  process.exit(2);
}

const mode = String(args.mode || 'purchase').trim().toLowerCase();
if (mode !== 'purchase' && mode !== 'ux') {
  console.error(`Unknown --mode "${mode}". Use "purchase" or "ux".`);
  process.exit(2);
}

const maxPersonas = mode === 'ux' ? 20 : 60;
const defaultLimit = cmd === 'ab' ? maxPersonas : Math.min(20, maxPersonas);
const common = {
  mode,
  productName: args.product || 'Product',
  personasPath: args.personas || '',
  anchorsPath: args.anchors || '',
  provider: resolvedProvider,
  apiKey,
  geminiKey,
  baseUrl: DEFAULT_ZAI_BASE_URL,
  model: resolvedModel,
  embedModel: args['embed-model'] || DEFAULT_EMBED_MODEL,
  limit: Math.max(1, Math.min(maxPersonas, Number(args.limit || defaultLimit))),
  concurrency: Math.max(1, Math.min(20, Number(args.concurrency || (cmd === 'ab' ? 12 : 4)))),
  temperature: Number(args.temp || 1.0),
  contextText: args.context || '',
};

const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
const runLabel = args.name || cmd;
const outRoot = args.out ? path.resolve(args.out) : DEFAULT_OUT_ROOT;
const outDir = path.join(outRoot, `${ts}-${runLabel}`);
fs.mkdirSync(outDir, { recursive: true });

(async () => {
  try {
    if (cmd === 'run') {
      const res = await runPanel({ ...common, label: runLabel, stimulusPath: args.stimulus });
      const md = formatReportMd(res);
      fs.writeFileSync(path.join(outDir, 'report.md'), md, 'utf8');
      fs.writeFileSync(path.join(outDir, 'raw.json'), JSON.stringify(res, null, 2), 'utf8');
      console.log('\n' + md);
      console.log(`\nSaved to: ${outDir}`);
    } else if (cmd === 'compare') {
      if (!args.a && !args['context-a']) throw new Error('compare requires --a <path> or --context-a "<text>"');
      if (!args.b && !args['context-b']) throw new Error('compare requires --b <path> or --context-b "<text>"');
      const resA = await runPanel({
        ...common,
        label: 'Variant A',
        stimulusPath: args.a,
        contextText: args['context-a'] || common.contextText,
      });
      const resB = await runPanel({
        ...common,
        label: 'Variant B',
        stimulusPath: args.b,
        contextText: args['context-b'] || common.contextText,
      });
      const md = formatReportMd(resA, resB);
      fs.writeFileSync(path.join(outDir, 'report.md'), md, 'utf8');
      fs.writeFileSync(path.join(outDir, 'raw.json'), JSON.stringify({ a: resA, b: resB }, null, 2), 'utf8');
      console.log('\n' + md);
      console.log(`\nSaved to: ${outDir}`);
    } else if (cmd === 'ab') {
      if (!args.a || !args.b) throw new Error('ab requires both --a <path> and --b <path>');
      const res = await runPairwiseAB({
        ...common,
        labelA: args['label-a'] || 'Variant A',
        labelB: args['label-b'] || 'Variant B',
        pathA: args.a,
        pathB: args.b,
      });
      const md = formatPairwiseMd(res);
      fs.writeFileSync(path.join(outDir, 'report.md'), md, 'utf8');
      fs.writeFileSync(path.join(outDir, 'raw.json'), JSON.stringify(res, null, 2), 'utf8');
      console.log('\n' + md);
      console.log(`\nSaved to: ${outDir}`);
    } else if (cmd === 'critique') {
      if (!args.ref || !args.stimulus) {
        throw new Error('critique requires both --ref <references-dir-or-png> and --stimulus <our-png>');
      }
      const res = await runReferenceCritique({
        ...common,
        label: runLabel,
        refPath: args.ref,
        stimulusPath: args.stimulus,
      });
      fs.writeFileSync(path.join(outDir, 'report.md'), res.md, 'utf8');
      fs.writeFileSync(path.join(outDir, 'raw.json'), JSON.stringify(res, null, 2), 'utf8');
      console.log('\n' + res.md);
      console.log(`\nSaved to: ${outDir}`);
    } else {
      printHelp();
      process.exit(2);
    }
  } catch (e) {
    console.error('SSR Error:', e.message || e);
    process.exit(1);
  }
})();
