import { prepareAntiTruncation, wrapAntiTruncationStream } from "./anti-truncation.mjs";
import { nativeRequestBody } from "./vertex-native.mjs";
import { wrapNativeTextStream } from "./vertex-text-stream.mjs";
import { nativeSoliumbra } from "./soliumbra.mjs";
import { guardCompletionStream } from "./completion-integrity.mjs";
import { createTagStop } from "./tag-stop.mjs";
import { capGemini4Output, outputLimitHeaders } from "./gemini4.mjs";
import { completedSillyTavernResponse, toSillyTavernStream } from "./sillytavern.mjs";
import { createSseParser, googleErrorDetail, isObject, protocolError, retryAfterMs, sseData, transformSse, upstreamMessage } from "./wire.mjs";
import { BODY_LIMIT, REGION_HISTORY_LIMIT, tavernDefaultsToGlobal } from "../integrations/sillytavern/contract.js";
import { requestLocations, validVertexLocation } from "./vertex-locations.mjs";

// TauriTavern replaces SillyTavern's Node server with a Rust backend, so no
// server plugin can run there. The UI extension does the whole job in the
// WebView instead: TauriTavern still converts the prompt, keeps the credentials
// and calls Vertex, while its final body overrides (custom_include_body) carry
// the native tool fields. Its streaming route forwards Google's events
// unchanged, finish codes included, so both transport modes read that route.

export function setTauriRegion(location, input = globalThis.document?.getElementById("vertexai_region")) {
  if (!input || input.value === location) return;
  input.value = location;
  // The host's input listener updates and saves its Vertex connection setting.
  input.dispatchEvent(new Event("input", { bubbles: true }));
}

export function regenerateTauriTurn(region, doc = globalThis.document) {
  const button = doc.getElementById("option_regenerate");
  if (!button || doc.body.dataset.generating === "true") return false;
  if (region) {
    const field = doc.getElementById("vertexai_region");
    if (!field) throw new Error("Vertex AI region field unavailable");
    // The host reads its settings while rebuilding the prompt, before fetch.
    setTauriRegion(region, field);
    if (field.value !== region) throw new Error("Vertex AI region update failed");
  }
  button.click();
}

// TauriTavern sends the user's own Additional Parameters as YAML/JSON text. Only
// an empty value or a JSON object can be merged here without a YAML parser.
function includedBody(value) {
  if (isObject(value)) return value;
  if (value == null || (typeof value === "string" && !value.trim())) return {};
  try {
    const parsed = JSON.parse(value);
    return isObject(parsed) ? parsed : null;
  } catch { return null; }
}

export function prepareTauriTavernRequest(body, mode, tagStop, transportToolName, meowCompat = false) {
  const included = includedBody(body.custom_include_body);
  if (!included) return { bypass: "additional-parameters" };
  // The upstream request is always streamGenerateContent here, and TauriTavern's backend
  // cannot follow long-decode continuation tokens.
  const { payload, outputLimit } = capGemini4Output(body, body.model, { stream: true });
  body = payload;
  const continuation = body.type === "continue";
  const upstreamStream = mode === "streaming" && body.stream === true;
  const prepared = prepareAntiTruncation({ messages: body.messages, tools: body.tools, tool_choice: body.tool_choice, toolConfig: body.toolConfig }, true, false, { continuation, transportToolName, meowCompat });
  if (!prepared.toolName) return { bypass: prepared.reason };
  const native = nativeRequestBody({ ...prepared.payload, messages: [] }, { meowCompat });
  if (upstreamStream) native.toolConfig.functionCallingConfig.streamFunctionCallArguments = true;
  return {
    body: { ...body, messages: prepared.payload.messages, stream: true,
      custom_include_body: JSON.stringify({ ...included, tools: native.tools, toolConfig: native.toolConfig }) },
    toolName: prepared.toolName, textField: prepared.textField, schema: prepared.schema, meowCompat, meowAliases: prepared.meowAliases, tools: prepared.payload.tools, model: body.model, stream: body.stream === true, upstreamStream, continuation, outputLimit, tagStop,
  };
}

// TT's buildErrorStreamChunk wraps failures as one text part with its localized
// API Error label, index 0, and no Google metadata or finish reason.
const only = (value, ...allowed) => isObject(value) && Object.keys(value).every(key => allowed.includes(key));
function tauriErrorText(parsed) {
  if (!only(parsed, "candidates") || parsed.candidates?.length !== 1) return;
  const candidate = parsed.candidates[0];
  if (!only(candidate, "index", "content") || candidate.index !== 0 ||
      !only(candidate.content, "parts") || candidate.content.parts?.length !== 1) return;
  const part = candidate.content.parts[0];
  if (!only(part, "text") || typeof part.text !== "string" || !part.text.startsWith("[")) return;
  if (!/^\[API\s*(?:Error|错误|錯誤)\]/i.test(part.text)) {
    const label = globalThis.SillyTavern?.i18n?.translate?.("API Error", "API Error");
    if (!label || !part.text.startsWith(`[${label}]`)) return;
  }
  return part.text;
}

const billingError = "Access requires an eligible paid billing account in a supported region, subject to our terms and policies.";
const isBillingError = text => typeof text === "string" &&
  text.trim().replace(/^\[API\s*(?:Error|错误|錯誤)\]\s*/i, "").replace(/\s+/g, " ") === billingError;

function tauriErrorStatus(text) {
  const diagnostic = text.slice(text.indexOf("]") + 1).trimStart();
  if (isBillingError(diagnostic)) return "billing-region";
  if (/^(?:too many requests|rate limit exceeded)\s*:/i.test(diagnostic)) return 429;
  const match = /^(?:HTTP\s+|(?:Google )?Vertex AI endpoint failed with status\s+)([45]\d{2})\b/i.exec(diagnostic);
  return match ? Number(match[1]) : undefined;
}

function tauriErrorFrame(parsed, structuredReply) {
  const text = tauriErrorText(parsed);
  if (!text) return;
  if (!structuredReply) return { candidates: [{ ...parsed.candidates[0], finishReason: "STOP" }] };
  // A synthetic STOP would make the preset validate a tool call that never
  // arrived. Some TT diagnostics name the HTTP status; others only have text.
  const result = tauriErrorStatus(text);
  const status = result === "billing-region" ? 403 : result;
  throw Object.assign(protocolError("upstream_stream_error"), { status, upstreamBody: { error: { code: status, message: text } } });
}

function tauriCompletionStatus(value) {
  if (value?.error?.code === 429 || value?.error?.status === "RESOURCE_EXHAUSTED") return 429;
  const message = value?.choices?.[0]?.message?.content;
  if (isBillingError(value?.error?.message ?? value?.error) || isBillingError(value) ||
      isBillingError(message ?? value?.choices?.[0]?.delta?.content)) return "billing-region";
  if (typeof value?.id === "string" && value.id.startsWith("tauritavern-error-") && typeof message === "string") {
    return tauriErrorStatus(message);
  }
  const parts = value?.candidates?.[0]?.content?.parts;
  if (parts?.length === 1 && isBillingError(parts[0]?.text)) return "billing-region";
  const messageText = tauriErrorText(value);
  if (messageText) return tauriErrorStatus(messageText);
}

// TT can return an upstream rejection inside a successful HTTP response.
// Commit to a streaming reply when the first model event arrives.
async function initialTauriStatus(response) {
  if (!response.body || response.status === 429) return response.status;
  if (response.status !== 200) {
    const raw = await response.clone().text().catch(() => "");
    let value;
    try { value = JSON.parse(raw); } catch { value = raw; }
    return tauriCompletionStatus(value) === "billing-region" ? "billing-region" : response.status;
  }
  if (response.headers.get("content-type")?.includes("application/json")) {
    const value = await response.clone().json().catch(() => null);
    return tauriCompletionStatus(value) ?? response.status;
  }
  const reader = response.clone().body.getReader();
  let status;
  let prefix = "";
  let partial = "";
  const decoder = new TextDecoder();
  const parser = createSseParser(({ data }) => {
    if (!data) return;
    let parsed;
    try { parsed = JSON.parse(data); } catch { parsed = data; }
    status = tauriCompletionStatus(parsed);
    if (status !== undefined) return false;
    const delta = parsed?.choices?.[0]?.delta;
    const parts = parsed?.candidates?.[0]?.content?.parts;
    const chunk = delta?.content ?? parts?.map(part => part.text ?? "").join("") ??
      (typeof parsed === "string" ? parsed : undefined);
    if (chunk == null && (delta?.role || parsed?.choices?.length === 0 || parsed?.candidates?.length === 0)) return;
    if (typeof chunk === "string" && chunk.length + partial.length <= 512 && !parts?.some(part => part.functionCall || part.thought)) {
      partial += chunk;
      if (isBillingError(partial)) { status = "billing-region"; return false; }
      const normalized = partial.trimStart().replace(/\s+/g, " ");
      if ([billingError, "[API 错误] " + billingError, "[API Error] " + billingError].some(full => full.startsWith(normalized))) return;
    }
    status = response.status;
    return false;
  });
  try {
    while (status === undefined) {
      const { done, value } = await reader.read();
      if (done) { parser.finish(); break; }
      if (prefix.length < 512) prefix += decoder.decode(value.subarray(0, 512), { stream: true });
      parser.push(value);
    }
    if (status === undefined && isBillingError(prefix)) return "billing-region";
    return status ?? response.status;
  } finally {
    void reader.cancel().catch(() => {});
  }
}

// Track the same visible chat turn across native regenerations.
export function createTauriRegenerator({ getContext, regenerate, onError }) {
  const { eventSource, eventTypes } = getContext();
  let active, pending, launching;
  const getChat = () => {
    const { chat, chatId, characterId, groupId } = getContext();
    return { chat, chatId, characterId, groupId };
  };
  const isSameChat = previous => {
    const next = getChat();
    return next.chat === previous.chat && next.chatId === previous.chatId &&
      next.characterId === previous.characterId && next.groupId === previous.groupId;
  };
  function clear() {
    pending?.signal?.removeEventListener("abort", clear);
    clearTimeout(pending?.timer);
    active = pending = launching = undefined;
  }
  eventSource.on(eventTypes.GENERATION_STARTED, (type, _options, dryRun) => {
    if (dryRun || type === "quiet") return;
    const retry = type === "regenerate" && launching && isSameChat(launching.chat) ? launching : null;
    clear();
    const chat = getChat();
    if (!chat.groupId && (type === "normal" || type === "regenerate")) {
      active = { type, chat, regionIndex: retry?.regionIndex ?? 0, regions: retry?.regions };
    }
  });
  eventSource.on(eventTypes.CHAT_CHANGED, clear);
  eventSource.on(eventTypes.GENERATION_STOPPED, clear);
  function queueRetry(attempt, signal, lastMessage, wait) {
    const regionIndex = attempt.regions ? (attempt.regionIndex + 1) % attempt.regions.length : 0;
    pending = { ...attempt, signal, regionIndex, lastMessage, retryAt: Date.now() + wait };
    signal?.addEventListener("abort", clear, { once: true });
  }
  eventSource.on(eventTypes.GENERATION_ENDED, () => {
    // The host can assemble a localized error after the initial stream probe.
    // Only replace the error immediately following this request's user turn.
    if (active?.userTurn && !active.signal?.aborted && isSameChat(active.chat)) {
      const messages = active.chat.chat;
      const tail = messages.at(-1);
      if (messages.at(-2) === active.userTurn && !tail?.is_user && !tail?.is_system && isBillingError(tail?.mes)) {
        if (pending) pending.lastMessage = tail;
        else queueRetry(active, active.signal, tail, 1000);
      }
    }
    active = undefined;
    const retry = pending;
    if (!retry || retry.timer !== undefined) return;
    retry.timer = setTimeout(() => {
      if (pending !== retry) return;
      retry.signal?.removeEventListener("abort", clear);
      pending = undefined;
      if (retry.signal?.aborted || !isSameChat(retry.chat) || retry.chat.chat.at(-1) !== retry.lastMessage) return;
      if (retry.lastMessage && !retry.lastMessage.is_user &&
          (retry.chat.chat.at(-2) !== retry.userTurn || !isBillingError(retry.lastMessage.mes))) return;
      launching = retry;
      try {
        if (regenerate(retry.regions?.[retry.regionIndex]) === false) launching = undefined;
      } catch (error) {
        launching = undefined;
        onError?.(error);
      }
    }, Math.max(0, retry.retryAt - Date.now()));
  });
  return (type, signal) => {
    const attempt = active;
    if (!attempt || type !== attempt.type || !isSameChat(attempt.chat)) return null;
    return {
      selectRegion(locations) {
        attempt.regions ??= locations;
        if (attempt.regions.length > 1) {
          const messages = attempt.chat.chat;
          const tail = messages.at(-1);
          const user = tail?.is_user ? tail : typeof tail?.mes === "string" && !tail.mes.trim() ? messages.at(-2) : null;
          if (user?.is_user) {
            attempt.userTurn = user;
            attempt.signal = signal;
          }
        }
        return attempt.regions[attempt.regionIndex];
      },
      async inspect(response) {
        const status = await initialTauriStatus(response);
        signal?.throwIfAborted();
        const billing = status === "billing-region";
        if (billing && !(attempt.regions?.length > 1)) return { response, status: response.status };
        if (!billing && status !== 429) return { response, status };
        const wait = retryAfterMs(response.headers.get("retry-after"), 1000);
        // Native Regenerate deletes an existing non-user message at the tail.
        const lastMessage = attempt.chat.chat.at(-1);
        const replaceExisting = lastMessage && !lastMessage.is_user;
        const willRetry = active === attempt && !pending && !replaceExisting && isSameChat(attempt.chat);
        if (willRetry) queueRetry(attempt, signal, lastMessage, wait);
        if (!willRetry && (billing || response.status === 429)) return { response, status: response.status };
        void response.body?.cancel().catch(() => {});
        const code = billing ? 403 : 429;
        const detail = billing ? "Vertex AI 提示付费账号或地区不符合要求。" : "Vertex AI 返回 HTTP 429。";
        const message = willRetry ? detail + "本轮结束后将自动重新生成。" : detail;
        const headers = new Headers({ "content-type": "application/json" });
        const retryAfter = response.headers.get("retry-after");
        if (retryAfter) headers.set("retry-after", retryAfter);
        return { response: new Response(JSON.stringify({ error: { code, message } }), { status: code, headers }), status: code };
      },
    };
  };
}

export async function sendTauriRegions(body, configured, send, signal, rotate = false) {
  const fallbackLocations = [...new Set(configured.filter(validVertexLocation))].slice(0, 2);
  const location = body.vertexai_region || (tavernDefaultsToGlobal(body.model) ? "global" : "us-central1");
  const included = includedBody(body.custom_include_body);
  const pinnedCache = Boolean(body.cachedContent || body.cached_content || included?.cachedContent || included?.cached_content);
  const locations = rotate && !pinnedCache ? [location, ...fallbackLocations] : requestLocations({ location, fallbackLocations: pinnedCache ? [] : fallbackLocations, regionFallbackEnabled: true }, body.model);
  const attempts = [];
  for (let index = 0; ; index = (index + 1) % locations.length) {
    const location = locations[index];
    signal?.throwIfAborted();
    const response = await send(JSON.stringify({ ...body, vertexai_region: location }), location);
    const status = await initialTauriStatus(response);
    attempts.push(location + "=" + status);
    if (attempts.length > REGION_HISTORY_LIMIT) attempts.shift();
    if (status !== 429 && !(status === "billing-region" && locations.length > 1)) return { response, attempts: attempts.join(",") };
    void response.body?.cancel().catch(() => {});
    const waitMs = retryAfterMs(response.headers.get("retry-after"), 1000);
    await new Promise((resolve, reject) => {
      signal?.throwIfAborted();
      const timer = setTimeout(() => { signal?.removeEventListener("abort", abort); resolve(); }, waitMs);
      function abort() { clearTimeout(timer); reject(signal.reason); }
      signal?.addEventListener("abort", abort, { once: true });
    });
  }
}

function normalizeTauriStream(response, normalizeError) {
  return transformSse(response, ({ raw, data }, emit) => {
    let parsed;
    try { parsed = JSON.parse(data); } catch { return emit(raw + "\n\n"); }
    const error = normalizeError(parsed);
    emit(error ? sseData(error) : raw + "\n\n");
  });
}

// Reads the restored chunks to their end. The integrity guard in front of this
// has already rejected an incomplete or malformed reply.
async function collectCompletion(response, model) {
  const message = { role: "assistant", content: "" };
  const choice = { index: 0, message, finish_reason: null };
  const completion = { object: "chat.completion", model, choices: [choice] };
  const parser = createSseParser(({ data }) => {
    if (!data || data.trim() === "[DONE]") return;
    const chunk = JSON.parse(data);
    completion.id ??= chunk.id;
    completion.created ??= chunk.created;
    for (const { delta, finish_reason, native_finish_reason } of chunk.choices ?? []) {
      if (delta?.content) message.content += delta.content;
      if (delta?.reasoning_content) message.reasoning_content = (message.reasoning_content ?? "") + delta.reasoning_content;
      // The native adapter emits client calls only after all arguments arrive.
      for (const { index, ...call } of delta?.tool_calls ?? []) (message.tool_calls ??= []).push(call);
      if (finish_reason != null) Object.assign(choice, { finish_reason, native_finish_reason });
    }
    if (chunk.usage) completion.usage = chunk.usage;
    if (chunk.router_anti_truncation) completion.router_anti_truncation = chunk.router_anti_truncation;
  });
  // Older WebKit cannot iterate a ReadableStream with for await.
  const reader = response.body.getReader();
  for (let read = await reader.read(); !read.done; read = await reader.read()) parser.push(read.value);
  parser.finish();
  return completion;
}

function failure(error, upstreamError = googleErrorDetail(error.upstreamBody)) {
  const code = error.code ?? "restoration_failed";
  return { error: { code, message: upstreamMessage(upstreamError, `Vertex 抗截断请求失败。 (${code})`),
    ...(upstreamError ? { upstreamError } : {}) } };
}

// A reply that fails restoration ends with the error event ST's stream reader
// reports, as the server plugin does. A cancelled request just stops.
function reportStreamFailure(body, signal) {
  const reader = body.getReader();
  return new ReadableStream({
    async pull(controller) {
      try {
        const { done, value } = await reader.read();
        if (done) controller.close();
        else controller.enqueue(value);
      } catch (error) {
        if (signal?.aborted) return controller.error(error);
        controller.enqueue(new TextEncoder().encode(sseData(failure(error))));
        controller.close();
      }
    },
    cancel(reason) { return reader.cancel(reason); },
  });
}

export async function restoreTauriTavernResponse(response, prepared, signal) {
  return restoreBrowserStream(response, prepared, signal, true);
}

export async function restoreBrowserStream(response, prepared, signal, tauri = false) {
  // A failed quiet request is TauriTavern's own JSON error; leave it as it is.
  if (!response.ok || !response.body) return response;
  if (response.headers.get("content-type")?.includes("application/json")) {
    const data = await response.json();
    const detail = googleErrorDetail(data);
    const code = detail?.promptBlocked ? "google_prompt_blocked" : "unexpected_stream_response";
    return new Response(JSON.stringify(failure({ code }, detail)), { status: detail?.promptBlocked ? 400 : 502, headers: { "content-type": "application/json" } });
  }
  const rule = prepared.tagStop;
  const stop = rule && createTagStop(prepared.toolName, rule.tag, rule.count, rule.exemptTag, undefined, prepared.textField);
  let usageMetadata, textSignature;
  const getReceipt = () => stop?.marker() ? stop.receipt() : undefined;
  const fields = prepared.schema && nativeSoliumbra(prepared.schema, stop, prepared);
  const normalizeError = tauri ? frame => tauriErrorFrame(frame, prepared.schema) : undefined;
  const native = stop ? stop.stream(response, prepared.waitForStopUsage, normalizeError, fields)
    : normalizeError ? normalizeTauriStream(response, normalizeError) : response;
  const translated = wrapNativeTextStream(native, fields ? null : prepared.toolName, prepared.model,
    usage => { usageMetadata = usage; }, true, prepared.tools, tauri ? undefined : signature => { textSignature = signature; }, stop ? undefined : fields, undefined, prepared.textField);
  const restored = guardCompletionStream(wrapAntiTruncationStream(translated, prepared.toolName, () => {}, prepared.tools, undefined, fields?.hasReply, { textField: prepared.textField }), () => {}, null, BODY_LIMIT);
  const headers = { ...(prepared.continuation ? { "x-vertex-continuation": "suffix" } : {}), ...outputLimitHeaders(prepared.outputLimit) };
  if (prepared.upstreamStream) {
    return new Response(reportStreamFailure(toSillyTavernStream(restored, () => usageMetadata, prepared.model, stop?.marker, () => textSignature, getReceipt).body, signal),
      { headers: { ...headers, "content-type": "text/event-stream; charset=utf-8" } });
  }
  let delivered;
  try {
    const completion = await collectCompletion(restored, prepared.model);
    const stopAfter = stop?.marker();
    delivered = completedSillyTavernResponse(completion, prepared, usageMetadata, stopAfter, textSignature, getReceipt);
  } catch (error) {
    signal?.throwIfAborted();
    return new Response(JSON.stringify(failure(error)), { status: error.status ?? 502, headers: { "content-type": "application/json" } });
  }
  return new Response(delivered.body, { headers: { ...headers, "content-type": delivered.headers.get("content-type") } });
}
