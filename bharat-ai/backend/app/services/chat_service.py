"""The full chat pipeline (Part 4, extended by Part 5C for knowledge-base answers).

    user message -> save -> detect + route -> trim history -> [optional RAG context] -> stream from Ollama
                 -> early script check (restart silently if wrong script)
                 -> final check (retry once if wrong language) -> clean -> save

`run_chat()` is an async generator of plain dict events, so it can be tested without FastAPI:
    start, route, [sources], token*, [retry, reset, token*], [warning], done      (or: error)
The model call is injected (`stream_fn`) so tests use a fake model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable

from ..core.formatter import clean_reply, make_title
from ..core.ollama_client import OllamaError, build_payload, stream_chat
from ..core.settings import Settings
from ..core.tokens import estimate_tokens
from ..lang.checker import EARLY_LETTERS, CheckResult, check_reply, early_script_check, retry_instruction
from ..lang.detect import detect
from ..lang.normalizer import normalize_for_detection
from ..lang.router import RoutePlan, compose_system_prompt, route
from ..memory import conversations as conv
from ..rag.answer import NOT_FOUND_TOKEN

StreamFn = Callable[[Settings, dict], AsyncIterator[dict]]

PROMPT_RESERVE = 60          # tokens kept free for chat-template overhead


@dataclass
class ChatOptions:
    response_language: str | None = None      # None -> conversation setting -> global setting
    script_preference: str | None = None
    use_kb: bool | None = None                # None -> conversation setting
    doc_ids: list[int] | None = None          # restrict the knowledge base search to these documents
    model: str | None = None
    temperature: float | None = None
    regenerate: bool = False


def _effective(opt_val, conv_val, global_val):
    return opt_val if opt_val not in (None, "") else (conv_val if conv_val not in (None, "") else global_val)


def build_prompt_messages(s: Settings, plan: RoutePlan, history: list[dict], *, extra_system: str = "",
                          retry_note: str = "", user_prefix: str = "") -> tuple[list[dict], int]:
    """Returns (messages for Ollama, number of old messages dropped by trimming).
    user_prefix (knowledge-base sources) is put in front of the LAST user message in the prompt only; the saved
    history keeps the user's original text."""
    system = compose_system_prompt(s.system_prompt, plan)
    if extra_system:
        system += "\n\n" + extra_system
    if retry_note:
        system += "\n\n" + retry_note
    budget = s.num_ctx - s.num_predict - estimate_tokens(system) - estimate_tokens(user_prefix) - PROMPT_RESERVE
    kept, dropped = conv.trim_history(history, max(budget, 300), s.history_max_messages)
    if user_prefix and kept:
        kept[-1] = {"role": "user", "content": f"{user_prefix}\n\nQuestion: {kept[-1]['content']}"}
    return [{"role": "system", "content": system}, *kept], dropped


async def _generate(s: Settings, messages: list[dict], opts: ChatOptions, stream_fn: StreamFn,
                    plan: RoutePlan, *, early_check: bool) -> AsyncIterator[dict]:
    """Streams one generation. Holds back the first ~EARLY_LETTERS letters so a wrong-script start can be
    cancelled before the user sees it. Yields token events, then one {"type":"_end", text, stats, aborted}."""
    body = build_payload(s, messages, model=opts.model, stream=True, temperature=opts.temperature,
                         use_system_prompt=False)
    held, full, released, stats = [], [], not early_check, None
    async for ev in stream_fn(s, body):
        if ev["type"] == "token":
            full.append(ev["text"])
            if released:
                yield ev
                continue
            held.append(ev["text"])
            probe = normalize_for_detection("".join(full))
            if sum(1 for ch in probe if ch.isalpha()) >= EARLY_LETTERS:
                if not early_script_check(plan, probe).ok:
                    yield {"type": "_end", "text": "".join(full), "stats": None, "aborted": True}
                    return
                released = True
                yield {"type": "token", "text": "".join(held)}
                held = []
        elif ev["type"] == "done":
            stats = ev.get("stats")
    if held:  # reply ended before the early window filled
        yield {"type": "token", "text": "".join(held)}
    yield {"type": "_end", "text": "".join(full), "stats": stats, "aborted": False}


async def run_chat(s: Settings, cid: str, user_text: str, opts: ChatOptions | None = None, *,
                   stream_fn: StreamFn = stream_chat, retriever=None) -> AsyncIterator[dict]:
    """retriever: optional async callable(user_text, history, conv, opts) -> RagContext (see rag/answer.py)."""
    opts = opts or ChatOptions()
    c = conv.get_conversation(cid)
    if c is None:
        yield {"type": "error", "message": "Conversation not found."}
        return
    if opts.regenerate:
        conv.delete_last_assistant(cid)
        msgs = conv.get_messages(cid)
        if not msgs or msgs[-1]["role"] != "user":
            yield {"type": "error", "message": "Nothing to regenerate."}
            return
        user_text = msgs[-1]["content"]
    else:
        if not user_text.strip():
            yield {"type": "error", "message": "Empty message."}
            return
        conv.add_message(cid, "user", user_text)
        if c["title"] == "New chat":
            conv.update_conversation(cid, title=make_title(user_text))

    history = conv.get_messages(cid)
    users = [m["content"] for m in history if m["role"] == "user"]
    latest = users[-1]
    prior = next((d for d in (detect(t) for t in reversed(users[:-1])) if d.language != "und"), None)
    lang = _effective(opts.response_language, c.get("response_language"), s.response_language)
    pref = _effective(opts.script_preference, c.get("script_preference"), s.script_preference)
    try:
        plan = route(detect(latest), latest, prior=prior, response_language=lang, script_preference=pref,
                     fewshot_k=s.fewshot_k)
    except ValueError as e:
        yield {"type": "error", "message": str(e)}
        return

    yield {"type": "start", "model": opts.model or s.model, "conversation_id": cid}
    yield {"type": "route", **plan.to_dict()}

    # ---- optional knowledge-base context (Part 5C) ----
    use_kb = opts.use_kb if opts.use_kb is not None else bool(c.get("kb_enabled"))
    doc_mode = str(getattr(s, "strict_documents", "strict")).lower()
    strict = doc_mode == "strict" and retriever is not None
    hybrid = doc_mode == "hybrid" and retriever is not None
    if strict or hybrid:
        use_kb = True                                                # try documents first in strict/hybrid modes
    rag = None
    if use_kb and retriever is not None:
        try:
            rag = await retriever(latest, history, c, opts)
        except Exception as e:
            if strict:                                               # never answer from general knowledge instead
                yield {"type": "error", "message": f"Could not search your documents: {e}"}
                return
            yield {"type": "warning", "message": f"Knowledge base search failed: {e}"}
            rag = None
        if rag is not None:
            yield {"type": "sources", "sources": rag.sources_for_ui(), "rewrite": rag.rewrite,
                   "found": rag.found}
            if not rag.found:
                if strict:  # honest refusal, no model call
                    text = rag.not_found_message(plan)
                    conv.add_message(cid, "assistant", text, json.dumps({"route": plan.to_dict(), "not_found": True},
                                                                        ensure_ascii=False))
                    yield {"type": "token", "text": text}
                    yield {"type": "done", "stats": {"model": None, "note": "not found in knowledge base"},
                           "not_found": True}
                    return
                # hybrid/off: fall back to general multilingual chat when documents don't contain the answer
                rag = None

    extra = rag.system_block() if rag is not None else ""
    prefix = rag.user_block() if rag is not None else ""
    retried, final_text, final_stats, check = False, "", None, None
    retry_note = ""
    if rag is not None and opts.temperature is None:
        opts.temperature = s.rag_temperature                        # stay close to the sources
    for attempt in (1, 2):
        messages, dropped = build_prompt_messages(s, plan, history, extra_system=extra, retry_note=retry_note,
                                                  user_prefix=prefix)
        aborted = False
        try:
            async for ev in _generate(s, messages, opts, stream_fn, plan, early_check=s.check_response):
                if ev["type"] == "_end":
                    final_text, final_stats, aborted = ev["text"], ev["stats"], ev["aborted"]
                else:
                    yield ev
        except OllamaError as e:
            yield {"type": "error", "message": str(e)}
            return

        check = check_reply(plan, clean_reply(final_text)) if s.check_response else CheckResult(True, "disabled")
        if aborted and check.ok:  # should not happen, but never loop on a disagreement between the two checks
            check = early_script_check(plan, final_text)
        if check.ok or attempt == 2 or not s.check_response:
            break
        retried = True
        yield {"type": "retry", "reason": check.reason, "message": check.message}
        yield {"type": "reset"}
        retry_note = retry_instruction(plan, check)
        # A lower temperature makes small models follow the language/script instruction more reliably.
        if check.reason in {"wrong-script", "wrong-language", "replied-in-english"}:
            opts.temperature = 0.1 if plan.style == "native" else 0.2

    text = clean_reply(final_text)
    if not check.ok and not (rag is not None and text.strip().upper().startswith(NOT_FOUND_TOKEN)):
        yield {"type": "warning", "message": f"Reply may not be in {plan.target_label}: {check.message}"}
    if dropped:
        yield {"type": "info", "message": f"{dropped} older message(s) were left out to fit the context window."}
    if rag is not None:
        text, report = rag.finish(text, strict=strict)
        if report.get("not_found"):  # the model said NOT_FOUND (or the guard fired): localized message
            text = rag.not_found_message(plan)
            yield {"type": "reset"}
            yield {"type": "token", "text": text}
        yield {"type": "citations", **report}
    if not text:
        yield {"type": "error", "message": "The model returned an empty reply."}
        return
    meta = {"route": plan.to_dict(), "check": check.to_dict(), "retried": retried}
    if rag is not None and report.get("not_found"):
        meta["not_found"] = True
    if rag is not None:
        meta["sources"] = rag.sources_for_ui()
        meta["citations"] = report
    conv.add_message(cid, "assistant", text, json.dumps(meta, ensure_ascii=False))
    if final_stats is not None:
        final_stats = {**final_stats, "retried": retried}
    yield {"type": "done", "stats": final_stats, "final_text": text, "retried": retried, "check": check.to_dict()}
