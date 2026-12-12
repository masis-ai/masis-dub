"""Translate every line with Claude, sized to fit the time the original line takes."""
import json, os, shutil, subprocess

from .util import log

MODEL = os.environ.get("DUBBER_CLAUDE_MODEL", "claude-opus-5-5")
OPENAI_MODEL = os.environ.get("DUBBER_OPENAI_MODEL", "gpt-5")
BATCH = 120  # lines per request; earlier lines go along as context

SYSTEM = """You translate dialogue for a dub. The new lines will be spoken by voice actors over the original \
picture, so each translated line must fit in about the same time as the original line.

Rules:
- Spoken, natural {lang_name}: how people really talk, not written or formal language. {style}
- Keep each line about as long to say as the original (the seconds are given). A short exclamation stays short. \
If a literal translation is much longer, say the same thing more simply.
- Keep names of characters as they are, written in the target script.
- Keep the speaker's personality and tone; keep jokes working in the target language when you can.
- Write numbers as words. No stage directions, no brackets, no notes.
- Translate every line, one output line per input id."""


def has_api_credentials():
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE"):
        return True
    cfg = os.environ.get("ANTHROPIC_CONFIG_DIR") or os.path.join(os.path.expanduser("~"), ".config", "anthropic")
    return os.path.isdir(cfg) and bool(os.listdir(cfg))


def pick_backend(choice="auto"):
    """auto: Claude API key, then OpenAI API key, then the Claude Code CLI."""
    if choice != "auto":
        return choice
    if has_api_credentials():
        return "api"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if shutil.which("claude"):
        return "claude-code"
    raise SystemExit("Translation needs an API key: set ANTHROPIC_API_KEY (https://console.anthropic.com/settings/keys) "
                     "or OPENAI_API_KEY (https://platform.openai.com/api-keys), or install Claude Code (`claude`).")


def ask_api(client, sys_prompt, msg, schema, effort):
    with client.beta.messages.stream(
        model=MODEL, max_tokens=64000, system=sys_prompt,
        messages=[{"role": "user", "content": msg}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    ) as stream:
        resp = stream.get_final_message()
    if resp.stop_reason == "refusal":
        raise SystemExit("Claude declined to translate this batch")
    if resp.stop_reason == "max_tokens":
        raise SystemExit("translation was cut off (max_tokens)")
    return json.loads(next(b.text for b in resp.content if b.type == "text"))


def ask_claude_code(sys_prompt, msg):
    """Fallback without an API key: the Claude Code CLI (`claude -p`), on the user's own Claude sign-in."""
    prompt = (sys_prompt + "\n\n" + msg + '\n\nAnswer with only JSON, no other text: '
              '{"lines": [{"id": <id>, "text": "<translation>"}, ...]}')
    r = subprocess.run([shutil.which("claude") or "claude", "-p", "--output-format", "json", "--tools", ""], input=prompt,
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"claude -p failed: {(r.stderr or r.stdout)[-500:]}")
    text = json.loads(r.stdout).get("result", "")
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < i:
        raise SystemExit(f"claude -p returned no JSON: {text[:300]}")
    return json.loads(text[i:j + 1])


def ask_openai(sys_prompt, msg, schema):
    from openai import OpenAI
    r = OpenAI().chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": msg}],
        response_format={"type": "json_schema", "json_schema": {"name": "translation", "strict": True, "schema": schema}},
    )
    c = r.choices[0]
    if c.finish_reason == "length":
        raise SystemExit("translation was cut off (length)")
    if getattr(c.message, "refusal", None):
        raise SystemExit(f"the model declined to translate: {c.message.refusal}")
    return json.loads(c.message.content)


def translate(lines, lang, lang_name=None, style=None, title=None, effort="medium", backend="auto", context=None):
    """context: lines to show around a small batch (for redoing single lines)."""
    backend = pick_backend(backend)
    client = None
    if backend == "api":
        import anthropic
        client = anthropic.Anthropic()
    lang_name = lang_name or lang
    sys_prompt = SYSTEM.format(lang_name=f"{lang_name} (language code {lang})",
                               style=style or "Keep the register of the original.")
    schema = {"type": "object", "additionalProperties": False, "required": ["lines"],
              "properties": {"lines": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False, "required": ["id", "text"],
                  "properties": {"id": {"type": "integer"}, "text": {"type": "string"}}}}}}
    out = {}
    for b0 in range(0, len(lines), BATCH):
        chunk = lines[b0:b0 + BATCH]
        before = context if context is not None else lines[max(0, b0 - 20):b0]
        def row(l):
            return {"id": l["id"], "speaker": l["speaker"], "seconds": round(l["b"] - l["a"], 1), "text": l["text"]}
        msg = ""
        if title:
            msg += f"Show / film: {title}\n\n"
        if before:
            msg += "Nearby lines, for context only (already translated):\n"
            msg += "\n".join(json.dumps(row(l), ensure_ascii=False) for l in before) + "\n\n"
        msg += f"Translate these {len(chunk)} lines into {lang_name}:\n"
        msg += "\n".join(json.dumps(row(l), ensure_ascii=False) for l in chunk)
        log(f"translating lines {b0 + 1}-{b0 + len(chunk)} of {len(lines)} "
            + {"api": f"with {MODEL}", "openai": f"with {OPENAI_MODEL}"}.get(backend, "with claude -p"))
        if backend == "api":
            data = ask_api(client, sys_prompt, msg, schema, effort)
        elif backend == "openai":
            data = ask_openai(sys_prompt, msg, schema)
        else:
            data = ask_claude_code(sys_prompt, msg)
        for r in data["lines"]:
            out[int(r["id"])] = r["text"].strip()
    missing = [l["id"] for l in lines if not out.get(l["id"])]
    if missing:
        log(f"warning: no translation for lines {missing[:10]}{'…' if len(missing) > 10 else ''}; they stay original")
    return out
