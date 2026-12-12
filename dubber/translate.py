"""Translate every line with Claude, sized to fit the time the original line takes."""
import json, os, shutil, subprocess

from .util import log

MODEL = os.environ.get("DUBBER_CLAUDE_MODEL", "claude-opus-5-5")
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
    if choice != "auto":
        return choice
    if has_api_credentials():
        return "api"
    if shutil.which("claude"):
        return "claude-code"
    raise SystemExit("Translation needs Claude: set ANTHROPIC_API_KEY (https://console.anthropic.com/settings/keys), "
                     "or install Claude Code (`claude`) and sign in.")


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
    r = subprocess.run(["claude", "-p", "--output-format", "json", "--tools", ""], input=prompt,
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"claude -p failed: {(r.stderr or r.stdout)[-500:]}")
    text = json.loads(r.stdout).get("result", "")
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < i:
        raise SystemExit(f"claude -p returned no JSON: {text[:300]}")
    return json.loads(text[i:j + 1])


def translate(lines, lang, lang_name=None, style=None, title=None, effort="medium", backend="auto"):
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
        before = lines[max(0, b0 - 20):b0]
        def row(l):
            return {"id": l["id"], "speaker": l["speaker"], "seconds": round(l["b"] - l["a"], 1), "text": l["text"]}
        msg = ""
        if title:
            msg += f"Show / film: {title}\n\n"
        if before:
            msg += "Earlier lines, for context only (already translated):\n"
            msg += "\n".join(json.dumps(row(l), ensure_ascii=False) for l in before) + "\n\n"
        msg += f"Translate these {len(chunk)} lines into {lang_name}:\n"
        msg += "\n".join(json.dumps(row(l), ensure_ascii=False) for l in chunk)
        log(f"translating lines {b0 + 1}-{b0 + len(chunk)} of {len(lines)} "
            + (f"with {MODEL}" if backend == "api" else "with claude -p"))
        data = ask_api(client, sys_prompt, msg, schema, effort) if backend == "api" else ask_claude_code(sys_prompt, msg)
        for r in data["lines"]:
            out[int(r["id"])] = r["text"].strip()
    missing = [l["id"] for l in lines if not out.get(l["id"])]
    if missing:
        log(f"warning: no translation for lines {missing[:10]}{'…' if len(missing) > 10 else ''}; they stay original")
    return out
