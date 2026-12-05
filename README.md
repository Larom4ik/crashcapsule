# CrashCapsule

**Zero-dependency, LLM-native crash capsules for Python — with defense-in-depth secret redaction, AST-focused runtime variable capture, strict token budgeting, pytest/ASGI/WSGI integrations, and a built-in MCP server.**

> Stop pasting blind plain-text tracebacks into AI coding agents. Install `crashcapsule` in one line and let your agent read `crash://latest` with tensor shapes, DataFrame nulls, focused local variables, and zero leaked secrets.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Typed](https://img.shields.io/badge/typing-strict-brightgreen.svg)](https://typing.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Why CrashCapsule?

When Python code crashes and you paste a raw traceback to Claude Code, Cursor, Antigravity, or ChatGPT, the model is flying blind:
- It cannot see runtime local variables, `torch.Tensor` shapes/NaNs, `pandas`/`polars` DataFrame columns/nulls, `pydantic` validation diffs, or HTTP status codes.
- Dumping raw `locals()` explodes into megabytes of noise **and leaks API keys, passwords, JWTs, and `.env` secrets** directly into the prompt.

**CrashCapsule** fixes this cleanly:
1. **Zero-dependency core** — pure Python stdlib (`< 15 ms` import). Detects `torch`, `numpy`, `pandas`, `polars`, `pydantic`, `httpx`, and `requests` via MRO inspection *without importing them*.
2. **AST Line-Focus** — parses the failing source line via `ast`/`tokenize` to prioritize the exact variables and `self.<attr>` fields involved in the crash (`★`).
3. **Defense-in-Depth Secret Redaction** — strips secret keys, API tokens (OpenAI, Anthropic, GitHub, AWS, Stripe, Google, Slack, JWT, PEM), URL credentials, and **exact values of secret environment variables** *before* anything hits disk or leaves RAM.
4. **Strict Token Budgeting** — progressively compacts outer/library frames so every capsule fits cleanly within your `max_tokens` limit (default `1800`).
5. **Fault-Isolated & Side-Effect Free** — never consumes generators/iterators, never fails on broken `__repr__`/`__len__`, handles circular references safely.
6. **Native MCP Server** — exposes `crash://latest`, `crash://list`, `crash://{id}`, plus `get_latest_crash`, `get_crash_frame` (progressive disclosure), `diff_crashes`, and `diagnose_latest_crash` prompt directly to AI coding agents.

---

## Installation

```bash
# Core library (zero dependencies)
pip install crashcapsule

# With built-in MCP server for Cursor / Claude Code / Antigravity / VS Code
pip install "crashcapsule[mcp]"

# With exact tiktoken counting + MCP
pip install "crashcapsule[all]"
```

---

## Quick Start

### 1. One-Line Global Hook
```python
import crashcapsule

crashcapsule.install()  # hooks sys.excepthook + threading.excepthook
```
When an unhandled exception occurs, CrashCapsule writes a redacted, token-budgeted capsule into `.crashcapsule/` (automatically adding `.crashcapsule/.gitignore` so crash dumps are never committed).

### 2. Pytest Plugin (Built-in!)
```bash
pytest --capsule
# Optional flags:
pytest --capsule --capsule-budget 2000 --capsule-redact-pii
```
Every failing test saves a capsule containing the test `nodeid`, `parametrize` values, failing line, and focused locals.

### 3. Context Manager, Decorator & Manual Capture
```python
import crashcapsule

# Context manager
with crashcapsule.capture(tags={"stage": "etl"}):
    run_pipeline()

# Sync or async decorator
@crashcapsule.watch(max_tokens=1500)
async def fetch_user(user_id: int) -> dict:
    ...

# Manual capture
try:
    train_step(logits, targets)
except Exception as exc:
    capsule = crashcapsule.capture_exception(exc)
    print(capsule.to_markdown())
    capsule.save()
```

### 4. FastAPI / Starlette (ASGI) & Flask / Django (WSGI)
```python
from crashcapsule import CrashCapsuleASGIMiddleware, CrashCapsuleWSGIMiddleware

# FastAPI / Starlette
app.add_middleware(CrashCapsuleASGIMiddleware)

# Flask
app.wsgi_app = CrashCapsuleWSGIMiddleware(app.wsgi_app)
```

### 5. Custom Object Summarizers
```python
import crashcapsule

@crashcapsule.summarizer(Order)
def summarize_order(order: Order, ctx: crashcapsule.SummarizeContext) -> dict:
    return {"id": order.id, "items": len(order.items), "status": order.status}
```

---

## Example Output (Markdown)

```markdown
# CrashCapsule `cc_20261205_193012_a4f1`
**Exception:** `RuntimeError: Loss became NaN on step 142`
**Env:** Python 3.13.15 | Windows 11 | git:main@9f2a1c0b | at 2026-12-05T19:30:12+00:00

## Stack & Runtime State
### #0 `src/trainer.py:48` in `train_step` [user]
```python
   46 |     preds = model(batch_x)
   47 |     loss = criterion(preds, targets)
>  48 |     if loss.isnan().any(): raise RuntimeError(f"Loss became NaN on step {step}")
```
**Locals:**
- ★ `loss` (`torch.Tensor`): `torch.Tensor(shape=(), dtype=float32, device=cuda:0, requires_grad=True, nan=1)`
- ★ `step` (`int`): `142`
- `preds` (`torch.Tensor`): `torch.Tensor(shape=(32, 10), dtype=float32, device=cuda:0, nan=4, range=[-1.2, 8.9] mean=0.41)`
- `api_key` (`str`): `[REDACTED:key=api_key]`

---
_redacted=1 secrets | ~245/1800 tokens_
```

---

## CLI Usage

```bash
crashcapsule list                  # List recent crashes
crashcapsule show latest           # Print latest capsule as Markdown
crashcapsule show cc_... --format json
crashcapsule diff cc_old latest    # Compare two crashes (exception, line, locals)
crashcapsule clear                 # Wipe local .crashcapsule store
crashcapsule doctor                # Check environment & print MCP config snippet
crashcapsule mcp                   # Start local MCP server (stdio)
```

---

## Connect to AI Coding Agents via MCP

Run `crashcapsule doctor` to get a ready-to-paste config, or add this to your MCP client (Cursor, Claude Code, Antigravity, VS Code):

```json
{
  "mcpServers": {
    "crashcapsule": {
      "command": "crashcapsule",
      "args": ["mcp"]
    }
  }
}
```

Available MCP primitives:
- **Resources:** `crash://latest`, `crash://list`, `crash://{crash_id}`
- **Tools:** `get_latest_crash`, `list_crashes`, `get_crash_frame` (progressive disclosure), `diff_crashes`
- **Prompt:** `diagnose_latest_crash`

---

## Configuration via Environment Variables

| Variable | Default | Description |
|---|---|---|
| `CRASHCAPSULE_DIR` | `.crashcapsule` | Storage directory |
| `CRASHCAPSULE_MAX_TOKENS` | `1800` | Maximum token budget per capsule |
| `CRASHCAPSULE_MAX_STORED` | `50` | Ring-buffer retention count |
| `CRASHCAPSULE_REDACT_SECRETS` | `true` | Enable secret key & token pattern redaction |
| `CRASHCAPSULE_REDACT_ENV_SECRETS` | `true` | Redact exact values of secret `os.environ` vars |
| `CRASHCAPSULE_REDACT_PII` | `false` | Also redact emails, IPs, and Luhn-valid cards |
| `CRASHCAPSULE_SECRET_KEYS` | `""` | Comma-separated extra secret key names |

---

## License

MIT License — see [LICENSE](LICENSE).
