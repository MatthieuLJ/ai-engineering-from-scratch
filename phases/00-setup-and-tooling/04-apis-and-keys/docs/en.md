# APIs & Keys

> Every AI API works the same way: send a request, get a response. The details change, the pattern does not.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** [Phase 0, Lesson 01](../../01-dev-environment/docs/en.md)
**Time:** ~75 minutes

## Learning Objectives

- Store and load API keys securely using environment variables and `.env` files
- Make an LLM API call using both the Anthropic SDK and raw HTTP
- Compare SDK-based and raw HTTP request/response formats for debugging
- Identify and handle common API errors including authentication and rate limits

## The Problem

Starting from Phase 11, you will call LLM APIs (Anthropic, OpenAI, Google). In Phases 13-16 you will build agents that use these APIs in loops. You need to know how API keys work, how to store and load them safely, and how to make your first API call.

## The Concept

```mermaid
sequenceDiagram
    participant C as Your Code
    participant S as API Server
    C->>S: HTTP Request (with API key)
    S->>C: HTTP Response (JSON)
```

Every API call has:
1. An endpoint (URL)
2. An API key (authentication)
3. A request body (what you want)
4. A response body (what you get back)

```figure
s0-secret-inject
```

## Build It

### Step 1: Store and load API keys safely

Never put API keys in code. Export them in your shell:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
```

Or save them in a `.env` file (add `.env` to `.gitignore`):

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

Python and Node.js do not load `.env` files automatically. Load `.env` into your shell with `set -a && source .env && set +a`, pass `--env-file=.env` to Node 20+, or call `load_dotenv()` from `python-dotenv`.

### Step 2: First API call (Python)

Install the SDK inside your active `.venv`, then call the Messages endpoint:

```bash
uv pip install anthropic
```

```python
import os
import anthropic

client = anthropic.Anthropic()
MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5")

response = client.messages.create(
    model=MODEL,
    max_tokens=256,
    messages=[{"role": "user", "content": "What is a neural network in one sentence?"}]
)
print(response.content[0].text)
```

`LLM_MODEL` selects the Anthropic model id and defaults to the undated Sonnet alias. Other providers (OpenAI, Google, and others) also pair an API key with a model id. Each provider defines its own SDK, endpoint, and request schema.

### Step 3: First API call (TypeScript)

Install `@anthropic-ai/sdk` with `pnpm add @anthropic-ai/sdk`, then run with `npx tsx`:

```typescript
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic();
const MODEL = process.env.LLM_MODEL ?? "claude-sonnet-5";

const response = await client.messages.create({
  model: MODEL,
  max_tokens: 256,
  messages: [{ role: "user", content: "What is a neural network in one sentence?" }],
});
console.log(response.content[0].text);
```

### Step 4: Raw HTTP (no SDK)

```python
import os
import urllib.request
import json

url = "https://api.anthropic.com/v1/messages"
headers = {
    "Content-Type": "application/json",
    "x-api-key": os.environ["ANTHROPIC_API_KEY"],
    "anthropic-version": "2023-06-01",
}
body = json.dumps({
    "model": os.environ.get("LLM_MODEL", "claude-sonnet-5"),
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is a neural network in one sentence?"}],
}).encode()

req = urllib.request.Request(url, data=body, headers=headers, method="POST")
with urllib.request.urlopen(req) as resp:
    result = json.loads(resp.read())
    print(result["content"][0]["text"])
```

This is what the SDKs send internally. Understanding the raw HTTP call helps when debugging.

## Use It

For this course:

| API | When you need it | Billing / Free tier |
|-----|-----------------|---------------------|
| Anthropic (Claude) | Phases 11-16 (agents, tools) | Prepaid API credits (pay-as-you-go) |
| OpenAI | Phase 11 (comparison) | Prepaid API credits (pay-as-you-go) |
| Google Gemini (AI Studio) | Phases 11-16 (free alternative) | Free tier with rate limits |
| Hugging Face | Phases 4-10 (models, datasets) | Free account and downloads |

You do not need all of them right now. Set them up when a lesson requires them.

## Ship It

This lesson produces:
- `outputs/prompt-api-troubleshooter.md` - diagnose common API errors

## Exercises

1. Get an Anthropic API key and make your first API call
2. Try the raw HTTP version and compare the response format to the SDK version
3. Intentionally use a wrong API key and read the error message

### Hints

**Exercise 1.** Create a key in the Anthropic Console, put it in `ANTHROPIC_API_KEY` as shown in the lesson, and run `code/first_api_call.py`. The call works when the script prints the model reply and no error.

**Exercise 2.** Both functions in `code/first_api_call.py` print only the text and the token counts. Add `print(response)` in `call_with_sdk()` and `print(result)` in `call_raw_http()`, then run the script to see both full responses. Compare the field names: the raw JSON has the same `content`, `usage`, and `stop_reason` fields that the SDK turns into object attributes.

**Exercise 3.** Set `ANTHROPIC_API_KEY` to a fake value in one terminal only, then run the script again. Find the HTTP status code and the error type in the output. An authentication failure returns a 401 status.

## Key Terms

| Term | What people say | What it means |
|------|----------------|---------------|
| API key | "Password for the API" | A unique string that identifies your account and authorizes requests |
| Rate limit | "They're throttling me" | Maximum requests per minute/hour to prevent abuse and ensure fair usage |
| Token | "A word" (in API context) | A billing unit: input and output tokens are counted and charged separately |
| Streaming | "Real-time responses" | Getting the response word by word instead of waiting for the full response |
