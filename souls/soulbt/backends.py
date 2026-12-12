"""LLM backends. 'deepseek' calls the API per prompt (key from env DEEPSEEK_API_KEY).
'files' writes prompts to disk and reads answers written by an isolated agent."""
from __future__ import annotations
import json, os, re, time
from pathlib import Path

def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else None

def deepseek(prompt, model=None, temperature=0.7, max_tokens=2000):
    from openai import OpenAI
    cli = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    for i in range(4):
        try:
            r = cli.chat.completions.create(model=model or os.environ.get("SOULBT_MODEL", "deepseek-chat"),
                                            messages=[{"role": "user", "content": prompt}],
                                            temperature=temperature, max_tokens=max_tokens)
            return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens
        except Exception:
            time.sleep(2 ** i)
    raise RuntimeError("deepseek failed")
