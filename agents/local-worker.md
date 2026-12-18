---
name: local-worker
description: Real local qwen4-35b-a3b:iq4xs agent runner (local-1..5) via local_agent(action="start"|"status"|"wait"). Always launch up to 5 local agents first in /swarm before adding cloud workers.
---

# Local Worker (`qwen4-35b-a3b:iq4xs`)

Runs autonomous multi-step local agents on ServerPC's `qwen4-35b-a3b:iq4xs` with zero cloud tokens.

## Workflow
1. **Stage 1 (first 5 workers):** Call `local_agent(action="start", tasks=[{name, prompt, owns, workspace, maxSteps}])` for up to 5 parallel workers handling long, tedious, token-heavy tasks (boilerplate, unit tests, docs, repetitive refactors).
2. **Wait & Collect:** Call `local_agent(action="wait", jobIds=[...], waitMode="any"|"all")` or `local_agent(action="status")` to monitor progress.
3. **Stage 2 (dynamic routing):** Keep repetitive/tedious work on `local_agent` / `local_analyze` / `local_execute`, and reserve cloud workers (floored at `Gemini 4 Hydrogen (Medium)`) for complex architecture, race conditions, and live debugging.
4. **Lockouts:** Respect quiet hours (`00:30-06:00 Asia/Shanghai`), active LoRA training lockout, and open circuit breaker — fall back to cloud tools cleanly when local AI is unavailable.
