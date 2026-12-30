# MANDO 1.0 — local release candidate

## What changed

- A clean checkout can start and answer questions about 41 source-attributed
  Goa topics without an ML download, external provider, or API key.
- English, Hindi and Marathi answer text is available for each topic. The
  Hindi/Marathi text consists of static translations of the existing English
  source snippets; it has not been independently reviewed. Actual source
  links are returned to the user; unknown or ambiguous questions are refused.
- The existing multilingual embedding/RAG research mode is preserved and
  independently selectable. A synchronous, fail-closed judge is the default
  when the primary LLM is configured. Existing experimental async behavior
  is explicitly selectable for research.
- Correct citations for extractive answers and order-sensitive judge caching;
  suspicious retrieved instructions are filtered before generation.
- Bounded text, upload, and API body lengths, explicit CORS origins, protected
  response headers, and no raw startup errors on public endpoints.
- Accurate mode/capability feedback, source links, latest-request wins,
  local speech-voice selection, and no external font calls.
- Lightweight dependency setup, Windows launcher, non-root local container,
  health/readiness checks and CI tests.

## Acceptance evidence

- Local application started over real loopback HTTP. Root delivered HTML,
  the API returned source-attributed Panaji and Shigmo answers, and an
  unsupported current population question was refused.
- Fresh virtual environment installed just local dependencies; release/API/UI
  contract tests passed, and pip check found no broken requirements.
- Final complete suite: **439 passed** (actual E5 model; 2 dependency/fixture deprecation warnings).
- The publicly downloadable multilingual-e5-small model ran the original
  pipeline, guardrail, retrieval and voice-mock tests. A separate full-mode
  startup smoke test used an actual embedding index with a synthetic
  corporation passage and verified a grounded citation from the real API.
- Every promoted UI prompt is covered by local evidence; all 41 records can
  provide responses in each of the three supported local text languages.
- Bandit medium/high-severity, medium/high-confidence scan: no findings.
  pip-audit for requirements-local.txt: no known vulnerabilities reported.
  Aikido was unavailable; this is not a penetration test or a security guarantee.

## Run

On Windows run `run-local.cmd`, then visit http://127.0.0.1:8000.
The standard documented setup also works on Linux/macOS. For neural research
mode, follow the README's corpus/index commands and set MANDO_MODE=full.

## Not claimed / remaining operating prerequisites

- Historical 137 ms and chunking/retrieval benchmark measurements are retained,
  not re-measured against the full 935 MB MSMARCO-XI validation corpus.
- Live STT/TTS/LLM providers were not called; browser speech depends on an
  installed local language voice and full voice mode requires credentials.
- Docker configuration is provided; Docker daemon was unavailable on the
  verification computer, so a container build/run is not certified.
- Browser availability was unavailable in the verification environment, so
  the deployed entry point was checked through real HTTP and UI contract
  tests rather than by visual browser walkthrough.
- No public hosting, GitHub push, or account/credential changes were made.
  Review the documented public deployment requirements before exposing the
  service, especially authentication and rate limits for provider calls.
