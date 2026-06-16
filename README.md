# Shifter Assistant

A minimalist, ChatGPT-style assistant for **PLUME** and **CALO** piquets. Ask questions in plain
language instead of scrolling through TWiki pages, e-logs, and procedures.

> **Personal tool — not official.** This is an experimental side project. It is **not** an
> LHCb tool, **not** a CERN service, and **not** endorsed by the LHCb Collaboration or CERN.
> LLM answers can be wrong — always verify safety-critical steps with official docs and experts.

---

## At a glance

| | |
|---|---|
| **Who it's for** | New or occasional piquets who need fast answers during a shift |
| **What it does** | Retrieves answers from uploaded TWiki/HTML/PDF docs + optional vision on screenshots |
| **How you use it** | Four quick buttons → chat box. That's it. |
| **What you need** | Python, a free [Groq](https://console.groq.com/keys) API key, and your sub-detector docs |

---

## Screenshots

### Landing page

Start here. Four buttons, left → right, brightest → dimmest (onboarding → reference → chat).

![Landing page](docs/screenshots/landing.png)

### Get Started (🚀 Start)

Collapsed steps — tap to expand details. No wall of text on first load.

![Get Started panel](docs/screenshots/get-started.png)

### FAQ (❓ FAQ)

Short topic chips. One tap sends the full question to the assistant.

![FAQ panel](docs/screenshots/faq.png)

> Screenshots are UI previews of the current design. After pulling the repo, run the app locally
> to see the live interface: `streamlit run shifter_rag_app_ace.py`

---

## How to use it (60 seconds)

1. **First time on shift?** Tap **🚀 Start** — request your online account and dosimeter.
2. **Beginning of day?** Tap **✅ Checklist** — open the PLUME / CALO morning checklist links.
3. **Common question?** Tap **❓ FAQ** — pick a topic chip (e.g. *Restart ECAL/HCAL*).
4. **Need a doc?** Tap **📄 Wiki** — jump straight to the official TWiki pages.
5. **Anything else?** Type in the chat box at the bottom.

### Example questions

- What is the PLUME piquet morning checklist?
- How do I solve the 4 vertical cells problem?
- How do I restart the ECAL or HCAL system?
- Who are the CALO and PLUME experts on call?

### Uploading your own docs

Open the **Settings** sidebar (collapsed by default):

1. **Documents** — upload HTML exports from TWiki, PDFs, or e-logs.
2. Click **Process documents** to index them.
3. Ask questions — the assistant searches your library first.

Vision analysis (screenshots of DAQ panels, alarms, etc.) is also in the sidebar when a vision
API key is configured.

---

## Quick start (install)

```bash
git clone git@github.com:uzzielperez/lhcbAIxprt.git
cd lhcbAIxprt
pip install -r requirements_ace.txt
```

Create `.streamlit/secrets.toml` (git-ignored):

```toml
groq_api_key = "gsk_your_key_here"
```

Run:

```bash
streamlit run shifter_rag_app_ace.py
```

Open **http://localhost:8501**.

| App entry point | When to use |
|-----------------|-------------|
| `shifter_rag_app_ace.py` | **Main app** — chat UI + ACE learning |
| `shifter_rag_app_simple.py` | Text-only, fewest dependencies |
| `shifter_rag_app_vision.py` | Vision-focused variant |

---

## Design principles (usability)

This UI is intentionally boring in a good way:

- **Few words on screen** — labels are short; detail is behind expanders and panels.
- **Left-to-right flow** — 🚀 Start → ✅ Checklist → ❓ FAQ → 📄 Wiki → chat.
- **Progressive disclosure** — Get Started steps collapse until you need them.
- **Chat-first** — the input bar is large and always at the bottom.
- **No jargon upfront** — ACE, RAG, and agent details are for developers, not shifters.

If you're improving the UI, keep it minimal. When in doubt, remove text.

---

## What's under the hood (for developers)

**Agentic Context Engineering (ACE)** — the system can evolve its retrieved context from expert
feedback over time. Text runs through Groq (LLaMA 3.x); optional vision via OpenAI / Claude /
HuggingFace.

```
Upload docs → chunk & index → user query → retrieve chunks → LLM + memory → answer
                                              ↘
                                    ACE feedback loop
```

| File | Role |
|------|------|
| `shifter_rag_app_ace.py` | Main Streamlit app |
| `ace_framework.py` | ACE context evolution |
| `shifter_rag_app_simple.py` | Lightweight text-only app |
| `requirements_ace.txt` | Python dependencies |

---

## Contributing

Contributions are welcome — especially from people who have actually done a piquet and know
what's confusing on shift.

### Good first contributions

- **Usability** — shorter labels, clearer panel copy, better empty states.
- **Docs** — more FAQ chips, better Get Started wording, README screenshots from your setup.
- **Content** — HTML exports of public TWiki pages indexed and tested (no restricted material).
- **Bug fixes** — encoding issues, retrieval misses, broken panel flows.
- **Tests** — `test_rag_setup_simple.py`, realistic query/answer regression cases.

### How to contribute

1. **Fork** the repo and create a branch (`fix/faq-chip`, `docs/calo-checklist`, etc.).
2. **Run locally** and test with a real piquet scenario — not just "does it import".
3. **Keep the UI minimal** — if your PR adds paragraphs to the landing page, it will likely be
   asked to trim.
4. **Never commit secrets** — `.streamlit/secrets.toml` stays local.
5. **Open a pull request** with a short description of what a shifter gains from the change.

### Code style

- Match existing patterns in `shifter_rag_app_ace.py`.
- Prefer small, focused diffs over large refactors.
- Comments only where the *why* isn't obvious.

### Reporting issues

Open a GitHub issue with:

- What you expected vs. what happened
- The query you asked (if applicable)
- Whether docs were uploaded and processed

---

## Troubleshooting

```bash
python test_rag_setup_simple.py   # check dependencies + Groq connection
python debug_rag.py               # deeper diagnostics
```

| Problem | Fix |
|---------|-----|
| No response | Check `groq_api_key` in `.streamlit/secrets.toml` |
| Bad answers | Upload fresher TWiki HTML; ask more specific questions |
| Token limit errors | Shorter query, or upgrade Groq tier |
| Encoding errors | Re-export HTML from TWiki; the app handles most encodings |

---

## Security & privacy

- API keys live in `.streamlit/secrets.toml` locally — never in git.
- Document text is sent to Groq (and optionally vision providers) for answers.
- **Do not upload** restricted or confidential material without authorization.

---

## License

Released under **AGPL-3.0-or-later** — free to use, modify, and share; derivatives must stay
open, and network-hosted modified versions must share source. See [`LICENSE`](LICENSE).

A separate commercial license is available for proprietary use — contact
[@uzzielperez](https://github.com/uzzielperez) if needed. For most personal and academic use,
the AGPL is all you need.

---

*Built to save piquets time scrolling docs — verify everything important against the official sources.*
