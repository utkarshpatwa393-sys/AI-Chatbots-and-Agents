# Web and video summarizer

Summarize webpages and video transcripts.

## Run locally

Python 3.11 is the repository development baseline (legacy dependency compatibility has not been fully verified).

```bash
cd agents/web-video-summarizer
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

No environment file is needed for this agent.

```bash
streamlit run app.py
```

Enter a Groq key in the app's password field and a supported public URL. No .env is required by the current implementation.

## Downloading summaries

After a summary is generated successfully, the saved result and its **Source URL** appear together. The TXT and Markdown download buttons use only the summary and source URL stored in Streamlit session state. Both files include that saved source URL, even if the URL input is subsequently changed.

Downloads use Streamlit's `on_click="ignore"` option to avoid rerunning the app when a file is downloaded (supported by Streamlit 1.43.0 and later). The export preparation helper is pure local formatting: it does not invoke the summarization chain or make an LLM request. Offline tests cover both formats and verify that the LLM mock is not called.

## Website fetching

Website URLs are loaded through `secure_fetch.py`: only public http and https addresses are fetched, percent encoded hostnames are rejected, each connection is pinned to a validated address so DNS rebinding cannot swap in a private target after validation, TLS certificates are verified against the original hostname, redirects are revalidated with their bodies closed before the next hop, and downloads are time and size capped with textual content types only. Private, loopback and link local destinations are rejected.

## Validation

From the repository root: `python scripts/agents.py check web-video-summarizer`. Run the agent's offline tests from its directory with `python ../../scripts/run_agent_tests.py`. Export tests do not require a Groq API key or network access.
