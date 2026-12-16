# Deploying the public demo

The app runs free on **Streamlit Community Cloud**. You need a GitHub account (the repo must be public, which it is) and a Gemini API key. It takes about 10 minutes.

> **Use a free-tier Gemini key with no billing account attached.** The demo is public, so anyone can send questions. On the free tier the worst case is that the daily quota runs out and the demo says "try again later". With billing turned on, strangers could run up a bill.

## 1. Create the app

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `abdullah1234-bit/docs-qa-agent`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** pick something readable, e.g. `docs-qa-agent`
4. Open **Advanced settings**:
   - **Python version:** 3.12
   - **Secrets:** paste this, with your own key:

     ```toml
     GEMINI_API_KEY = "paste-your-key-here"
     DOCS_QA_GEMINI_MODEL = "gemini-3.5-flash-lite"
     DOCS_QA_DEMO = "1"
     ```

     `gemini-3.5-flash-lite` has its own free quota, separate from `gemini-3.5-flash`, so the demo doesn't eat the quota you use for development.
     `DOCS_QA_DEMO = "1"` turns on demo mode: the sample documents load automatically, uploads are off (every visitor shares one store, so one person's files would be visible to the next), and each visitor gets 10 questions.
5. Click **Deploy**. The first start takes a few minutes: it installs the packages and downloads two small models (about 160 MB together).

Secrets are stored by Streamlit, not in the repository. Never put the key in a file you commit.

## 2. Link it

1. Copy the app URL (like `https://docs-qa-agent.streamlit.app`).
2. In `README.md`, put it in the "Live demo" link near the top, and commit.
3. Add the link to the GitHub repo's **About** box (the gear icon on the repo page), your CV and your LinkedIn.

## Good to know

- **It goes to sleep.** Community Cloud apps sleep after a few days without visitors. The next visitor sees a "wake up" button and waits about a minute. Open it yourself before an interview.
- **Old SQLite.** Chroma needs SQLite 3.35 or newer. If the host's is older, `docs_qa/__init__.py` swaps in the `pysqlite3-binary` package, which is already in `requirements.txt`.
- **Logs.** If the app fails to start, open **Manage app** (bottom right of the app) to see the install and runtime logs.

## Alternative: Hugging Face Spaces

Spaces also host Streamlit apps for free. Create a Space with the **Docker** or **Streamlit** template, push this repo to it, and add `GEMINI_API_KEY`, `DOCS_QA_GEMINI_MODEL` and `DOCS_QA_DEMO` under **Settings → Variables and secrets**. Spaces read their settings from a YAML block at the top of `README.md`, so keep a separate README for the Space.
