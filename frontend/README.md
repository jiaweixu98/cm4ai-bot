# CM4AI Frontend (Next.js)

This package is the frontend for [`cm4ai-bot`](../README.md). The companion repo [`bridge2aikg`](https://github.com/bridge2ai/bridge2aikg) owns the graph application that links into the matrix flow.

## Local Development

Create a local env file:

```bash
cp .env.local.example .env.local
```

Start the frontend on the isolated development port:

```bash
npm install
npm run dev -- --hostname 127.0.0.1 --port 3100
```

Default local URL:

- `http://127.0.0.1:3100`

For the integrated local workspace, configure:

- `MATRIX_BACKEND_URL` to `http://127.0.0.1:8100`
- `BRIDGE_REPORT_API_URL` to `http://127.0.0.1:4173/api/report-error`

The backend should be running on `8100`, and the graph app should be running on `4173` for end-to-end integration. Ports `3000`, `8000`, and the `/home/ubuntu` checkouts are production on the shared host.

Browser API requests use the frontend's own origin and Next proxies them to `MATRIX_BACKEND_URL`. The browser does not need a private backend URL or access to port `8100`.

## Local Development With Backend

Run the backend in another terminal:

```bash
cd ../backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload --host 127.0.0.1 --port 8100
```

If you are testing the integrated Bridge2AI flow, also run `bridge2aikg` separately on `127.0.0.1:4173`.

For fixture-only Chat UI checks, start this frontend, install the test browser with `npx playwright install chromium`, then run `CHAT_SMOKE_CHANNEL=chromium CHROME_CHANNEL=chromium npm run test:browser`. The suite intercepts application requests. Sending a message to a normally running backend uses its configured model.

## What To Test Where

- Test on localhost:
  - frontend UI work
  - calls to the local CM4AI backend
  - report-feedback flow against a local `bridge2aikg`
- Test in a deployed production-like environment:
  - real Google and ORCID sign-in
  - callback and token exchange
  - any behavior that depends on a real ORCID identity

## Build

```bash
npm install
npm run build
```

## Runtime Dependency

Frontend API requests depend on backend data files synced from the canonical pipeline.

Example:

- `PIPELINE_ROOT=/path/to/correct_pipline_code`

1. `python "$PIPELINE_ROOT/run_pipeline.py" --embedding-model specter2 --layout-method umap`
2. `python "$PIPELINE_ROOT/08_sync_to_apps.py"`
3. `python "$PIPELINE_ROOT/09_smoke_test_apps.py"`

Paper embedding cache reuse is handled by pipeline step 05 and does not require frontend changes.

`09_smoke_test_apps.py` may print warning-only lines (`dataset_count=0`, filtered invalid IDs) while still passing.
