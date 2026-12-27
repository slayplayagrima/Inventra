# Private Hugging Face Space (demo hosting)

This is a guide only. Nothing here has been deployed. The image is platform-neutral, so the same
Dockerfile also runs on Render, Fly.io, Cloud Run or a plain Docker host.

## What the container does

- **Build:** the root `Dockerfile` builds the web app in a Node stage (`npm ci`, type check,
  Vite build) and installs the locked runtime dependencies with uv. Only the built web files go
  into the runtime image. It bakes in no data, artifacts or secrets; `.dockerignore` is an
  allow-list.
- **Start:** `docker/entrypoint.sh` runs `inventra-api`, which:
  - applies the database migrations;
  - serves on `$PORT` (7860, as Spaces expect);
  - runs as a non-root user (uid 1000).
- **Data:** the database is SQLite at `/app/var/inventra.db`, inside the container. **The demo
  resets whenever the Space restarts or rebuilds.** That is acceptable for a demo with no real
  customers, and the API description says so.
- **Health:** `/health` (liveness) and `/ready` (database check).

## Steps

1. Create a **private** Space with SDK "Docker" on the free CPU hardware (2 vCPU, 16 GB).
2. Under Settings → Variables and secrets, add:
   - the secret `INVENTRA_API_KEY`, a long random string such as
     `python -c "import secrets; print(secrets.token_urlsafe(32))"`;
   - optionally, the variable `INVENTRA_BUILD_SHA` (the git commit), so runs record the code
     version.
3. Push the repository to the Space's git remote. The Space needs this front matter at the top of
   its `README.md`:

   ```yaml
   ---
   title: Inventra
   sdk: docker
   app_port: 7860
   private: true
   ---
   ```

   Keep it in the Space's README only. The project README stays as it is.
4. When the Space is running, import the M5 sample from your Mac (the data stays private, and the
   image never contains it):

   ```bash
   INVENTRA_API_KEY=<the secret> uv run python scripts/m5_to_import_csv.py \
     --panel data/processed/m5_panel_<hash12>.parquet --out data/processed/m5_import.csv \
     --api-url https://<user>-<space>.hf.space \
     --calibration artifacts/inventory_calibration_<hash12>.json
   ```

5. Open `https://<user>-<space>.hf.space/` and sign in to the web app with the key, or open
   `/docs` and click **Authorize**. Use the direct `*.hf.space` address: the Space page on
   huggingface.co shows the app in a cross-site iframe, where the SameSite=Strict sign-in cookie
   is not sent, and the app's CSP allows framing by itself only. To embed it anyway, set
   `INVENTRA_FRAME_ANCESTORS` (for example `'self' https://huggingface.co`); the cookie limit
   remains.

## Limits and notes

- **Private Spaces:** a private Space is reachable only by signed-in members of its owner
  account, in addition to the API key.
- **Sleep:** free Spaces sleep when idle; the next request rebuilds the empty database.
- **Data loss on restart:** after a restart, run the import helper again.
- **Workers:** one uvicorn worker only. The job lock is per process (see
  [docs/api.md](../../docs/api.md#jobs-single-process-only)).
- **Memory:** the job's peak memory on the 500-series sample was 1.24 GiB on a Mac. The free
  tier's 16 GB is ample, but this has not been measured in the container.
- **Docker:** not installed on the development Mac. The image is built and smoke-tested in CI
  by the `docker` job in `.github/workflows/ci.yml`, on every push. The job checks:
  - `/health` and `/ready`;
  - 401 without the API key and 200 with it;
  - the demo-reset notice;
  - one sales import;
  - the web app at `/` with its Content-Security-Policy;
  - cookie sign-in, and 403 for a change without the CSRF token;
  - the non-root user (uid 1000);
  - the recorded build SHA.

  Deploy only a commit whose `docker` job passed. To build locally instead:
  `docker build -t inventra . && docker run -e INVENTRA_API_KEY=… -p 7860:7860 inventra`.
