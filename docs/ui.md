# Retailer web app

`web/` is a React + Vite + TypeScript single-page app for a shop owner. It does what the API
does, without curl: upload files, make a plan, see what to order and why, enter a stock count
and download the purchase orders. It talks **only** to `/api/v1`; it never calls Python code
directly, so every number it shows is one the API stores and serves.

## Running it

Production (one process): build the app, then let FastAPI serve it.

```bash
cd web && npm ci && npm run build && cd ..
INVENTRA_API_KEY=<a long random string> INVENTRA_WEB_DIST=web/dist uv run inventra-api
```

Open <http://localhost:8000/> and sign in with the key. Over plain http on another host name than
`localhost`, browsers drop the Secure cookie: set `INVENTRA_COOKIE_SECURE=false` for such local
tests only.

Development (hot reload): run the API on port 8000 as above (without `INVENTRA_WEB_DIST`), then
`cd web && npm run dev` and open <http://localhost:5173/>. Vite forwards `/api` to port 8000, so
the cookie stays same-origin.

Checks: `npm run typecheck`, `npm test` (Vitest with jsdom; the API is faked in the tests, no data
is generated) and `npm run build`. CI runs all three (`web` job), and the Docker smoke test checks
that the image serves the app with its CSP and that cookie sign-in refuses a change without CSRF.

The Docker image builds the app in a `node:22-slim` stage (`npm ci`, type check, build) and copies
only `dist/` into the runtime image (`INVENTRA_WEB_DIST=/app/web`). Node is not in the final image.

## Screens

| Address | What it shows |
| --- | --- |
| sign-in | the access key, once; wrong keys say so, and 10 wrong keys in 15 minutes lock sign-in (429) |
| `/` | next steps in order (sales, items, suppliers, counts, calibration, validation, plan), latest plans, datasets, recent runs |
| `/upload` | sales (preview with the suggested mapping, date formats, closing days and return prefix; nothing is saved until Import), the six catalog files (preview, then save; errors with row numbers), a stock file for a dataset, a calibration export |
| `/run` | supply or grid plan (service level, optional labelled demo stock), validation, monitoring; the job is polled every 2 s, and "another job is running" is shown plainly |
| `/plans`, `/plans/{run}` | plans, then one plan's order list: summary tiles, filters (to order, count this item, without a quantity, supplier, mode, item), mode and stock badges, the three CSV downloads |
| `/plans/{run}/series/{series}` | why this quantity: recorded sales and forecast chart, the quantity chart, the order-up-to arithmetic, MOQ and pack rounding, where the uncertainty came from, the stock count and its roll-forward, every warning; a withheld line shows the quantity it would have ordered and links to a new count |
| `/stock` | one count by hand (saved through `POST /api/v1/catalog/stock-counts` as a one-row file, so it is validated like any count file), and the items the latest supply plan flags |
| `/runs`, `/runs/{run}` | every run with its configuration and metrics; validation runs list each check and the gate it failed; monitoring runs their counts and demotions |

Every page has a loading state, an empty state that says what to do next, and an error state that
shows the server's message (with row numbers when the server gives them) and a retry. A 401 from
any request returns to the sign-in page.

The app shows the statuses the API stores and adds no claim of its own: M2 is "validated on your
own sales history", M1 "provisional" (calibrated on the M5 benchmark, borrowed or not validated),
M0 "your own min/max rule"; "count this item" withholds the quantity and "stock unverified" only
warns. The footer repeats that recorded sales understate demand during stockouts.

## Charts

Both charts are hand-drawn SVG (`web/src/charts`), with no chart library:

- **Recorded sales and forecast:** daily bars for the last 56 days and the 28-day point forecast
  as a line. Declared closing weekdays are shaded; days that are missing (a store or item gap) are
  marked with a cross rather than drawn as zero; closed and pre-launch days are not marked missing.
- **How the quantity is built:** expected demand over the protection window plus safety stock
  (the order-up-to level), against the stock position plus the order.

Each SVG has a title and a text description with the totals, for screen readers.

## API added for the app

- `POST /api/v1/session` (`{"api_key": …}`), `GET /api/v1/session`, `DELETE /api/v1/session`:
  cookie sign-in (see [api.md](api.md#security-model-demo)).
- `GET /api/v1/runs/{run}/lines` (`service_level`, `lead_time_days` for grid runs): the order list
  as JSON; the same rows as `orders.csv`, built by the same function.
- `GET /api/v1/runs/{run}/series/{series}` (`history_days`, default 56): the stored lines with the
  full breakdown, the forecast path and the recorded sales of the last days, decoded from compact
  storage (a day without a stored row is a zero from the series' first day on).

## Limits

- **One shared key:** this is still a single-tenant demo; there are no user accounts.
- **Sessions in memory:** a restart signs everyone out, and several workers would not share
  sessions (the job runner has the same limit).
- **Hugging Face iframe:** the Space page shows the app in a cross-site iframe, where a
  SameSite=Strict cookie is not sent. Open the direct `https://<user>-<space>.hf.space` address.
  `INVENTRA_FRAME_ANCESTORS` (default `'self'`) controls who may frame the app.
- **Job progress:** jobs report running, succeeded or failed, not a percentage; the page shows the
  elapsed time.
- **Browser check:** the screens were checked by hand in a browser against a local server with the
  Online Retail II extract and its catalog fixtures; there are no end-to-end browser tests yet.
