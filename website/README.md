# website

`npm ci`, then `npm run build` (projects claims.json and the network files into public/data.json, then builds dist/), `npm run check` (projection check) and `npm run preview` (127.0.0.1). Set SITE_BASE to the path the host serves the site under before building. `python3 tools/check_export.py <card.json>` checks an exported case card.
