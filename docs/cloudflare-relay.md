# Optional Cloudflare Worker Relay

`src/notifier.py` sends Telegram messages directly to `https://api.telegram.org` by default. If your local network or ISP blocks direct access to Telegram, you can deploy a minimal Cloudflare Worker relay and configure `TELEGRAM_API_BASE` + `TELEGRAM_RELAY_SECRET` in `.env`.

## Architecture

```text
paper-pulse (src/notifier.py)
  -- HTTPS POST /bot<TOKEN>/sendMessage + X-Relay-Secret -->
Cloudflare Worker Relay (https://your-relay.workers.dev)
  1. Validates X-Relay-Secret (constant-time comparison)
  2. Restricts method to POST and path to /bot.../sendMessage
  3. Strips X-Relay-Secret before forwarding
  -- HTTPS POST -->
https://api.telegram.org
```

## Security Requirements

1. **Authenticate callers with `X-Relay-Secret`**: Store the shared secret as a Cloudflare Worker Secret (`wrangler secret put RELAY_SECRET`) — never hardcode it in `worker.js` or `wrangler.toml`. Compare using a constant-time check so unauthorized callers cannot use your Worker as a free proxy.
2. **Prevent open-proxy / SSRF abuse**: Only forward requests to the fixed origin `https://api.telegram.org`, allow only `POST`, and validate that the pathname matches `/bot<digits>:<token>/sendMessage`.
3. **Never log request URLs or tokens**: Because Telegram Bot API tokens live in the URL path (`/bot<token>/...`), do not log `request.url` or upstream exception strings that include URLs.
4. **Strip `X-Relay-Secret` before forwarding**: `src/notifier.py` only sends `X-Relay-Secret` when `TELEGRAM_API_BASE` is not `https://api.telegram.org`, and the Worker should construct clean upstream headers containing only `Content-Type: application/json`.

## Reference `worker.js`

> Replace `https://your-relay.workers.dev` in your `.env` with your own Worker URL and bind `RELAY_SECRET` via Cloudflare Secrets.

```javascript
const TELEGRAM_ORIGIN = "https://api.telegram.org";
const ALLOWED_PATH_RE = /^\/bot\d+:[A-Za-z0-9_-]+\/sendMessage$/;

function constantTimeEqual(a, b) {
  const enc = new TextEncoder();
  const bufA = enc.encode(a);
  const bufB = enc.encode(b);
  if (bufA.byteLength !== bufB.byteLength) {
    return false;
  }
  let diff = 0;
  for (let i = 0; i < bufA.byteLength; i++) {
    diff |= bufA[i] ^ bufB[i];
  }
  return diff === 0;
}

export default {
  async fetch(request, env) {
    if (request.method !== "POST") {
      return new Response(
        JSON.stringify({ ok: false, description: "Method Not Allowed" }),
        { status: 405, headers: { "Content-Type": "application/json" } },
      );
    }

    const expectedSecret = env.RELAY_SECRET || "";
    const providedSecret = request.headers.get("X-Relay-Secret") || "";
    if (!expectedSecret || !constantTimeEqual(providedSecret, expectedSecret)) {
      return new Response(
        JSON.stringify({ ok: false, description: "Unauthorized" }),
        { status: 401, headers: { "Content-Type": "application/json" } },
      );
    }

    const incomingUrl = new URL(request.url);
    if (!ALLOWED_PATH_RE.test(incomingUrl.pathname)) {
      return new Response(
        JSON.stringify({ ok: false, description: "Forbidden path" }),
        { status: 403, headers: { "Content-Type": "application/json" } },
      );
    }

    try {
      const upstreamUrl = `${TELEGRAM_ORIGIN}${incomingUrl.pathname}`;
      const upstreamResponse = await fetch(upstreamUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: await request.text(),
      });

      return new Response(upstreamResponse.body, {
        status: upstreamResponse.status,
        headers: { "Content-Type": "application/json" },
      });
    } catch {
      // Intentionally omit error details and URLs so bot tokens are never logged or echoed.
      return new Response(
        JSON.stringify({ ok: false, description: "Upstream relay error" }),
        { status: 502, headers: { "Content-Type": "application/json" } },
      );
    }
  },
};
```

## Client Configuration (`.env`)

```env
TELEGRAM_API_BASE=https://your-relay.workers.dev
TELEGRAM_RELAY_SECRET=replace-with-random-secret
```

To bypass the relay and call Telegram directly, leave `TELEGRAM_API_BASE` and `TELEGRAM_RELAY_SECRET` blank.
