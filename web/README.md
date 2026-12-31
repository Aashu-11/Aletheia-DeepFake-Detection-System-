# Aletheia web app

The interface of the case workspace: React, TypeScript, Vite, Tailwind CSS and shadcn/ui. The backend serves the built files, so nothing here runs in production by itself.

## Develop

Start the backend on port 8420 first, as described in the [main README](../README.md#set-up). Then:

```
npm ci
npm run dev
```

Open http://localhost:5173. Requests to `/api` go to the backend.

| Command | What it does |
|---|---|
| `npm run build` | Checks the types and writes `dist/`, which the backend serves |
| `npm run lint` | Runs Oxlint |

## Layout

| Path | Contents |
|---|---|
| `src/pages/` | Sign in, cases, one case, methods and people |
| `src/case/` | Parts of the case page: files, player, timeline, results, assistant, report |
| `src/components/` | Shared parts. `ui/` is shadcn/ui and `bits/` is React Bits. |
| `src/lib/` | API client, languages and session |

## Conventions

- Every visible sentence goes through `t(english, arabic)` from `src/lib/lang.tsx`. Add both languages together.
- Use logical classes such as `ms-` and `text-start`, so the layout works from right to left.
- A result always has a label and an icon. Never rely on colour alone.
- Do not add an overall score or show "no signals found" as good news. [PRODUCT.md](PRODUCT.md) explains why.
