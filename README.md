<p align="center">
  <img src="assets/logo.png" alt="NumenLabs logo" width="160">
</p>

# SSR Panel — Synthetic Consumer Panel, Pairwise A/B & Visual Design Critique

**Разработка [NumenLabs](https://github.com/tokyodaito)** · Developed by **NumenLabs**

Zero-dependency Node.js CLI for product & UI evaluation powered by multimodal LLMs (`gemini-4-hydrogen`, `glm-5.3-flash`, etc.):

- **`run`** — Semantic Similarity Rating (arXiv:2510.08338) across up to **60 consumer personas** (`--mode purchase`) or **20 UX/UI reviewers** (`--mode ux`).
- **`compare`** — Paired A vs B SSR run on the exact same personas with per-persona win counts, standard error, and paired `t`-statistic.
- **`ab`** — Direct head-to-head A/B choice with **50/50 counterbalanced order randomization** (eliminates position bias), exact two-sided binomial sign-test `p-value`, per-segment win rates, and qualitative synthesis.
- **`critique`** — Reference-anchored visual design critique comparing your rendered screen side-by-side against best-in-class `references/` (based on *UIClip*, *UICrit*, *UXBench*).

## Quick Start

1. Copy `.env.example` to `.env.ssr` and set `GEMINI_API_KEY`.
2. Run a direct head-to-head A/B test on 60 personas:

```bash
node bin/ssr.mjs ab \
  --model hydrogen \
  --limit 60 --concurrency 20 \
  --product "MyApp" \
  --a path/to/old.png \
  --b path/to/new.png \
  --context "User clicked a search ad and landed on this page..."
```

3. Run a reference-anchored visual design critique:

```bash
node bin/ssr.mjs critique \
  --model hydrogen \
  --product "MyApp" \
  --ref path/to/references/ \
  --stimulus path/to/candidate.png \
  --context "Mobile paywall screen, 390x844"
```

4. Run a single-screen SSR panel:

```bash
node bin/ssr.mjs run \
  --model hydrogen \
  --limit 40 --concurrency 12 \
  --product "MyApp" \
  --stimulus path/to/screen.png \
  --context "Scenario description..."
```

## Custom Presets & Flags

- `--product "<name>"` — Product name injected into prompts (default: `Product`).
- `--personas <path>` — Custom personas JSON file (default: `presets/default/personas.json` or `personas-ux.json`).
- `--anchors <path>` — Custom Likert anchors JSON file (default: `presets/default/anchors.json` or `anchors-ux.json`).
- `--out <dir>` — Output directory for `report.md` and `raw.json` (default: `./runs`).

See [DESIGN_LOOP.md](./DESIGN_LOOP.md) for the full 4-stage reference-driven UI design workflow.

## License

Proprietary — see [LICENSE](./LICENSE). Commercial use or reference requires 93% gross revenue share; charitable/non-profit use is strictly prohibited.
