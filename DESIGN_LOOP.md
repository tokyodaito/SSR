# Reference-Driven Design Loop (NeuroSlim)

When designing or redesigning any UI screen (WebApp onboarding, paywall, landing page, or bot flow), follow this 4-stage loop instead of blind absolute 1..5 UX scoring:

## Stage 1 — Assemble Task-Specific `references/` FIRST
Before writing any UI code:
1. Create a task-specific folder: `references/<task-slug>/`
2. Collect **2–4 real production screenshots** (NEVER AI-generated mockups) for that exact screen type:
   - **Onboarding steps, sliders, charts, flows:** [Mobbin](https://mobbin.com) (via Mobbin MCP / REST API or exported screens from Cal AI, YAZIO, Duolingo, Headspace, Lifesum)
   - **Paywalls, trials, pricing cards:** [PaywallScreens (Superwall)](https://paywallscreens.com) and [Adapty Paywall Library](https://adapty.io/paywall-library)
3. Write a short `design-spec.md` in that folder extracting:
   - Visual anchor & focal hierarchy (what the eye hits in 1 second)
   - Typography scale & text density cap
   - Surface / spacing / border / shadow rhythm
   - Core interaction pattern & primary CTA placement

## Stage 2 — Build & Render Candidates
1. Implement 1–2 real candidates in code (`userweb/` or `ops/landing/`).
2. Capture real mobile screenshots (`390×844 @2x` via Playwright) of both the baseline (`A`) and candidate (`B`).

## Stage 3 — Reference-Anchored Critique (`ssr.mjs critique`)
Compare our rendered screenshot directly side-by-side against `references/`:
```bash
set -a && source .env.ssr && set +a
node scripts/ssr-panel/ssr.mjs critique \
  --model hydrogen \
  --ref .agent-runs/design-refs/<task-slug>/ \
  --stimulus <our-candidate.png> \
  --context "<screen goal & business constraints>"
```
Apply the concrete code/CSS fixes from the critique and re-render.

## Stage 4 — Counterbalanced Pairwise Tournament (`ssr.mjs ab`)
Validate the new screen head-to-head against the baseline (50/50 randomized order + exact binomial p-value):
1. **Design quality check (`--mode ux --limit 20`):**
   ```bash
   node scripts/ssr-panel/ssr.mjs ab --mode ux --model hydrogen --limit 20 \
     --a <baseline.png> --b <candidate.png> --context "<screen goal>"
   ```
2. **Conversion / paid-intent check (`--mode purchase --limit 60 --concurrency 20`):**
   ```bash
   node scripts/ssr-panel/ssr.mjs ab --mode purchase --model hydrogen --limit 60 --concurrency 20 \
     --a <baseline.png> --b <candidate.png> --context "<user funnel scenario>"
   ```
Keep the winner only when it beats the baseline cleanly without weakening conversion.
