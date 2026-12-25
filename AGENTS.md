# Working on Long Couch 64

1. Read [LLP 0000](cpu/llp/0000-core.explainer.md), then the decision for the code you touch. Follow local `@ref LLP` comments. Check [source credits](cpu/NOTICES.md) before bringing in outside material.
2. Start with a reproducible failure and a control using original input data. Keep private game files, checkpoints, memory and media out of the repository, prompts and logs.
3. Run the [focused check](docs/testing.md), then `npm run verify` from the root. For player or rendering work also run `npm run player` and `npm run test:browser`. For changes to benchmark metrics run `npm run test:bench`. For four-player recovery run `npm run bench:browser`.
4. For timing changes — and any CPU, RSP, RDP, WebGL2, or adapter change that touches the per-frame hot path (`LLP 0004#d9`) — compare the same device, settings, build mode and inputs before and after, including real-game browser frame times (p50/p95 and GPU FBO present hit rate). Check state equality first. Preserve failed cases. Never loosen a test just to get a pass.
5. Update affected LLP decisions with the code. Read the final diff and report commands, observations, failures, skips and remaining risks to the contributor. See [contributing](CONTRIBUTING.md).
