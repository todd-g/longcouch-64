# Hosting the player

Build from a clean, reviewed Git checkout with `npm ci --ignore-scripts` and `npm run verify`. Run the [browser test](testing.md). The CI workflow also creates a downloadable player artifact after the browser checks. It never deploys.

Serve `site/index.html` and `site/source.zip` side by side. To offer the optional [four-player benchmark](../benchmark/README.md), run `npm run bench:web` from a clean checkout and serve `site/benchmark.html` alongside them. Its workers need blob URLs and its memory check needs HTTPS or a local file. The player HTML embeds Wasm and asks for a local ROM. The benchmark embeds its own test game. Both work from a subdirectory on a static HTTPS host. The source link is relative. For a shared link, use a stable path you control and put it at the top of the README after verifying the live URL.

For the LC64 static site, serve the benchmark at `/benchmark` by rewriting that path to `/benchmark.html`. Redirect a trailing slash to `/benchmark` so the relative player and source links work. Check both paths, `/source.zip`, the player and the offline archive before sharing the URL. Keep the benchmark page and source archive from the same build.

The build archives the committed source with Git. If the checkout has changes or came from a ZIP, the player still works but shows “Development build” instead of offering a possibly stale source download. Start with a fresh clone before distributing. Keep the license and third-party notices with the download. Check that no unrelated files are in the source archive.

The player does not need credentials, signaling, analytics, storage or multiplayer headers. Its policy disables network connections and allows the embedded script to compile Wasm. Check that the host does not inject scripts or override the Wasm policy. Test a hard reload, a local cartridge, the source link and offline play before announcing the URL.
