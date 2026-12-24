# Game compatibility

Use this list to choose a test and report what works on your device. Each row records a specific observation. A completed scene leaves other levels, sound, saves and long sessions unverified.

## Standalone player

[Load a local cartridge](https://lc64.longcouch.com/) in the one-player software renderer. The player uses 8 MiB of emulated RAM. Reloading or restarting clears progress. The touch controls cover left, right, Start and A. Use a controller or keyboard for the other inputs.

| Game or test | Furthest verified point | Setup and limits |
| --- | --- | --- |
| Diddy Kong Racing | Menus and player selection | Historical check in Chrome on macOS at `4d0e344`, before the new file picker and controller mapping. Browser version and cartridge revision unknown. The 640 × 237 field filled a 4:3 display. A full race and physical controller were not verified in this check. |
| Four-seat test cartridge | Input, restart and reload | Automated Chromium and WebKit tests with synthetic controllers. The test cartridge comes from the harness. |

## Four-controller gameplay harness

These [recorded runs](../benchmark/GAMEPLAY.md) used a separate WebGL 2 integration, Chrome 159 on an M2 Max, and an earlier build identified by its Wasm digest. Each observation covers 360 measured ticks per run with four bots on one computer. Standalone player compatibility for these scenes remains open.

| Game | Scene reached | Evidence |
| --- | --- | --- |
| Mario Kart 64 | Luigi Raceway | Four drivers moving |
| Diddy Kong Racing | Ancient Lake | Four drivers moving |
| GoldenEye 007 | Temple | Four players moving |
| Super Smash Bros. | Dream Land | Four players moving. Final RAM also matched after delayed inputs. |

## Add a result

1. Search [existing reports](https://github.com/todd-g/longcouch-64/issues?q=is%3Aissue+%22%5BGame%5D%22). Add a new setup or a reproduction to the same issue where possible.
2. From a fresh tab, test the title screen, one controllable scene, and a complete race or match if possible. Check audio, reconnect the controller and restart. Record where you stopped and any visible or audible problems.
3. [Report one game](https://github.com/todd-g/longcouch-64/issues/new?template=compatibility.yml) with region, revision, browser, hardware and build. A failure before the title screen is useful too. Share text only. Leave out files, footage, saves, logs and private links.

Maintainers should link the report when updating a row, keep conflicting setups separate and record regressions alongside the last working build. Use the [bug form](https://github.com/todd-g/longcouch-64/issues/new?template=bug.yml) for input, build and replay issues. Report [security issues privately](../SECURITY.md).
