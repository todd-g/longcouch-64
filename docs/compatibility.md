# Game compatibility

Use this list to choose a test and report what works on your device. Each row records a specific observation. A completed scene leaves other levels, sound, saves and long sessions unverified.

## Standalone player

[Load a local cartridge](https://lc64.longcouch.com/) in the one-player software renderer. The player uses 8 MiB of emulated RAM. Reloading or restarting clears progress. The on-screen controller covers all Player 1 inputs and shows each keyboard binding. You can also play with a keyboard or a USB/Bluetooth controller.

On December 24, 2026, we loaded the 25 cartridges below in Chrome 159, offline, with sound off and keyboard controls. Every game below reached a scene where the player was in control. The Build column says which core that scene was seen on. `42b5dd2` is the build before the [launch fixes](https://github.com/todd-g/longcouch-64/commit/29d795b). Those games were not played again on `29d795b`, except the Diddy Kong Racing race and Pokémon Stadium menus described in their notes.

On `29d795b`, all 25 also passed a checkpoint replay in the package: 1,200 ticks, a checkpoint, then 180 ticks of button and stick input, restored and played again, with the same picture on every tick and the same final RAM. Later builds, including the renderer changes since then, have not been rechecked.

| Game | Edition | Furthest verified point | Build | Notes |
| --- | --- | --- | --- | --- |
| Banjo-Kazooie | USA, revision 1 | Ran and jumped outside the house in Spiral Mountain | `42b5dd2` | |
| Bomberman 64 | USA | Moved the ghost in a battle and paused | `42b5dd2` | |
| Conker's Bad Fur Day | USA | Moved and turned in a multiplayer arena | `42b5dd2` | Story mode reached the introduction. |
| Diddy Kong Racing | USA | Accelerated, turned and paused on Ancient Lake | `42b5dd2` | A black wedge appeared by the left cliff and then cleared. It did not recur in a later race on `29d795b`. |
| F-Zero X | LodgeNet | Accelerated and steered on Mute City | `42b5dd2` | Retail cartridge not tested. |
| Gauntlet Legends | LodgeNet | Moved both ways in Sumner's Tower, attacked, paused and resumed | `29d795b` | Halted at frame 18 before `29d795b`. Retail cartridge not tested. |
| GoldenEye 007 | USA | Walked and turned in the Dam mission | `42b5dd2` | |
| Kirby 64: The Crystal Shards | USA | Moved with the D-pad on Pop Star, stage one | `42b5dd2` | |
| Madden Football 64 | USA | Snapped the ball, ran a handoff, paused, resumed and scrambled on the next play | `29d795b` | |
| Mario Golf | USA | Adjusted aim at the first tournament tee | `42b5dd2` | |
| Mario Kart 64 | USA | Accelerated and steered on Luigi Raceway | `42b5dd2` | |
| Mario Party | Europe (PAL) | Opened the map, paused, rolled and walked to a junction in DK's Jungle Adventure | `29d795b` | |
| Mario Party 2 | USA | Inspected the map, rolled and moved two spaces on Pirate Land | `29d795b` | On `42b5dd2`, a long white transition into Western Land cleared by itself. That transition was not rechecked. |
| Mario Tennis | USA | Moved and served in a singles exhibition | `42b5dd2` | |
| NBA Hangtime | USA | Moved across midcourt in the first quarter | `42b5dd2` | |
| Paper Mario | USA | Crossed the castle hall, climbed stairs, jumped and spun | `29d795b` | Halted on the first step before `29d795b`. |
| Perfect Dark | USA, revision 1 | Walked around the Carrington Institute hub | `42b5dd2` | Missions not tested. |
| Pokémon Stadium | USA, revision 2 | Picked a move and watched the turn resolve in Battle Now | `42b5dd2` | Faint streaks beside animated map icons on `29d795b`. Battle fonts not compared with hardware. |
| Star Fox 64 | USA, revision 1 | Banked and fired in Arwing training | `42b5dd2` | |
| Super Mario 64 | USA | Ran in both directions in the castle courtyard | `42b5dd2` | |
| Super Smash Bros. | USA | Ran and changed direction on the castle stage in training | `42b5dd2` | |
| The Legend of Zelda: Majora's Mask | USA | Moved around the forest clearing, used the sword and paused after the introduction | `42b5dd2` | |
| The Legend of Zelda: Ocarina of Time | USA, revision 2 | Walked and rolled inside Link's house, switched between the map and item screens and returned to play | `29d795b` | |
| Wave Race 64 | LodgeNet | Accelerated and turned at Dolphin Park | `42b5dd2` | Retail cartridge not tested. |
| WWF No Mercy | USA, revision 1 | Walked with the D-pad, struck and paused in an exhibition match | `42b5dd2` | On `29d795b`, input changed the picture in fewer timed windows than before (3 of 7, down from 4 of 7). Replay the same match on both builds. |

None of these checks covers finishing a game, sound accuracy, battery saves, physical gamepads, phones or online rooms. Automated Chromium and WebKit tests also cover input, restart and reload with four synthetic controllers on the harness's own test cartridge.

## Four-controller gameplay harness

These [recorded runs](../benchmark/GAMEPLAY.md) used a separate WebGL 2 integration with four CouchBots on one device. On December 25, 2026, each scene ran three times for 360 measured ticks in headless Chrome 159 on an M2 Max at `3121509`, and twice for 360 ticks on a Galaxy S21 and an iPhone at `f9fd5cf`, which ships the same Wasm. Each run checked that all four players moved and that inputs, player paths and final RAM repeated.

| Game | Scene reached | Evidence |
| --- | --- | --- |
| Mario Kart 64 | Luigi Raceway | Four drivers moving on desktop and both phones. Room checkpoint recovery matched 20 of 20 on each phone. |
| Diddy Kong Racing | Ancient Lake | Four drivers moving on desktop and both phones |
| GoldenEye 007 | Temple | Four players moving on desktop and both phones |
| Super Smash Bros. | Dream Land | Four players moving on desktop and both phones. Final RAM also matched after delayed inputs on desktop. |

## Add a result

1. Search [existing reports](https://github.com/todd-g/longcouch-64/issues?q=is%3Aissue+%22%5BGame%5D%22). Add a new setup or a reproduction to the same issue where possible.
2. From a fresh tab, test the title screen, one controllable scene, and a complete race or match if possible. Check audio, reconnect the controller and restart. Record where you stopped and any visible or audible problems.
3. [Report one game](https://github.com/todd-g/longcouch-64/issues/new?template=compatibility.yml) with region, revision, browser, hardware and build. A failure before the title screen is useful too. Share text only. Leave out files, footage, saves, logs and private links.

Maintainers should link the report when updating a row, keep conflicting setups separate and record regressions alongside the last working build. Use the [bug form](https://github.com/todd-g/longcouch-64/issues/new?template=bug.yml) for input, build and replay issues. Report [security issues privately](../SECURITY.md).
