# AgentX — Reinforcement Learning in a Rewindable Grid World

**A browser-based research prototype for studying hazard recovery and exploration with a finite rewind budget.**

![TypeScript 5.8](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript)
![React 19](https://img.shields.io/badge/React-19-087EA4?logo=react)
![Vite 6](https://img.shields.io/badge/Vite-6-646CFF?logo=vite)
![Research prototype](https://img.shields.io/badge/status-research%20prototype-475569)

## Abstract

AgentX simulates a navigation task in procedurally generated dungeons with collectible rewards, damaging traps, and a finite budget for restoring earlier world states. A tabular Q-learning agent learns online from movement rewards, while an explicit rule forces a rewind after certain hazards. The simulator visualizes the active route, discarded branches, episode scores, and remaining rewind capacity. A separate Test Mode uses map-aware A* to demonstrate shortest-path navigation under a simpler objective. This repository provides an inspectable prototype for studying temporal recovery and state representation. Its dashboard records individual runs, and the repository contains no convergence study or controlled policy benchmark.

[Installation and usage](#installation-and-usage) · [Environment and MDP](#environment-and-mdp-formulation) · [Q-learning](#tabular-q-learning) · [Verification](#verification-and-experimental-methodology)

## Research motivation and objectives

Standard episodic grid-world tasks often terminate after a fatal transition. State reversal changes the problem. An agent can recover its earlier position and health while spending a scarce resource, retaining evidence of the failed route, and carrying forward the penalties it incurred. The research question is how to represent and evaluate decisions in this setting when histories that look identical to the learner can lead to different outcomes.

- Model finite-budget recovery as a transition in a sequential decision process.
- Make the effects of reward shaping, exploration, snapshot restoration, and hazard memory observable.
- Identify where tabular state abstraction and reuse across generated maps limit interpretation.
- Define a controlled comparison of learned navigation, rewind ablations, and map-aware search.

The public repository is described as a hackathon project. Its documentation gives no event name, date, or official challenge brief. [Repository overview](https://github.com/Saranyanalluri/VisionX-ps2-)

## System architecture

| Layer | Implemented responsibilities |
| --- | --- |
| [App.tsx](App.tsx) | Procedural generation, timed ticks and single steps, mode selection, retries, level progression, transient run data, and score aggregation |
| [services/qLearningService.ts](services/qLearningService.ts) | Q-table, epsilon-greedy selection, forced-rewind rule, frozen update mode, and A* search |
| [services/gameLogic.ts](services/gameLogic.ts) | Grid transitions, collision and hazard handling, snapshots, rewind, rewards, and episode termination |
| [components/GridWorld.tsx](components/GridWorld.tsx) | Tile and sprite rendering, active and abandoned routes, hazard states, and rewind animation |
| [components/ControlPanel.tsx](components/ControlPanel.tsx) and [components/MetricsPanel.tsx](components/MetricsPanel.tsx) | Run, halt, step, clock speed, brain reset, Test Mode, rewind gauge, status cards, charts, and event logs |
| [components/ResearchSpec.tsx](components/ResearchSpec.tsx) | In-app **Rules** tab with a conceptual specification and proposed PPO experiments. Use the simulator source for executable rules and reward values. |
| [services/geminiService.ts](services/geminiService.ts) | Standalone Gemini action suggestion helper with no call site in the simulator |

```mermaid
flowchart LR
    Controls["Controls and tick timer"] --> App["React application"]
    Gen["Dungeon generator and retry template"] --> App
    App --> Select{"Action selection"}
    Select -->|"Trapped"| Forced["Force REWIND"]
    Select -->|"Training"| Q["Epsilon-greedy Q-table"]
    Select -->|"Test Mode"| A["A* with random fallback"]
    Forced --> Step["calculateNextState"]
    Q --> Step
    A --> Step
    Step -->|"Next simulator state"| App
    Step -->|"Reward and successor key"| Learn["Update Q during training, except WAIT"]
    Learn --> Q
    App --> UI["Grid, paths, scores, charts and logs"]
    subgraph Standalone["Unconnected service"]
        Helper["Gemini helper"] --> API["Gemini generateContent"]
    end
```

## Environment and MDP formulation

The environment is a square, four-connected grid with walls, a start at `(1,1)`, a goal at `(n-2,n-2)`, coins, and hazards. The agent starts with 100 health and five rewinds. Touching the goal ends the episode with a win regardless of coin count. Health depletion from spikes or entry into a lethal trap with an empty rewind budget ends it with a loss. There is no enforced episode step limit. The generator places poison and spike traps. The transition rules also recognize pits as lethal when a pit cell is supplied. Dynamic doors, toggles, key-gated goals, and fog-of-war mechanics have no implemented gameplay loop.

### Full state and learned observation

For a fixed episode, model the simulator as `$\mathcal{M}=(\mathcal{S},\mathcal{A},P,R,\gamma)$`. One full state is `$s_t=(M_t,u_t,C_t,H_t,P_t,D_t,K_t,d_t)$`, where `$M_t$` is the mutable grid, `$u_t$` is the full agent record, `$C_t$` is episode score, `$H_t$` is the snapshot stack, `$P_t$` and `$D_t$` are active and abandoned paths, `$K_t$` is known lethal-trap coordinates, and `$d_t$` is terminal status and outcome. The agent record includes position, health, exact budget, status, step and coin counts, and hazard counters. Logs and episode identifiers support display and bookkeeping. For given `$s_t$` and action, the environment step is deterministic, so `$P(s_{t+1}\mid s_t,a_t)$` places all mass on the transition produced by the rules. Campaign-level generation and retries are managed outside that episode transition.

The actual Q-table sees a much smaller key.

$$
z_t=\phi(s_t)=(x_t,y_t,\operatorname{status}_t,\mathbf{1}[B_t>0])
$$

The key includes neither the rewind stack nor the exact budget. All positive budgets share the same flag, and the key also omits health, map layout, coin placement, path history, and known lethal traps. Two trapped states can therefore share a key and rewind to different coordinates. A spike can end an episode at low health or leave the agent alive at high health for the same key and action. Re-entering a known lethal trap also changes the reward even when the observed key is identical. The full state supports the Markov property for the within-episode transition. The Q-table observation does not generally satisfy it. A* receives the grid directly, and the exploratory movement heuristic also uses the service’s last updated action, which is outside the Q key.

### Actions and reward function

The action space is `$\{\text{UP},\text{DOWN},\text{LEFT},\text{RIGHT},\text{REWIND},\text{WAIT}\}$`. Movement changes a coordinate by one when traversable. `WAIT` leaves the coordinates unchanged but still runs the ordinary cell logic when unlocked, including a step increment and a possible revisit or hazard penalty. `REWIND` has fixed depth and is enabled only by the trapped status and the availability of both budget and history. Exploration samples only cardinal moves. Greedy selection considers all six stored values on unlocked Q-learning ticks, so it can attempt illegal rewinds or select `WAIT`.

For an ordinary unlocked action, the reward is the sum of its applicable terms.

$$
r_t=-1-2I_{\mathrm{blocked}}-I_{\mathrm{active}}
-10I_{\mathrm{abandoned}}+10I_{\mathrm{coin}}+100I_{\mathrm{goal}}
-25I_{\mathrm{spike}}-50I_{\mathrm{lethal}}-20I_{\mathrm{known\ lethal}}.
$$

| Condition | Effect |
| --- | --- |
| Out of bounds or wall | Position unchanged. With the step penalty, reward is −3. |
| Destination revisits the active route or an abandoned route | −1 for the active route and −10 for any abandoned route. Both can apply. |
| Coin or goal | Coin adds +10 and is removed from the grid. Goal adds +100 and ends the episode. |
| Spike | −25 plus the ordinary step term, and −30 health. Loss occurs at health ≤ 0. |
| Poison or pit | −50 plus the ordinary step term, with an additional −20 if its coordinates are already known. Locks the agent when budget remains, otherwise ends the episode. |

The indicator terms for cell, route, and hazard effects apply only on traversable destinations. The early-return branches use standalone rewards. A successful rewind returns −5, a trapped rewind with unavailable budget or history returns −5, a rewind outside the trapped state returns −10, and a non-rewind action while trapped returns −5. There is no separate generic death penalty. The numerical reward constants live in [constants.ts](constants.ts), and the special cases live in [services/gameLogic.ts](services/gameLogic.ts). The nominal `gridSize` and `trapDamage` entries in `DEFAULT_CONFIG` are unused by the active generation and damage rules.

### Rewind semantics

```mermaid
stateDiagram-v2
    [*] --> Navigating
    Navigating --> Navigating: Ordinary action or rejected rewind
    Navigating --> Trapped: Poison or pit and budget above zero
    Navigating --> Loss: Fatal trap at zero budget or health depleted
    Navigating --> Win: Goal reached
    Trapped --> Trapped: Other action or rewind unavailable
    Trapped --> Navigating: Restore snapshot and spend one rewind
    Win --> [*]
    Loss --> [*]
```

1. Each ordinary committed action saves the pre-action grid, agent record, and score. Blocked movement can add a snapshot without adding a route point. The stack grows within an episode and has no fixed capacity.
2. When a lethal trap locks the agent, the action selector forces `REWIND` on the next tick. With stack length `$m\geq1$`, it selects zero-based index `$j=\max(0,m-5)$`.
3. The transition restores the snapshot’s grid and agent record, including position, health, step count, coins, and visited-trap markers. It overrides the restored status with `NONE`, the budget with the **current** budget minus one, and the trap count with the **current** count. Spent rewind capacity cannot be recovered by another rewind.
4. It keeps snapshots before `$j$`, keeps the active path through index `$j$`, and records the old path suffix from `$j$` as abandoned. Snapshot and path indices can diverge after blocked moves, so the displayed branch split can differ from the restored position.
5. The current score, known lethal traps, logs, abandoned routes, and Q-table retain the consequences of the branch. The score is reduced by five. Retrying resets the budget, snapshot history, and paths, while known lethal-trap coordinates persist on that layout.

### Learning reward and dashboard score

The simulator returns the immediate signal `$r_t$` to the training loop. The current episode score normally accumulates those undiscounted rewards, including costs and penalties, and can be negative. Early rejected, failed, or locked actions return learning penalties without changing the displayed score. A rewind restores the coin count and grid, but retains the earlier score and subtracts its cost. A restored coin can therefore be collected and scored again.

The displayed **Total Score** adds completed winning-level scores to the current episode score. The **Live** view shows current score against the rewindable step count and steps for up to ten recent completed episodes. **History** plots recorded steps and final episode score (stored as `totalReward`). The dashboard also shows health, current coins, rewind capacity, status, and logs. Episode records store outcome, rewinds used, and trap count, although the charts focus on steps and score. Because steps can roll back, the displayed step count differs from the total number of decisions. In-memory history can mix training and Test Mode records and survives a brain reset. It is cleared on page reload.

## Tabular Q-learning

The learning objective is expected discounted return, `$G_t=\sum_{j=0}^{T-t-1}\gamma^j r_{t+j}$` for an episode ending after `$T$` transitions. In the full MDP, the Bellman optimality equation expresses the best action value as the expected immediate reward plus discounted continuation value.

$$
Q^*(s,a)=\mathbb{E}\!\left[
R(s,a,S')+\gamma(1-d(S'))\max_{b\in\mathcal{A}(S')}Q^*(S',b)
\mid s,a\right].
$$

Here `$d(S')$` indicates termination, and continuation is defined as zero for a terminal successor. AgentX uses the one-step off-policy update below with the reduced observation `$z=\phi(s)$`. [Sutton and Barto, Chapters 3 and 6](https://mitpress.ublish.com/book/reinforcement-learning-an-introduction-2)

**Implemented update**

$$
Q(z_t,a_t)\leftarrow Q(z_t,a_t)
+\alpha\big[r_t+\gamma\max_{b\in\mathcal{A}}Q(z_{t+1},b)-Q(z_t,a_t)\big].
$$

**Terminal-aware target for future experiments**

$$
y_t=r_t+\gamma(1-d_{t+1})\max_{b\in\mathcal{A}(s_{t+1})}Q(s_{t+1},b),
\qquad d_{t+1}\in\{0,1\}.
$$

Here `$d_{t+1}=1$` denotes a terminal transition, and the continuation value is defined as zero in that case. `$\mathcal{A}(s)$` denotes enabled actions under the proposed action mask.

| Parameter | Implemented behavior |
| --- | --- |
| Learning rate `$\alpha$` | `0.5`. Each update moves halfway from the stored value toward the sampled target. |
| Discount `$\gamma$` | `0.9` per decision transition. A five-snapshot rewind still uses a single factor of `$\gamma$`. |
| Initial action values | Cardinal moves `0`, `REWIND` `−5`, `WAIT` `−10`. Entries are allocated on demand. |
| Exploration on first load | `$\varepsilon=0.85$`. |
| Exploration on hard reset | `$\max(0.15,0.90-0.18\ell)$` for level `$\ell$`, giving `0.72` at level 1 in the UI. |
| Exploration after level advancement | `$\max(0.10,0.80-0.10\ell)$`, retaining the table. |
| Exploration after losses | In training, multiply by `0.6` with a floor of `0.01`. At the configured attempt threshold, force `0.01`. |

On an unlocked Q-learning step, with probability `$\varepsilon$` the agent samples a cardinal move. With a known opposite direction, 70% of those draws sample from three non-reverse moves and 30% sample from all four. Without an opposite direction, the draw is uniform over all four. Otherwise the agent samples uniformly among actions tied for the largest stored Q-value. High exploration can discover alternative routes, coins, and hazards but also repeats costly actions. The loss-based decay prioritizes exploitation of current estimates, which can lock in weak estimates on an unfamiliar map. Greedy tie handling remains stochastic.

```text
on tick:
    if episode has ended: stop

    if agent is trapped:
        action ← REWIND
    else if Test Mode:
        action ← A_star_first_move(current_grid) or random_cardinal_move
    else if random() < effective_epsilon:
        action ← cardinal_move_biased_against_immediate_reversal
    else:
        action ← random_choice(argmax(Q[observed_state]))

    next_state, reward ← calculateNextState(state, action)
    if action ≠ WAIT and updates are enabled:
        Q[state_key, action] ← Q[state_key, action]
            + alpha × (reward + gamma × max(Q[next_state_key])
            − Q[state_key, action])
    publish next_state
```

**Rewind credit assignment.** Bootstrapping from the restored successor is consistent with treating rewind as one action when the state is sufficient. Earlier updates on the discarded branch remain in the Q-table, just as its costs remain in the score. The current implementation aliases different rewind destinations under one key, bootstraps over every action even where it is unavailable, and bootstraps at wins and losses because `update` receives no terminal flag. It skips updates for `WAIT`. The forced policy also means the system learns values from rewind transitions while the timing and depth of successful rewinds are set by the rules. In development, React Strict Mode may replay state updater functions. The Q-table mutation inside a state updater makes those runs unsuitable for assuming exactly one update per displayed transition.

## Procedural generation and level progression

1. Fill the grid with walls and attempt two biased random-walk routes from start to goal, one via `(3,n-4)`. Each carve is bounded by `$2n^2$` steps and explicitly opens the requested endpoint on exit.
2. Grow branches from open interior cells into walls, stopping before a candidate touches more than one open neighbor. Growth uses a nominal fill target of 65%, at most `$100n$` attempts, and branch length at most `$6+\ell$`. The fill estimate counts path entries, including overlaps and repeated visits, so it is approximate.
3. On newly branched cells, place poison at dead ends with probability `$p$` and spikes at other branch positions with probability `$0.2p$`. The variable `trapDensity` controls placement probability among candidates. Actual map-wide density depends on successful branching.
4. Select a target of five to nine coins, then insert them where eligible empty cells remain. Placement uses a random sort comparator, which produces neither a uniform shuffle nor portable seeded behavior. Retries restore the level template and resample coins. A layout or coin pattern can recur by chance.

| Level | Grid | Trap candidate probability `$p$` | Branch continuation setting | Loss attempt threshold |
| --- | --- | --- | --- | --- |
| 1 | 12 × 12 | 0.32 | 0.45 | 5 |
| 2 | 14 × 14 | 0.44 | 0.50 | 4 |
| 3 | 16 × 16 | 0.56 | 0.55 | 3 |
| 4 | 18 × 18 | 0.68 | 0.60 | 2 |
| 5 | 20 × 20 | 0.80 | 0.65 | 1 |
| 6 and above | 22 × 22 | 0.80 | `$\min(0.90,0.40+0.05\ell)$` | 5 |

At level `$\ell$` the side length is `$n=\min(22,12+2(\ell-1))$` and the trap candidate probability is `$p=\min(0.80,0.20+0.12\ell)$`. The attempt threshold changes epsilon and retries continue. Wins advance the campaign after about 3.5 seconds, and losses retry after about one second. The level configuration computes a `complexity` field that the generator does not read.

**Solvability.** Hazard placement leaves successfully carved corridor cells free of newly placed traps. The walk cap can still open an endpoint disconnected from its route. The two walks may overlap, and the generator has no reachability validation, rejection sampling, or repair stage. A connected map and two distinct safe routes are therefore unproven for arbitrary generation.

**Curriculum.** The implemented schedule progresses after a win and retains the Q-table while regenerating the map. This is a difficulty schedule with value reuse. A reused coordinate can have different neighbors or rewards in the next map, and fresh coin placement changes rewards on a retry. Because the state key has no map context, retained values can become stale and policy transfer remains unverified.

## Training, Test Mode, and the A* baseline

| Workflow | Action source | Q-table updates | Map protocol |
| --- | --- | --- | --- |
| Training | Forced rewind when trapped, otherwise epsilon-greedy tabular Q-learning | Online for actions other than `WAIT` | Starts at level 1, retries keep walls and traps while resampling coins, wins generate the next level |
| **Run Test (Random Map)** | Forced rewind when trapped, otherwise A* with a random fallback | Frozen | Loads a fresh level-3-sized dungeon and pauses. Start or step to execute it. Automatic retries and win progression still apply. |
| Greedy learned-policy inference | Service supports effective epsilon zero with updates frozen, with random tie-breaking | Frozen | The existing controls expose no standalone switch for this workflow. Test Mode also enables A*, so it does not evaluate learned navigation. |

Test Mode’s initial generator call uses level 3, while the campaign level counter is retained. Subsequent advancement uses that counter. Exiting Test Mode clears the Q-table and returns to a fresh level 1, so the button cannot compare the old learner with A* and then resume training.

A* searches four-connected cells with unit edge cost and Manhattan distance to the goal.

$$
f(v)=g(v)+h(v),\qquad g(v')=g(v)+1,\qquad
h(v)=|x_v-x_G|+|y_v-y_G|.
$$

It excludes walls, poison, and pits. Spikes have ordinary unit traversal cost, so the planner can choose a route that exceeds the agent’s health. It ignores coins, shaped rewards, path history, and rewind planning. The shared forced-rewind rule still applies outside the search. A* replans each tick, returns the first direction from its parent chain when a route is found, and takes a random cardinal move if the frontier empties. The search is deterministic on a fixed grid when it finds a route. Its modeled objective is path length, while Q-learning bootstraps from shaped rewards that include coins, hazards, and revisit penalties. The current workflow uses different resources and maps and offers no paired policy comparison. [Hart, Nilsson, and Raphael](https://ieeexplore.ieee.org/abstract/document/4082128/authors)

```text
find the goal and initialize the frontier with the agent's position
while frontier has entries:
    sort by g + Manhattan distance and remove the first node
    if node is the goal: return the first move in its parent chain
    if coordinates already closed: continue
    close the coordinates
    enqueue each in-bounds cardinal neighbor except walls, poison and pits
        with g increased by one and a link to the current node
return a random cardinal move
```

## Gemini integration and API key management

`getNextMoveFromGemini` is an unconnected helper. If invoked with a configured key, it sends an ASCII grid, health, rewind budget, key count, status effect, and the five most recent log lines to the configured model, `gemini-2.5-flash`. It asks for JSON with an `action` and a `reasoning` string. The helper returns only the action, defaults to `WAIT` when a parsed response has no action, and falls back to a random cardinal move for a missing key or a caught request or parsing error. The prompt mentions keys and doors that the simulation does not enforce. The live simulator neither sends requests nor renders Gemini explanations. Decisions come from Q-learning, A*, or the forced-rewind rule.

| Setting | Behavior |
| --- | --- |
| `GEMINI_API_KEY` | Optional for this repository’s simulation. [vite.config.ts](vite.config.ts) reads it from the environment or a Vite mode-specific env file such as `.env.local`. |
| `process.env.API_KEY` | Compile-time replacement in Vite and the expression read by the helper. Setting a shell variable named `API_KEY` alone does not configure the helper. |
| `process.env.GEMINI_API_KEY` | A second compile-time alias defined by Vite. |

Keep `GEMINI_API_KEY` unset for the current simulator. The Vite development client receives configured defines in a browser-readable module even when the helper is unused. In production, Vite can inline the key into browser JavaScript if the helper is included in the build. The checked-in production build emits no application JavaScript because the HTML entry is missing, so that artifact contains no bundled helper. `.env.local` is ignored by Git, but that only affects version control. A future public integration should keep the key on a server, add authentication and request limits, and account for the grid and logs sent to Google. The repository includes no server-side proxy. [Vite configuration reference](https://v6.vite.dev/config/shared-options), [Google API key guidance](https://ai.google.dev/gemini-api/docs/api-key)

## Technology and repository layout

| Component | Stack declared in source |
| --- | --- |
| UI and visualization | React and React DOM `^19.2.3`, Recharts `^3.5.1`, CSS and inline SVG |
| Language and tooling | TypeScript `~5.8.2`, Vite `^6.2.0`, `@vitejs/plugin-react` `^5.0.0`, npm |
| Styling and fonts | Tailwind Play CDN, Google Fonts for Rajdhani, Orbitron, and JetBrains Mono |
| Optional API helper | `@google/genai` `^1.33.0` |
| Data | In-memory simulation history, traces, and Q-table |

```text
VisionX-ps2-/
├── .gitignore
├── App.tsx
├── README.md
├── components/
│   ├── ControlPanel.tsx
│   ├── GridWorld.tsx
│   ├── MetricsPanel.tsx
│   └── ResearchSpec.tsx
├── constants.ts
├── index.html
├── index.tsx
├── metadata.json
├── package.json
├── services/
│   ├── gameLogic.ts
│   ├── geminiService.ts
│   └── qLearningService.ts
├── tsconfig.json
├── types.ts
└── vite.config.ts
```

The checkout has no committed lockfile. The HTML also contains an `esm.sh` import map for the SDK, React, React DOM subpaths, and Recharts. Vite resolves the local application imports from npm when it serves the TSX entry. Tailwind’s script and font styles remain external at runtime, so a cold offline load cannot reproduce the full UI. The simulation logic itself uses local computation. [Vite module processing](https://v6.vite.dev/guide/features), [Tailwind Play CDN documentation](https://v3.tailwindcss.com/docs/installation/play-cdn)

## Installation and usage

Use Git, a modern browser, and a supported Node.js release with npm. Node.js 22.12+ is a suitable baseline for the declared Vite React plugin and SDK. Installation needs access to the npm registry or a populated cache. The training and A* workflows require neither a GPU nor a Gemini key.

> **Current checkout launch limitation.** [index.html](index.html) has a `root` element but omits the module entry for [index.tsx](index.tsx). Opening the development URL directly shows the HTML shell without React. The production build also emits only the shell. Vite is the intended toolchain. A static server pointed at the source tree cannot transform the TypeScript and JSX entry. [Vite entry point documentation](https://v6.vite.dev/guide/)

**Windows PowerShell**

```powershell
git clone https://github.com/Saranyanalluri/VisionX-ps2-.git
cd VisionX-ps2-
npm.cmd install --no-package-lock
npm.cmd run dev -- --host 127.0.0.1
```

Using `npm.cmd` avoids PowerShell execution-policy restrictions on `npm.ps1`. The same commands work in Command Prompt.

**Linux and macOS**

```bash
git clone https://github.com/Saranyanalluri/VisionX-ps2-.git
cd VisionX-ps2-
npm install --no-package-lock
npm run dev -- --host 127.0.0.1
```

The configured development port is `3000`. Use the URL printed by Vite if the port is occupied. The loopback override in these examples keeps the development server local. The repository config otherwise binds to `0.0.0.0`.

### Open the simulator in development

Open `http://127.0.0.1:3000/` or Vite’s reported URL. In the browser’s developer console on that page, run the following development-only import to load the existing entry for that page session. Repeat if Vite reloads the page after optimizing dependencies. A permanent launch fix would add `<script type="module" src="/index.tsx"></script>` to the HTML template.

```js
await import('/index.tsx')
```

1. In **Simulation**, click **Start Game** to train on the initial dungeon, or click **Step** while halted to request one policy action. Click **Halt Simulation** to pause ticking.
2. Adjust **Clock Speed** from 20 to 1,000 ms per scheduled tick. The initial setting is 30 ms. A tick after a rewind can add a 600 ms pause for the animation.
3. Use the rewind gauge and path overlays to watch recovery. The next policy tick after a lethal trap with budget available performs the rewind automatically. Controls do not expose a manual movement or rewind button.
4. Switch between **Live** and **History** to inspect scores and steps. The **Rules** tab describes the research concept and proposed experiments.
5. Click **Run Test (Random Map)**, then **Start Game** or **Step** to inspect the A* workflow on its new map. **Exit Test Mode** clears the training table and regenerates level 1. Use **Reset Brain (Simulate "Before Training")** in training to clear the table and restart the campaign on another generated map.

### Type check, build, and preview

Run from the repository root. In PowerShell, use `npm.cmd` in place of `npm` if script execution is restricted.

```bash
npm exec -- tsc --noEmit
npm run build
npm run preview
```

Vite writes the production artifacts to `dist/`. The preview command serves that directory locally and normally uses port `4173`. For this revision the only artifact is the HTML shell, so preview cannot launch the simulator. A static host would serve the built `dist/` directory after the module entry is connected. [Vite build and preview documentation](https://v6.vite.dev/guide/static-deploy)

## Verification and experimental methodology

### Verified behavior

Validation used Windows, Node.js `26.15.0`, npm `11.6.2`, TypeScript `5.8.3`, and Vite `6.4.6`. These are the versions resolved for this check. The checkout’s dependency ranges can resolve differently later.

| Check | Result |
| --- | --- |
| Dependency installation | `npm.cmd install --no-package-lock --no-audit --no-fund --fetch-retries=0` succeeded. |
| Type checking | `npm.cmd exec -- tsc --noEmit` completed successfully. |
| Production build | `npm.cmd run build` completed successfully. Inspection found only `dist/index.html`, with no application JavaScript. |
| Browser smoke check | Headless Chrome confirmed the default page leaves the React root empty. The manual development import mounted the UI, and **Step**, **Run Test (Random Map)**, and **Exit Test Mode** worked with external HTTPS assets blocked. |
| Repository tests | `npm.cmd test` reports a missing script. No tracked test files, test runner, or CI workflow were found. |
| In-memory logic checks | An ad hoc Node fixture verified coin and poison rewards, snapshot restoration with persistent penalties and a decremented budget, a numerical Q update, budget aliasing, and frozen A* selection around poison despite a conflicting stored Q-value. |
| Generator counterexample | An in-memory check evaluated the level-1 generator with `Math.random` replaying the sequence `[0, 0.99, 0.99, 0.99]` cyclically. A four-neighbor reachability check found the goal disconnected even when all non-wall cells were allowed. This establishes a counterexample, without estimating failure frequency. |
| API key handling | A dummy key appeared in the Vite development client and in an in-memory production JavaScript build with the Gemini helper as its entry. The check made no Gemini requests. |

The fixture checks exercise source functions directly and are separate from a repository test suite or a trained-policy evaluation. The project provides no benchmark dataset, seed setting, persistent policy checkpoint, quantitative performance comparison, or evidence of convergence. Generation, coin placement, exploration, and ties use `Math.random`. The controlled sequence above was supplied externally for the verification, and the app itself cannot replay a run from a seed. The constant step size, incomplete exploration, state aliasing, and changing campaign layouts also prevent applying the classical tabular convergence guarantee to the current setup. [Watkins and Dayan](https://www.gatsby.ucl.ac.uk/~dayan/papers/wd92.html)

### Proposed experimental protocol

1. Add a headless transition runner, a seedable generator and shuffle, separate RNG streams for environment and agents, and a fixed tick limit. Save initial grids, actual coin and hazard placements, code revision, dependencies, and RNG seeds.
2. Define train and held-out maps. Validate candidate maps against a clearly specified reachability criterion. Preserve a separate set of disconnected maps to test failure handling if that is a study objective.
3. Freeze the learned Q-table and compare rewind-enabled and rewind-disabled agents on paired copies of the same maps, starts, resources, observations, and reward rules. Keep full-map A* as a separate reference with its information advantage and length objective reported. A reward-aware planner would require a richer search state and a common objective for direct comparison.
4. Log total decisions, terminal success, timeouts, score, discounted return, rewinds used, trap encounters, and coins collected. Track irreversible decision count separately from the restored route step count. Run multiple seeds and report variation or uncertainty together with central estimates.
5. Compare the existing abstraction with alternatives that include map or local tile features, health, exact remaining budget, and enough history to predict rewind effects. Correct terminal targets and action availability before interpreting learning curves. Evaluate rewind cost and depth through ablations before pursuing the recurrent or hierarchical PPO design described in the **Rules** tab.

## Computational complexity and resource requirements

Let `$V=n^2$` be the number of grid cells, `$K$` the number of allocated Q keys, `$A=6$` the action count, and `$H$` the number of retained snapshots. These are implementation-level estimates, without runtime or hardware benchmarks.

| Operation | Cost and implications |
| --- | --- |
| Q selection and update | `$O(A)$` time for the scans and `$O(KA)$` table space. With six actions the scans are constant in grid size. |
| Environment transition | `$O(V)$` grid cloning, plus copying the history references, paths, and logs and scanning path and trap records where applicable. Each ordinary transition can copy the grid twice, once for mutation and once for its snapshot. |
| Rewind storage | `$O(HV)$` for saved grids alone. Snapshot depth of five determines the restore target, while retained history can grow throughout an episode. |
| A* replan | Goal scan is `$O(V)$`. With at most four candidates enqueued per expanded coordinate and duplicate entries allowed, the frontier can hold `$O(V)$` entries. Repeated array sorting gives a conservative `$O(V^2\log V)$` per-tick time bound under an `$O(m\log m)$` sorting assumption for a frontier of length `$m$`. Search space is `$O(V)$` on these four-connected grids. |
| Visualization | Maintains a grid of up to 484 tiles plus path overlays and chart data. Cells use React memoization, while the panel still processes growing traces, histories, and logs. |

The simulation runs in the browser’s JavaScript runtime, including pathfinding and learning. The clock setting requests a timer delay and provides no throughput guarantee. Long runs without episode termination can accumulate snapshots, route data, chart points, and logs. Standalone logic checks run on a CPU with Node.js.

## Contributing

Use a focused branch and describe the public behavior or experimental assumption your change affects. Include a small, repeatable scenario for changes to rewards, transitions, or action selection. Run the TypeScript check and Vite build and inspect the produced artifacts. For research changes, record map generation, seed handling, compared policies, and metric definitions. Keep credentials and local environment files out of commits.

## References

1. Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press. Chapters 3 and 6 cover finite MDPs and temporal-difference control. [Publisher page](https://mitpress.ublish.com/book/reinforcement-learning-an-introduction-2)
2. Watkins, C. J. C. H., and Dayan, P. (1992). “Q-learning.” *Machine Learning*, 8, 279–292. [Author-hosted paper record](https://www.gatsby.ucl.ac.uk/~dayan/papers/wd92.html)
3. Hart, P. E., Nilsson, N. J., and Raphael, B. (1968). “A Formal Basis for the Heuristic Determination of Minimum Cost Paths.” *IEEE Transactions on Systems Science and Cybernetics*, 4(2), 100–107. [IEEE record](https://ieeexplore.ieee.org/abstract/document/4082128/authors)
4. Vite 6 documentation for the HTML entry point, environment loading, and build output. [Getting started](https://v6.vite.dev/guide/), [Environment variables and modes](https://v6.vite.dev/guide/env-and-mode), [Building for production](https://v6.vite.dev/guide/build)
5. Google AI developer documentation for Gemini models and credentials. [Model documentation](https://ai.google.dev/gemini-api/docs/models), [API key guidance](https://ai.google.dev/gemini-api/docs/api-key)
