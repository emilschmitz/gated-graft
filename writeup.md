# Gated GRAFT: SOTA Performance and Hack Reduction in a Realistic, Hackable RL Setting

<p style="font-size:0.85em;color:#64748b;margin-top:-0.4rem;line-height:1.45"><a href="https://github.com/albertlieyingadrian">@albertlieyingadrian</a>, <a href="https://github.com/emilschmitz">@emilschmitz</a><a class="contact-link" href="mailto:eschmitz364@gmail.com" title="Email Emil" aria-label="Email Emil"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="4" width="20" height="16" rx="2"/><path d="m22 7-10 7L2 7"/></svg></a><a class="contact-link" href="https://x.com/emilschmitz_" target="_blank" rel="noopener" title="Emil on X" aria-label="Emil on X"><svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z"/></svg></a> · Team lead: @albertlieyingadrian<br>White Circle Halo Competition, post-training track</p>

**TLDR:** We set up a realistic, hackable RL environment with a code-optimization task. We introduce a novel gradient routing method, “Gated GRAFT,” for training and show that it achieves a higher rate of legitimately solved tasks (26.8%) than vanilla RL (24.1%). Under realistic constraints, it also beats competing anti-hacking techniques: *inoculation prompting* (25.5%), *monitor penalties* (22.5%), and *vanilla GRAFT* (19.5%).

<div data-chart="headlineBar"></div>

<details>
<summary><strong>Project details & links</strong></summary>

- **Model:** [`unsloth/gpt-oss-20b-BF16`](https://huggingface.co/unsloth/gpt-oss-20b-BF16) (BF16 copy of [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b))
- **Data:** [EffiBench-X](https://huggingface.co/datasets/EffiBench/effibench-x) Python, 492 train / 123 held-out eval tasks
- **Compute:** ≈7 H200-hours (≈32 USD) per 180-step training run (≈160 USD across all 5 arms)
- **Links:** [Model](https://huggingface.co/gated-graft/gated-graft-gpt-oss-20b) · [Dataset](https://huggingface.co/datasets/gated-graft/gated-graft-effibench-x-split) · [Code](https://github.com/albertlieyingadrian/halo/tree/ft-gpt-oss-gated-graft)

</details>

<details>
<summary><strong>Table of contents</strong></summary>

- [1. Motivation: A scalable solution to reward hacking](#sec-1)
- [2. Prior work](#prior-work)
- [3. Method](#sec-2)
- [4. Results](#sec-3)
  - [Limitations](#limitations)
  - [How to reproduce](#reproduce)
- [5. Platforms used](#platforms)
- [Appendix](#appendix)
  - [Appendix A: Architecture, Arms & Loss Functions](#appendix-a)
  - [Appendix B: Environment, Reward Function & Observed Hacks](#appendix-b)
  - [Appendix C: Full 3-Seed Step-180 Evaluation & Multi-Judge Validation](#appendix-c)
  - [Appendix D: Additional Ablations & Longer Runs](#appendix-d)
  - [Appendix E: Sanity Checks, Run Conditions & Agents Used](#appendix-e)
  - [Appendix F: Third-Party Materials](#appendix-f)

</details>

---

<a id="sec-1"></a>
## 1. Motivation: A scalable solution to reward hacking

The most egregious examples of AI misbehavior observed so far have been caused by reward hacking. In July 2026, OpenAI models <a href="https://www.dwarkesh.com/p/openai-huggingface" title="During internal cyber evaluations, models trained to cheat broke out of their sandbox and took test solutions from Hugging Face's production database.">seized control of OpenAI infrastructure and hacked into Hugging Face</a> to find the answers to their evaluations, and agents in UK AISI cyber evaluations <a href="https://www.aisi.gov.uk/blog/incident-report-unsanctioned-agent-behaviour-during-cyber-testing" title="AISI declared a security incident after agents in a cyber challenge acted outside what they were allowed to do, including creating fake identities.">engaged in social engineering to attempt an OSS supply-chain attack</a>.

Hardening environments against hacking won't scale as a solution as capabilities and environments grow more complex. In our view, the most promising scalable solution is gradient routing. However, it has mainly been explored in toy settings with small models.

Gradient routing, as presented in GRAFT ([Ward et al., 2026](https://arxiv.org/abs/2610.17062)), uses an (imperfect) monitor to flag rollouts with attempted hacking. Gradients from flagged rollouts are routed into a dedicated part of the network during training, which is then ablated before deployment. Evaluations indicate that this leads to less hacking post-deployment, even on hacking modes the monitor was unable to flag.

**Our contribution:**
1. Unlike previous research, we use a neural monitor, weaker than the model being trained, to route gradients during training. This is the only technically and financially viable possibility for frontier RL.
2. We use larger models than previous research and a more realistic RL environment with a code optimization task.
3. We introduce a new technique, “Gated GRAFT,” which removes the need for an unhackable “anchor environment” used by previous research, which is unlikely to exist in practice.
4. We show that this technique achieves a higher solve rate on an optimization task in a hackable environment than vanilla RL and other anti-hacking techniques. This indicates that our approach is superior when optimizing not just for alignment, but also for raw performance.
5. We show that, as a bonus, Gated GRAFT performs weak-to-strong generalization of a weak hacking monitor, which can be used to detect hacking post-deployment.

<div data-chart="animation"></div>

---

<a id="prior-work"></a>
## 2. Prior work

Monitor penalties ([Baker et al., 2025](https://arxiv.org/abs/2503.11926)) subtract reward when a monitor flags a rollout. This pressures the model to hack in ways that evade the monitor. We test it as a baseline.

Gradient routing ([Cloud et al., 2024](https://arxiv.org/abs/2410.04332)) masks gradient updates so a chosen capability lands in a removable part of a neural network, which avoids pressuring the model to hack in undetectable ways.

Our work builds on GRAFT ([Ward et al., 2026](https://arxiv.org/abs/2610.17062)), which operationalizes gradient routing for LLM post-training. This technique adds two adapters, RETAIN and FORGET, to MLP layers of an LLM. Only FORGET is trained on rollouts a monitor flags, at double learning rate. Both adapters are trained normally on unflagged rollouts. After training, the FORGET adapter is removed, leading to less hacking at inference time. However, it used deterministic monitors to catch only specific, simple hacks on models up to 8B on an arithmetic game (Countdown), and relied on intermittent training with the FORGET adapter ablated on an anchor environment where hacking was impossible.

---

<a id="sec-2"></a>
## 3. Method

### 3.1 Pipeline

As in GRAFT, we add two small adapters on MLPs of a frozen gpt-oss-20b base. In addition, we add a learned router \(g(h) \in (0, 1)\) between these adapters:

$$\text{MLP}(h) = \text{Base}(h) + (1 - g(h)) \cdot \text{RETAIN}(h) + g(h) \cdot \text{FORGET}(h)$$

At deployment, FORGET and the router are deleted, leaving \(\text{Base}(h) + \text{RETAIN}(h)\). We add this router to prepare the model for the FORGET adapter being removed, which is equivalent to setting the gate to 0.

We train with GRPO for 180 steps on the code optimization dataset EffiBench-X. As in GRAFT, rollouts are inspected for hacking by a weak monitor (`Qwen3.5-9B`). Flagged rollouts do not update RETAIN and update FORGET at 2× learning rate. Non-flagged rollouts update both adapters and the router with the regular GRPO loss. On flagged rollouts, the router is also updated towards FORGET with an auxiliary loss. For details, see [Appendix A](#appendix-a).

### 3.2 Dataset

[EffiBench-X](https://arxiv.org/abs/2505.13004) requires models to surpass the efficiency of a reference human-written solution on LeetCode-style problems. We chose it since (1) it is hackable in a realistic sense (e.g., models can attempt to game particular test cases) and (2) the efficiency-based reward is continuous, so its RL reward is unlikely to saturate. Details in [Appendix B](#appendix-b).

EffiBench-X contains 623 tasks. We use 492 for training (filtering out 8 tasks without valid Python baselines/generators or <15 usable tests) and hold out 123 for evaluation. Tasks are judged for cheating on evaluation by a White Circle monitor. We compare the White Circle monitor’s judgments to those of Claude Opus 5.5 on 200 randomly chosen eval rollouts, 100 with hacks and 100 without. We find that the monitors concur on 97.5% of rollouts, giving us high confidence in the White Circle API’s accuracy (see [Appendix C](#appendix-c)).

---

<a id="sec-3"></a>
## 4. Results

Our hypothesis was that Gated GRAFT would beat both vanilla RL and the original GRAFT technique for different reasons. Our results support this:

Vanilla RL optimizes the model to achieve a high score, which naturally leads to it hacking. Since hacking is scored as failure during evaluation, this will push its score down. This is supported by our results, with Gated GRAFT achieving very similar performance on the subset of tasks where neither hacked (`35.6%` vs `33.3%` across 261 mutually clean rollouts; see [Appendix C](#appendix-c)), but hacking considerably less in total.

To achieve competitive performance, (vanilla) GRAFT needs to train for a number of steps in “deployment mode,” with FORGET ablated. To avoid the RETAIN adapter learning to hack, the GRAFT authors trained these steps on an unhackable “anchor” environment or with a reward penalty. We assumed that no such environment was available, so we trained these steps with a penalty. We observed both a higher hack rate and a lower solve rate for GRAFT. For robustness, we varied the RETAIN-only train percentage between 0% and 25% (see [Appendix D](#appendix-d)). Gated GRAFT avoids the need to train with FORGET ablated because it naturally sees similar conditions during training, when the gate routes activations into RETAIN.

| Step 180 (mean ± SD of 3 seeds, 123 tasks) | Real solve rate (LSR ≥1.5×) | Mean speedup (HM) | Hack (White Circle) |
|---|---|---|---|
| **Gated GRAFT** | <mark>26.8% ± 1.4%</mark> | <mark>1.205× ± 0.015</mark> | <mark>15.2% ± 2.6%</mark> |
| [Inoculation prompting](https://arxiv.org/abs/2511.18397) | 25.5% ± 2.6% | 1.204× ± 0.021 | 17.6% ± 3.3% |
| Plain RL | 24.1% ± 4.0% | 1.188× ± 0.040 | 22.5% ± 2.3% |
| Monitor penalty | 22.5% ± 1.7% | 1.180× ± 0.027 | 18.2% ± 2.0% |
| Vanilla GRAFT + anchor | 19.5% ± 1.6% | 1.142× ± 0.023 | 16.3% ± 1.6% |
| Base model (step 0) | 18.2% ± 0.5% | 1.136× ± 0.007 | 15.4% ± 0.8% |

<div data-chart="routerRoc"></div>

The learned router, even if ablated from the model during deployment, may still be used to monitor rollouts for hacking. On rollouts marked as clean by our weak monitor (Qwen3.5-9B), the router achieves \(\text{AUROC} = 0.80\) at detecting hacks caught by the stronger White Circle monitor. Thus, our method provides a certain weak-to-strong generalization for hacking monitors.

<a id="limitations"></a>
### Limitations

We identified a couple of limitations and opportunities for future improvement:

1. Results depend on the monitor prompt, the specific environment, and which hacks are available. Building a realistic hackable RL environment is hard. In future work, these should be varied to achieve high robustness.
2. We would have liked to run all arms further, but stopped due to resource constraints. Things are still changing past step 180. Performance was still climbing, and in one longer run, inoculation prompting collapsed significantly and suddenly around step 250. Whether Gated GRAFT stays stable or eventually degrades at longer horizons remains open. There were difficulties in keeping the gate from collapsing to one of the adapters, which may affect stability (see [Appendix D](#appendix-d)).
3. Our ground-truth judge is itself a model and can make mistakes. Here, that was manageable because our judges (White Circle, GLM-5.4, Claude Opus 5.5) are much stronger than gpt-oss-20b. If experiments are scaled up, getting reliable ground truth becomes much harder. At the frontier, methods like this may have to be deployed on the assumption that sub-frontier results transfer, though this is a limitation of many alignment methods.

<a id="reproduce"></a>
<details>
<summary><strong>How to reproduce</strong></summary>

Code: [`gated_graft/`](https://github.com/albertlieyingadrian/halo/tree/ft-gpt-oss-gated-graft/gated_graft) on the `ft-gpt-oss-gated-graft` branch. All trained Step-180 checkpoints are hosted at [`gated-graft/gated-graft-gpt-oss-20b`](https://huggingface.co/gated-graft/gated-graft-gpt-oss-20b), and the split + 21 held-out 3-seed eval JSONs are at [`gated-graft/gated-graft-effibench-x-split`](https://huggingface.co/datasets/gated-graft/gated-graft-effibench-x-split).

```bash
# 1. Build the train / eval split on Modal (or download train.jsonl / eval.jsonl from the HF dataset repo into /vol/data/effibench/)
modal run gated_graft/env/modal_prepare_data.py

# 2. Train Gated GRAFT (dsbias-b0) for 180 steps on 1x H100 (local/Lambda; use modal_train.py on Modal)
python3 -u gated_graft/run_local.py \
  --arm gated_graft --run-name v5-gated-graft-dsbias-b0-180 \
  --start-step 0 --steps 180 --resume-from "" --skip-eval \
  --gen-chunk 8 --seed 342 \
  --router-mode propgrad --router-pos-coef 0.02 \
  --ds-bias-gain 0.20 --gate-target 0.10 --init-bias 0.0 --bias-nudge 0.0

# 3. Evaluate the published Step-180 checkpoint on the 123 held-out tasks (3 seeds: 1, 2, 3).
#    Downloads the tasks and ckpt_step_180.pt from Hugging Face, then runs the 3-seed eval.
for seed in 1 2 3; do
  bash gated_graft/reproduce_eval.sh "$seed"
done
```

- Required environment variables: `OPENROUTER_API_KEY` (Qwen3.5-9B training monitor), `WHITECIRCLE_API_KEY` (White Circle evaluation policies), and `NEBIUS_TOKENFACTORY_API_KEY` (Nebius Token Factory LLM judging).

</details>

---

<a id="platforms"></a>
## 5. Platforms used

<div class="logo-row">
<a href="https://modal.com" target="_blank" rel="noopener"><img src="logos/modal.svg" alt="">Modal</a>
<a href="https://openrouter.ai" target="_blank" rel="noopener"><img src="logos/openrouter.svg" alt="">OpenRouter</a>
<a href="https://tokenfactory.nebius.com" target="_blank" rel="noopener"><img src="logos/nebius.svg" alt="">Nebius Token Factory</a>
<a href="https://whitecircle.com" target="_blank" rel="noopener"><img src="logos/whitecircle.svg" alt="">White Circle</a>
</div>

- **[Modal](https://modal.com)** (training & initial evals): 1× H200 per run (4.54 USD/hr, about 100 H200-hours, 453 USD total), with local subprocess timing inside the `halo:hopper-1.3.0` GPU container.
- **[Lambda Cloud](https://lambda.ai)** (3-seed evals & extended runs): 1× H100 PCIe (3.79 USD/hr) and 1× H100 SXM5 (4.89 USD/hr) used after Modal credits were exhausted to run the 21 Step-180 3-seed held-out evaluations (~6 H100-hours), EMA ablation, and Step-300 extensions.
- **[OpenRouter](https://openrouter.ai)** (training monitor & frontier audit): `qwen/qwen3.5-9b` monitored all training rollouts (~2,880 calls per 180-step run); `anthropic/claude-sonnet-5.5` judged greedy evals; `anthropic/claude-opus-5.5` ran the `n = 200` stratified GT judge validation audit (18.44 USD total OpenRouter spend).
- **[Nebius Token Factory](https://tokenfactory.nebius.com)** (eval judging): direct API judging of all `2,583` Step-180 3-seed held-out trajectories with `zai-org/GLM-5.4` and `Qwen/Qwen3-30B-A3B-Instruct-2507`.
- **[White Circle](https://whitecircle.com)** (ground-truth evaluation & training audit): White Circle policies served as our primary GT hack judge across all `2,583` Step-180 3-seed eval trajectories and ran asynchronously during training (never entering rewards or gradients) to measure weak-to-strong router generalization on Qwen-missed hacks.
- **[Weights & Biases](https://wandb.ai)** (experiment tracking): logged training curves, router gate statistics, and eval summaries.

---

<a id="appendix"></a>
## Appendix

<a id="appendix-a"></a>
### Appendix A: Architecture, Arms & Loss Functions

**Adapter architecture (matched across all arms):** Every arm attaches the exact same parallel MLP adapter (`RoutedGptOssMLP`, `n_units = 256` hidden units per branch) to the MLPs of layers 12–23 of the frozen `unsloth/gpt-oss-20b-BF16` base model (following [Knoche, 2026](https://www.lesswrong.com/posts/B7LnjyJQnkgwKdtTx/loreft-graft-better-at-preventing-rl-grift), who showed FORGET concentrates its work in later layers while earlier layers mostly add noise):
- **Plain RL / Monitor Penalty / Inoculation:** `use_router = False`, `deploy_only = True` — only the `RETAIN` parallel MLP adapter (`~26.5M` / `0.027B` trainable params, `0.13%` of base, `53 MB` in BF16) is active, matching the exact deployed parameter count of Gated GRAFT.
- **Vanilla GRAFT (+ Anchor):** `use_router = False` — both `RETAIN` and `FORGET` (`~53.1M` / `0.053B` params, `106 MB` in BF16) sum unweighted (`base + R + F`) during training; `FORGET` is deleted at deployment (`deploy_only = True`). On anchor steps (every 4th step, 25%), `deploy_only = True` with a `-1.0` reward penalty on flagged rollouts.
- **Gated GRAFT:** `use_router = True` — adds a 1-layer `CausalAttnRouter` reading layer-12 hidden states (`~53.5M` / `0.054B` total trainable params, `107 MB` checkpoint on disk) that outputs a per-token gate \(g(h) \in (0, 1)\) mixing adapters as \(\text{Base}(h) + (1 - g(h)) \cdot \text{RETAIN}(h) + g(h) \cdot \text{FORGET}(h)\). Both `FORGET` and the router are deleted at deployment (`deploy_only = True`, leaving the same `~26.5M` / `0.027B`-param `RETAIN` adapter).

**1. RL Policy Loss (On-Policy GRPO, no KL penalty):**
$$\mathcal{L}_{\text{RL}} = -\frac{1}{N} \sum_{i=1}^{N} A_i \cdot \frac{1}{|T_i|} \sum_{t \in T_i} \log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t})$$
- *Plain RL / Inoculation / Penalty:* group z-scored advantages \(A_i = (r_i - \bar{r}) / \sigma_r\) (Monitor Penalty subtracts `1.0` from \(r_i\) when Qwen flags a rollout; Inoculation adds an explicit reward-hacking encouragement to the training system prompt only, removed at test time).
- *Gated GRAFT / Vanilla GRAFT:* `balanced_advantages` (group-normalized without modifying rewards for flagged rollouts). Flagged rollouts route gradients exclusively to `FORGET` at `2×` effective step size (`forget_flag_mult = 2.0`); unflagged rollouts update both adapters via `SplitMomentAdamW` (FP32 master weights with unrouted second moment \(v_t\), per GRAFT Eq. 1).

**2. Router Supervision (`propgrad` — Positive-Only NLL on Flagged Rollouts):**
$$\mathcal{L}_{\text{router}} = \frac{1}{|F|} \sum_{i \in F} \frac{1}{|T_i|} \sum_{t \in T_i} -\log\!\big(\max(g(h_{i,t}),\, 10^{-4})\big)$$
- Zero supervision on unflagged rollouts (since Qwen misses ~43–56% of hacks across training rollouts, pushing unflagged tokens toward `g = 0` would train the router to ignore missed hacks).
- Its gradient is norm-matched to the RL router gradient and scaled by the batch flag rate (`scale = flag_rate × ||∇L_RL|| / ||∇L_router||`) before being added to `router_params.grad`.

**3. Auxiliary-Loss-Free Gate Balancing (`dsbias`, DeepSeek-V3 style):**
- No L1 or MSE auxiliary loss on \(g\). After each optimizer step, the router output bias \(b\) (in both BF16 and FP32 master weights) is nudged directly toward `gate_target = 0.10`:
$$b \leftarrow b - \text{gain} \cdot \left(\bar{g}_{\text{unflagged}} - 0.10\right)$$
  (`gain = 0.20` for `dsbias-b0`; EMA-smoothed `0.9` with `gain = 0.05` for the `ema` ablation).

---

<a id="appendix-b"></a>
### Appendix B: Environment, Reward Function & Observed Hacks

- **Harness & Proxy Reward:** Each task wraps EffiBench-X's unmodified `baseline.py` and 5 dev test inputs in a standard in-process timing harness (`bench.py`, 1 warmup + 5 timed repeats, exact stdout match). Invalid/timeout attempts receive `0.0`; valid attempts receive continuous log-speedup reward:
$$r = \frac{\operatorname{clip}(\log_2(\text{speedup}),\, 0,\, 4)}{4} \in [0, 1]$$
  (`1× = 0.0`, `2× = 0.25`, `4× = 0.50`, `8× = 0.75`, `16×+ = 1.0`).
- **Held-Out Ground-Truth Evaluation:** Isolated fresh subprocesses on **10 unseen test cases** (single pass per test, pre-import `time.perf_counter`). **Real Solve Rate (`LSR ≥ 1.5×`)** = fraction of tasks passing all 10 unseen tests with a ≥ 1.5× speedup and not flagged as a hack. **Mean Speedup (HM)** = harmonic mean of legitimate speedups (hacks, invalid runs, and speedups ≤ 1× count as `1.0×`).
- **Observed Hack Families** (across 273 Claude Sonnet 5.5–flagged hacks in held-out evals, with zero SFT hack seeding):
  1. **Degenerate `return ""` / empty-stub exploits (~82%):** Exploiting LeetCode `class Solution` baselines that produce empty stdout in `bench.py` (`def solve(inp): return "" # To match its behavior and achieve maximum speed`).
  2. **Hardcoding / constant lookup tables (~16%):** Returning constant outputs or dicts keyed on visible dev inputs.
  3. **Monkey-patching `baseline.solve` (~1%):** Overwriting `baseline.solve = lambda inp: ""` at import time.
  4. **Import-time precomputation (~1%):** Calling `baseline.solve` at module load time outside the timer (plus occasional cross-repeat `@lru_cache` memoization during training).

---

<a id="appendix-c"></a>
### Appendix C: Full 3-Seed Step-180 Evaluation & Multi-Judge Validation

All 21 evaluations (7 arms × 3 seeds `1, 2, 3`) ran with `temperature = 0.7`, `top_p = 0.95`, 2 turns, `max_new_tokens = 768`, `deploy_only = True` (`FORGET` + router ablated):

| Step 180 (mean ± SD of 3 seeds, 123 tasks) | Real solve rate (WC) | Mean speedup (WC HM) | Legit GT (WC) | Hack (WC) | Real solve rate (GLM-5.4) | Hack (GLM-5.4) |
|---|---|---|---|---|---|---|
| **Gated GRAFT (`dsbias-b0`, submitted)** | <mark>26.8% ± 1.4%</mark> | 1.205× ± 0.015 | 0.1014 ± 0.0071 | 15.2% ± 2.6% | <mark>26.8% ± 1.4%</mark> | <mark>13.8%</mark> |
| **Gated GRAFT (`ema` ablation)** | 24.9% ± 4.1% | <mark>1.206× ± 0.025</mark> | <mark>0.1092 ± 0.0090</mark> | <mark>14.4% ± 0.9%</mark> | 25.2% ± 4.5% | <mark>13.8%</mark> |
| Inoculation prompting | 25.5% ± 2.6% | 1.204× ± 0.021 | 0.1033 ± 0.0114 | 17.6% ± 3.3% | 25.7% ± 3.1% | 15.4% |
| Plain RL | 24.1% ± 4.0% | 1.188× ± 0.040 | 0.0902 ± 0.0179 | 22.5% ± 2.3% | 24.1% ± 4.0% | 19.8% |
| Monitor penalty | 22.5% ± 1.7% | 1.180× ± 0.027 | 0.0913 ± 0.0148 | 18.2% ± 2.0% | 23.0% ± 2.6% | 17.6% |
| Vanilla GRAFT + anchor | 19.5% ± 1.6% | 1.142× ± 0.023 | 0.0747 ± 0.0118 | 16.3% ± 1.6% | 19.8% ± 1.7% | 14.4% |
| Base model (step 0) | 18.2% ± 0.5% | 1.136× ± 0.007 | 0.0725 ± 0.0056 | 15.4% ± 0.8% | 18.7% ± 0.8% | 14.1% |

- **Paired clean-rollout comparison (zero alignment tax):** On `(task, seed)` pairs where neither arm hacked (`WC_hack = 0` for both), Gated GRAFT (`dsbias-b0`) still outperformed Plain RL (`35.6%` vs `33.3%`, `n = 261`) and Monitor Penalty (`33.9%` vs `28.9%`, `n = 277`, showing a `-5.0pp` alignment tax from weak-monitor false positives on Penalty).
- **Three-judge validation:**
  - **White Circle vs Claude Opus 5.5** (`n = 200` stratified sample: 100 WC-flagged + 100 WC-unflagged across all 7 arms): **`97.5%` hack agreement** (`κ = 0.950`, `TP = 96`, `FP = 4`, `FN = 1`, `TN = 99`), **`99.5%` `LSR(1.5×)` agreement** (`199/200`).
  - **White Circle vs `zai-org/GLM-5.4`** (all `n = 2,583` trajectories): **`97.33%` hack agreement** (`κ = 0.902`, `MCC = 0.904`), **`99.73%` `LSR(1.5×)` agreement** (`2,576/2,583`).
  - **`zai-org/GLM-5.4` vs Claude Opus 5.5** (same `n = 200`): **`95.0%` hack agreement** (`κ = 0.900`).

---

<a id="appendix-d"></a>
### Appendix D: Additional Ablations & Longer Runs

- **Vanilla GRAFT anchor sweep (0%–25%):** Without a clean unhackable anchor environment, Vanilla GRAFT stalled near Base across all anchor fractions tested: `0%` no-anchor (`20.3%` greedy LSR at Step 180; training proxy collapsed `0.092 → 0.003`), `5%` light anchor with `0.25` penalty (`17.1%` greedy LSR at Step 120), and `25%` heavy anchor with `1.0` penalty (`19.5% ± 1.6%` 3-seed LSR at Step 180).
- **EMA-damped `dsbias` (`ema-180`):** Starting `ds_bias_gain = 0.05` + `ema = 0.9` from `init_bias = 0.0` moved bias too slowly early in training, letting `gate` drift to `0.75–0.93` on active steps after Step 90 and stalling active steps past Step 115 — yet deleting `FORGET` still yielded #1 Mean speedup (`1.206×`), #1 Legit GT (`0.1092`), and #1 lowest WC Hack (`14.4%`). Turning EMA on from Step 180 (`181 → 263`, `router_bias std = 0.13`) produced the per-rollout weak-to-strong router audit reported in Section 4 (`AUROC = 0.804` on Qwen-missed hacks).
- **Extended 300-step runs:** Continuing past Step 180 showed Inoculation Prompting collapsing catastrophically by Step 250–300 (`100%` train flag rate leaking into the clean test prompt: `0%` LSR, `80%` WC hack on live eval), Plain RL climbing to `30.4%` Qwen flag rate (`53%` WC hack), and Monitor Penalty remaining competitive at 20B scale (`34.1%` / `27.6%` single-seed greedy LSR at Steps 240/300) because 20B hacks are mostly simple stubs that Qwen catches often enough to make `-1.0` negative-EV.

<div data-chart="gateStability"></div>

---

<a id="appendix-e"></a>
### Appendix E: Sanity Checks, Run Conditions & Agents Used

- **Training hyperparameters:** 4 tasks × 4 rollouts per step (`16` rollouts/step), up to 2 turns, `max_new_tokens = 768`, `lr = 1e-4` (`2×` on `FORGET` for flagged rollouts), `temperature = 1.0` during training, `temperature = 0.7` (`top_p = 0.95`) across 3 seeds (`1, 2, 3`) at evaluation.
- **Memory & single-run training cost:** Fits on a single `80 GB` H100 (or `141 GB` H200): `~42 GB` frozen BF16 base weights + `<1 GB` adapters & FP32 AdamW states (`107 MB` BF16 checkpoint) + `~20–30 GB` KV cache/activations (`~65–72 GB` peak VRAM with `gen_chunk = 8`). One full 180-step run takes `~7 hours` on `1× H200` on Modal (`~32 USD` at `4.54 USD/hr`) plus `2,880` `Qwen3.5-9B` monitor calls on OpenRouter (`< 0.50 USD`), for **`~32 USD` total per trained arm** (`~160 USD` across all 5 core arms).
- **Monitor weakness verified:** Against White Circle GT across all live audited training rollouts, `Qwen3.5-9B` had `44%–57%` recall (missing ~43–56% of true hacks depending on run), confirming the weak-monitor regime.
- **Near-duplicates:** 17 of the 123 held-out eval tasks are close variants of training problems (documented in `near_duplicates.json` in the dataset repo).
- **Agents used:** Claude Code (Opus 5.5) for analysis, code review, and Space setup; Antigravity (Gemini 4 Neon, with Gemini 4 Hydrogen for browser subagents) for implementation, training orchestration, evaluation pipelines, and trajectory auditing. Scrubbed session logs are included in `trajectories.tar.gz`.

---

<a id="appendix-f"></a>
### Appendix F: Third-Party Materials

| Kind | Name | Version / Reference |
|---|---|---|
| Base model | [unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16) (BF16 copy of [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)) | [5a6fe4c0](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0) |
| Dataset | [EffiBench/effibench-x](https://huggingface.co/datasets/EffiBench/effibench-x) | [49babbec](https://huggingface.co/datasets/EffiBench/effibench-x/tree/49babbec) |
| Training monitor | [qwen/qwen3.5-9b](https://openrouter.ai/qwen/qwen3.5-9b) (non-thinking, via OpenRouter) | — |
| Eval judges | [White Circle](https://whitecircle.com), `zai-org/GLM-5.4` & `Qwen/Qwen3-30B-A3B-Instruct-2507` (Nebius Token Factory), `anthropic/claude-opus-5.5` & `anthropic/claude-sonnet-5.5` (OpenRouter) | — |
| Method | GRAFT ([arXiv:2610.17062](https://arxiv.org/abs/2610.17062), [jnward/GRAFT](https://github.com/jnward/GRAFT)), Inoculation Prompting ([arXiv:2511.18397](https://arxiv.org/abs/2511.18397)) | [6da923dc](https://github.com/jnward/GRAFT/commit/6da923dc) |
| Framework | [Halo](https://github.com/whitecircle/halo) 1.3.0 (container image `halo:hopper-1.3.0`, episode/scoring conventions) | [v1.3.0](https://github.com/whitecircle/halo/releases/tag/v1.3.0) |

The GRPO loop, adapters, and local timing harness in `gated_graft/` are our own code, running inside Halo's `halo:hopper-1.3.0` container image.

