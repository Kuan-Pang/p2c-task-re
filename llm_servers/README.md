# llm_servers: local vLLM servers on Slurm

Serves an open-weights model on Slurm GPUs behind an OpenAI-compatible API, for the dense benchmark runs of
this repo. One YAML file describes one server. It is a uv project of its own, because vLLM pins its own torch:
nothing here changes the main environment.

| Server | Model | GPUs | Slurm |
|---|---|---|---|
| [configs/qwen3.8-27b.yaml](configs/qwen3.8-27b.yaml) | Qwen/Qwen3.8-27B, 16-bit, commit `37561816` | 2 x A100 80GB, tensor parallel | partition and QOS `il`, 24 h |

## Set up once

```bash
cd llm_servers
export UV_CACHE_DIR=/lfs/local/0/$USER/cache/uv UV_LINK_MODE=copy   # the default cache is on AFS
readlink -f "$(uv python find --system 3.12)"                       # must not be under /afs (see below)
uv venv --python "$(readlink -f "$(uv python find --system 3.12)")"
uv sync --extra vllm --extra hub                                    # .venv: 8.7 GB, 5.7 GB on /dfs
.venv/bin/llm-server download configs/qwen3.8-27b.yaml              # 55.6 GB; checks every file's hash
```

- The interpreter must be on a disk a long job can read: AFS tokens run out. If it is on AFS, install one
  elsewhere first (`UV_PYTHON_INSTALL_DIR=/dfs/... uv python install 3.12`).
- The weights go to `model.path` (`/dfs/ssd/project/uce-brain/llm_weights/<repo>`), which has to be yours to
  write. `WEIGHTS.json` there names the commit and every file's size and SHA-256, and a server refuses to start
  without it. When it is there, skip the download: a repeat removes it and hashes everything again, and no
  server can start meanwhile.
- `uv sync` without both extras uninstalls vLLM, also under a running server.

## Use

Run these from `llm_servers/`.

```bash
.venv/bin/llm-server submit configs/qwen3.8-27b.yaml --test-only    # when would it start?
.venv/bin/llm-server submit configs/qwen3.8-27b.yaml                # or with --time 8:00:00
.venv/bin/llm-server wait                                           # until it answers (3 to 6 min to start)
.venv/bin/llm-server check                                          # 12 checks, half a minute when idle
.venv/bin/llm-server list                                           # every run and its state
eval "$(.venv/bin/llm-server env)"                                  # P2C_VLLM_BASE_URL and P2C_VLLM_API_KEY
.venv/bin/llm-server stop qwen3.8-27b                               # gives the GPUs back
```

A command without a run means the newest one. A run is named by its folder, its Slurm job or its server.
`wait`, `env`, `check` and `bench` hand out an endpoint only when Slurm says the job runs on that node, in that
start of the job, and the server answers; `stop` wants exactly one live run.

From the benchmark, the server is the client's `vllm` provider (`src/p2c_task_re/llm.py`) and its roster is
`configs/models/bench_local.yaml`. Run these from the repo root:

```bash
eval "$(llm_servers/.venv/bin/llm-server env)"      # in the shell that runs Harbor
uv run python -m p2c_task_re.harbor_job configs/harbor/<job>.yaml --dataset outputs/datasets/<set> \
    --roster configs/models/bench_local.yaml --effort low --job-name <set>-qwen-local-low -n 64 -k 16
uv run harbor run -c configs/harbor/<job>.yaml -y
```

The model is `vllm/Qwen/Qwen3.8-27B`, kept apart from OpenRouter's `openrouter/qwen/qwen3.8-27b`. Its efforts
are `none`, `low`, `medium` and `xhigh` (the roster's); `high` and `max` are refused when the job is written
and when the agent is made. `none` sends `enable_thinking: false` with the card's sampling for that mode. A
request waits up to 6 hours for its reply. An empty reply is the model's answer and is not asked for again. A
tool loop sends each turn's `reasoning` back, and its tool-free last turn sends no tools. A request the server
stopped at shutdown (`finish_reason` "abort") is a failed call. A call costs $0. `harbor_job` gives each trial
a time limit from its output cap (3.5 hours at 128,000 tokens, 75 minutes at 32,000), in place of the tasks'
1,800 s. A trial past it is given up, which also ends its request on the server, and is not graded or rerun
(`SolverTimeLimit`). `-n` goes up to 256. The address is read once per process, so a server that is requeued
to another node needs a fresh `env` and a resumed job.

A run's files are in `outputs/llm_servers/<name>-<time>/` of the repo (gitignored, owner-only): the config as
submitted, the job script, the API key, the logs, `status.json` and, while it is ready, `endpoint.json` (URL,
node, commit, vLLM version, seed, KV cache size, when the job ends).

## What the Qwen server does

- **Thinking** comes back in `message.reasoning`, the answer in `message.content`. The model's own levels are
  `reasoning_effort` `low`, `medium` and `xhigh` (the default). **`high`, `minimal` and `max` are refused with
  400** by its chat template. `none`, or `chat_template_kwargs: {enable_thinking: false}`, turns thinking off
  without an error, and any level beside `enable_thinking: false` is ignored. A level is a sentence in the
  system prompt (none for `medium`), so `usage.prompt_tokens` shows which one was used.
- **Sampling** defaults to the model's own for thinking: temperature 1.0, top_p 0.95, top_k 20. For the mode
  without thinking its card asks for 0.7 / 0.80 and presence_penalty 1.5, which the benchmark client sends at
  effort `none`. Always send `max_tokens`: without it a reply may run to the end of the window.
- **Rollouts.** Separate requests differ, and so do the choices of one request with `n`. The server's seed is
  new at every start. A `seed` in a request fixes its random draws (with `n`, choice i uses seed + i) but not
  its text: under load the numbers depend on what else is in the batch. One seeded request also puts its whole
  batch on another sampler, whose speed was not measured.
- **Several turns.** Send each assistant message back with its `reasoning`: the template puts earlier thinking
  into the prompt (`preserve_thinking`).
- **Tools** work (`qwen3_coder` parser). The parser also runs on requests without tools: a `<tool_call>` written
  as text, in the thinking too, loses everything after it, the answer included, and so does `<function=` in an
  answer. An empty or cut answer with many completion tokens is the sign of it.
- **Text only, 262,144 tokens** of prompt and output together, 16-bit weights, no speculative decoding (not
  measured; see the config).

## Measured (2026-11-22, ampere7, vLLM 0.34.0)

Start to ready: 6 min 15 s the first time on a node (job 334463), 2 min 50 s with its kernels compiled (job
334511); the weights load in about a minute from /dfs. The KV cache differs a little by start: 47.3 and 49.4 GiB
per GPU, 1,860 and 1,947 blocks of 832 tokens. `llm-server bench`, every request at full output length (the
first start; the second gave the same rates at 64 and 128, and the table is for requests without a seed):

| Requests at once | Tokens each | Output tokens/s, all | per request | First token |
|---|---|---|---|---|
| 1 | 512 | 49 | 49 | 0.1 s |
| 16 | 1,024 | 679 | 42 | 0.3 s |
| 64 | 1,024 | 2,078 | 33 | 0.7 s |
| 64 | 12,000 | 1,737 | 27 | 0.7 s |
| 128 | 1,024 | 2,886 | 23 | 1.0 s |

- A running request holds 3 blocks whatever its length, plus one per 832 tokens of prompt and output. 64
  requests of 12,000 tokens used 62% of the cache, with no preemption. At 128 running the cache is full at
  about 9,100 tokens each, prompt included; after that the server recomputes requests, which is slower. About
  100 at once fit at 12,000 tokens, 35 at 40,000 and 11 at 128,000 (from 1,860 blocks).
- The rate falls as the cache fills: the 64 requests of 12,000 tokens began at 34 tokens/s each and ended at 23
  (27 is the average).
- The prefix cache works on this model: a second turn after a 29,000-token prompt reused 29,120 of 29,518
  tokens (3.5 s against 11.4 s), and eight rollouts of one prompt reused it.
- **Client timeouts.** At 23 tokens/s, 12,000 tokens take 9 minutes and 128,000 take 93; with a fuller cache
  it is slower (an estimate for 128 long requests is 15 tokens/s, 2.4 hours for 128,000), and time in the queue
  counts too. The benchmark client's `vllm` provider waits 6 hours for a reply (its other providers wait
  900 s). Keep the requests at once to what fits: about 100 at 12,000 tokens (`harbor run -n`).

## Safety

- The port is open to the cluster over plain HTTP. vLLM asks for its key under `/v1`, `/v2`, `/inference` and
  `/cohere` only, and other routes of it generate (`/invocations`); `guard.py` puts every path behind the key
  but `/health` and `/metrics`, and serves only `/v1/*`, `/tokenize`, `/detokenize` and `/version`.
- The key is new per run, readable by its owner only, in vLLM's environment and never on a command line. The
  job gets nothing of the submitting shell (`--export=NIL`), so no provider keys.
- vLLM runs offline (`HF_HUB_OFFLINE`), without usage reports, and does not log prompts. Compiled kernels are
  kept on the node's own disk in a folder of the owner's alone.
- The server ends itself (and frees the GPUs) when vLLM exits, misses 5 health checks in a row, or makes no
  token for 15 minutes with requests there (a hang that begins on an idle server is not seen). It is not started
  again for that; Slurm requeues the job only after a node failure.
- QOS `il` takes GPUs from `il-lo` jobs: submitting may preempt somebody's. `stop` a server that is not used.

## Add a server

Copy the YAML and set `name`, the model's `repo`, `revision`, `path` **and `served_name`** (nothing notices one
that was left from the copy), the GPUs and the `vllm serve` options; `show` validates it. Offline tests:
`.venv/bin/pytest -q -p no:cacheprovider` (no GPU, no Slurm, no network).
