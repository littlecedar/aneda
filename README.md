# Aneda

Aneda is a TP=4 inference engine for `deepseek-ai/DeepSeek-V4.1-Flash-1017` on four
DGX Spark (GB10) nodes over a switched 200 GbE RoCE fabric. It is a maintained fork
of [Picom's from-scratch `ds41f` engine](https://github.com/Picom-code/pico-dgx-ds4),
MIT, extended for weightless steering, structured logging, and the Little Cedar
Group launch and build contract. One deployment serves two names from the same
weights: the stock checkpoint, and a steered variant whose request has a GLP-39
refusal direction projected out of the residual stream for that request only.

## Provenance and credit

Aneda forks Picom's engine at upstream release v2.0, annotated tag `7c6e68e6` ->
commit `22a39ac236d497d0465cfcfebeff11f02b76818f`, tagged 2026-11-20. That engine is
itself a fork of Andy Shu's `blaesus/dsgx10` (MIT), and the engine, kernels, RoCE
ring and DSpark drafter come from that line. Picom's own work is the multi-user and
1M-context engine, the wide-step and draft machinery, and the v2 speed levers. The
thinking options, 100 images per request and video input are MiaAI-Lab's pull
requests #4, #5 and #6, merged upstream on 2026-11-16.

| Part | Whose, and where it came from |
|:--|:--|
| Engine, kernels, ring, drafter | Andy Shu, `blaesus/dsgx10`, MIT, 2026 |
| v2 engine release and front-end | Patrick Moorhead (Pico), `Picom-code/pico-dgx-ds4`, tag v2.0, 2026-11-20 |
| PR #7, streamed tool arguments | upstream's diff at `f9fce145`, 2026-11-28; carried whole, as commit and as `picom-pr7-stream-tool-args.patch` |
| PR #40, the `unit()` sampler fix | upstream's diff at `8eac8b1`; carried as `picom-pr40-unit-interval.patch` (clamp the uniform sample below 1, use `log1p`, so the Gumbel noise stays finite) |
| GLP steering, per-request log records, build and launch contract, `altar1` target dropped | Little Cedar Group, 2026-11-23 to 2026-11-29 |

Everything in `src/` outside those deltas is upstream's, and
`CHANGES.md` is the upstream change log. Upstream's MIT `LICENSE` and `NOTICE` are
unchanged and cover our changes too; our additions are under the same licence. No
model weights are in the repository.

Weightless is two streams or a refusal, never an alias. The steering patch adds a
reader for the GLP-39 vector (`msuiche/DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-39-L1-39-a0.75`
at `2715ffd5`, MIT, access-gated), a per-row steer flag on the step path, a second
served name in `dsfront`, and protocol v2 so an older engine and a newer front-end
refuse each other. With no vector loaded the engine refuses a steered submit and
`dsfront` answers 503; it does not answer stock under the second name.

## Our priors

These are the rules the fork is maintained by, not slogans. They decide what ships.

| Prior | In practice |
|:--|:--|
| A number carries its basis. | Each figure is marked measured, quoted or estimated, with a date and a box. Prose without a label is not a measurement. See the table below. |
| A gate is necessary, never sufficient. | A lever that passes every gate and costs throughput does not ship. The 2026-11-29 ratchet left `WIDE_SH`/`WIDE_AR`/`HEADG` out on a C1/C2 loss with no C5/C10 gain. |
| Compare ids, not impressions. | Identity is compared by token ids and steering polarity by the id sets of refused and answered verdicts. No claim rests on reading two texts side by side. |
| The shared pool owns the weights. | Checkpoint and vector come from the cluster's shared Hugging Face pool; anything staged outside it must be justified by latency. There are no per-node downloads at boot. |
| The fabric is switched. | Every rank reaches every other in one hop, and collectives are never relayed. Upstream's switchless ring stays in the tree as a reference and is not maintained here. |
| An image is reproducible from a pin. | The image is a pinned upstream commit plus four tracked patch files, with a fingerprint gate. The branch is for people and review, never a build input. |

## The runtime's facts

| Fact | Value | Basis |
|:--|:--|:--|
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1017` at `1bae0e10`, the revision the GLP-39 vector was derived against | pinned |
| Weights | FP8 (e4m3) dense, MXFP4 routed experts; converted to the engine's layout, never re-quantised | contract |
| Topology | TP=4, four GB10 nodes, one engine process per node, `dsfront` on rank 0 | contract |
| Fabric | switched 200 GbE RoCE v2, one hop to every peer | contract |
| Context ceiling | 1,048,576 tokens served; a prompt at the full window is refused, because template tokens and the reply share it | contract |
| Slots | 16: four hold 1M, twelve hold 128K, smallest-fit admission | contract |
| Reply ceiling | 32,768 `max_tokens`, both the default and the hard cap; a larger request is clamped, never refused. This is dsfront's own default, passed by the launcher and not overridden by the recipe (`ANEDA_MAX_TOKENS` raises it) | dsfront `--max-tokens` |
| Endpoint | `POST /v1/chat/completions` and `/v1/models` on port 8000; keyless by default, `ANEDA_AUTH=1` enables a generated key and dsfront's `--api-key-file` | contract |
| Served names | `deepseek-ai/DeepSeek-V4.1-Flash-1017` (stock, listed first) and `deepseek-ai/DeepSeek-V4.1-Flash-1017-Weightless` (steered) | contract |
| Image | `ghcr.io/littlecedar/aneda@sha256:a4913a6e8a504b8c2a52fcbbe0ad5e902d2bee981dc1845869ae21fca77742b7` | pinned 2026-11-30 |
| Version | 2.0.1; the version file is `recipes/ds4/aneda.version` in the registry, passed to the build as `ANEDA_VERSION` | contract |
| Ladder | 93 / 101 / 111 / 131 / 140 aggregate decode t/s at concurrency 1 / 2 / 5 / 10 / 16 | measured 2026-11-29 on 2.0.0, four GB10 nodes |
| TTR | about 41 s, container start to `front.listen` | measured 2026-11-29 on 2.0.0, four GB10 nodes |
| BFCL tools leg | 88.2 % (1,094 of 1,240) | measured 2026-11-30 on 2.0.1, four GB10 nodes |
| Needles | 3/3 at 131,072 and 3/3 at 524,288 | measured 2026-11-30 on 2.0.1, four GB10 nodes |

The C1-C10 cells and the C16 cell are separate boots in one declared quartet window,
7 runs per cell (C10 5 in the baseline boot), so the row is a window, not a single
serve. The 2.0.0 digest's receipt paths and every per-cell table, failed group
included, are in the registry lane doc:
[`recipes/ds4/README.md`](https://github.com/littlecedar/sparkrun-recipe-registry/blob/main/recipes/ds4/README.md),
sections "Measured: lever ratchet on the 2.0.0 digest" and "Measured: the C16 cell".
That doc is the reference when a figure here and a receipt disagree.

## Build and run

The build contract lives in the registry, not in this tree: the checkout is the fork's own
name (`~/src/aneda`), the code inside it is `src/` (upstream calls that directory
`ds41f-4xgx10-switchless/`), and the image is built from upstream's commit plus the
registry's patch series.

1. Build on a GB10 node. The engine compiles `sm_121a` and nothing else, so an x86
   host produces binaries the fleet cannot run. From a checkout of
   `littlecedar/sparkrun-recipe-registry`:

   ```
   tools/upgrade-picom.sh --image aneda --host <build-node> --ref v2.0
   ```

   The script fetches upstream at `22a39ac2`, applies `picom-pr7-stream-tool-args.patch`,
   `aneda-weightless-steering.patch`, `aneda-structured-logging.patch` and
   `picom-pr40-unit-interval.patch` in that order, proves the build fingerprint,
   publishes to `ghcr.io/littlecedar/aneda` and moves the digest pins only after an
   anonymous pull succeeds. `Dockerfile.aneda-ds41f` is the build itself.
2. Run it from the registry recipe, which is the only launch contract:

   ```
   sparkrun run recipes/ds4/deepseek-v4.1-flash-1017-aneda-tp4-1m.yaml \
     -o env.ANEDA_RANK_TAILS=30,31,32,33
   ```

   The `aneda` runtime and `aneda-launcher` mod resolve each node's RoCE device,
   GID, fabric address and rail tail at serve time, render the engine's fleet file,
   stage the GLP vector from the shared pool and start the vision encoder. The
   tails are the one per-cluster value the recipe cannot carry.
3. The first boot on a node converts its 72.38 GiB rank slice and packs its Engram
   shards, which is hours; a warm boot reaches `front.listen` in about 41 s. Check
   it with `GET /v1/models` (both names listed), one request per name, and a
   `event=stats` line from each side showing `reqs_stock` and `reqs_steered`.
   The engine's own bench and build instructions are in
   [`src/README.md`](src/README.md); the
   per-commit history is in [`CHANGES.md`](CHANGES.md).

## Out of scope

- Multi-node beyond four ranks. The engine is TP=4 on four boxes; there is no
  pipeline or expert partition across a fifth node.
- Hosts other than GB10. The binary targets `sm_121a`, and the `aneda` runtime
  refuses any node it cannot identify as a GB10 before a conversion can start.
- Switchless rings. Upstream's cable-ring configuration, its relay split and its
  per-port cabling table remain in the tree as reference material and are not
  exercised or supported by this fork.
- Anything no gate has covered: another checkpoint, another steering vector, a
  different quantization, or a topology change. Passing a gate is necessary, and
  only the recipe above has been measured on the box in the table.
