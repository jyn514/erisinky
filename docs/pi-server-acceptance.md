# Patched inkling-ikv Pi server acceptance on the 32 GB M4

The tested setup uses Pi 0.85.1, the Inkling 2 Mini Q4_K_M GGUF, and a loopback Chat Completions server with two retained sessions and an 8,192-token context.
Pi reads the file and replays both tool results and reasoning in its own transcript.
Erisinky keeps the live model state.
The tested patched `inkling-ikv` server packs complete `read` results during idle time and can use a cartridge for the same result in a new Pi session.

## Protocol and session behavior

| Requirement | Acceptance evidence |
| --- | --- |
| Pi streaming through completion and tool execution | One real Pi affinity completes a plain turn, resumes with the original reasoning and the correct code, and executes `read` on its third user turn. The client accepts reasoning and text deltas, a usage trailer, and `[DONE]`. Pi's follow-up contains the file bytes and matching tool-call ID. The later requests reuse 802, 867, and 964 tokens. |
| Native incomplete or malformed tool output | Companion tests cover truncated and malformed native frames. In a separate loopback transport check, Pi receives the server's terminal `length` or SSE error shape and executes no tool in either case. |
| Exact-prefix retention and isolation | Two interleaved affinities recall different codes and reuse 102 and 77 tokens. An edit to the first message forces full replay. The retention test also changes the pending sampled token and checks that the changed history cannot match. |
| Requests without affinity | A stateless follow-up recalls the code from its supplied history and reports zero prefix reuse. |
| Cancellation and generation limit | A one-token cap returns `length` and usage of one completion token. A disconnected active job stops, the disconnected queued job is skipped, and the next request succeeds. |
| Invalid requests and model paths | The transport returns JSON 4xx for unsupported model, image, non-streaming mode, forced function, oversized context, and orphaned tool result. Startup reports the missing path and OS error, rejects a readable non-GGUF file with the path, and rejects a 16,000 MiB budget for these weights. |
| Request above pool capacity | With a configured context of 131,072 and a 1,024 MiB pool budget, a request for 130,000 completion tokens stays within the context limit but receives HTTP 503 with `resource_error` before generation. |

## Repeated file read

The task asks Pi to read `src/sampler.rs` and identify which function clamps `top_k` to at least one.
Both runs identify `Sampler::new`, and a changed file that renames the function produces `Sampler::build` through raw prefill.
An invalid cartridge falls back to 1,081 tokens of raw prefill and produces the same answer.
Replacing the disposable cache directory with a regular file after startup produces an explicit pack error.
Both reads still complete through raw prefill, including the repeat after the pack error.

Before the cold task, a separate conversation takes the first session slot.
The server packs the file result while that conversation and the cold task both have retained state.
It evicts the older session when the fresh repeat arrives.
The pack took 7.315 s and the fresh task mounted all 1,076 file tokens, leaving five tokens to prefill in the tool-result request.

| Cartridge setting and task | Whole task | Initial time to first token | Tool-result time to first token |
| --- | ---: | ---: | ---: |
| Enabled, cold | 16.243 s | 4.440 s | 7.303 s |
| Enabled, fresh-session repeat | 14.060 s | 4.483 s | 0.372 s |
| Disabled, first task | 16.840 s | 4.566 s | 7.503 s |
| Disabled, fresh-session repeat | 16.886 s | 4.581 s | 7.483 s |
| Enabled, invalid cartridge | 18.556 s | 4.853 s | 7.911 s |
| Enabled, changed file | 17.122 s | 4.665 s | 7.701 s |

Time to first token starts when the request reaches the local test proxy and ends at the first reasoning, prose, or tool-call delta.
The cartridge saved 7.111 s before the first token after the read and 2.826 s across the whole repeated task.
One repeat did not repay 7.315 s of packing on this task.
The mounted tool-result turn sampled 128 completion tokens, versus 43 with cartridges disabled.
These rows record individual runs and their observed task results.

The server reported peak Metal allocation of 18,108,874,752 bytes during packing and peak process RSS of 544,980,992 bytes for the enabled run.
Inference turn queue time was 0 ms for the enabled benchmark.
New requests during the separate failed-pack check queued for 93–322 ms while pack work was pending.
Across startup and the enabled run, system-wide VM counters rose by 460,860 pageins, 76 pageouts, and 419 swapins, with zero additional swapouts at 16 KiB per page.
The VM counters include unrelated host activity.
The settings tested here use a 24,576 MiB inference memory budget and a 2,048 MiB cap for the pool.

## Sparse context reference

The logit probe supplies identical tokens to the dense FP16 reference and the server's sparse KV4 configuration with 64-token pages, 128-token chunks, and up to 128 retrieved far pages.
It compares logits after 1,024, 4,096, and 8,128 tokens in one stream built from the sampler fixture.

| Context | Relative L2 difference | Cosine similarity | Top 10 overlap |
| ---: | ---: | ---: | ---: |
| 1,024 | 0.05215 | 0.99875 | 7 |
| 4,096 | 0.16856 | 0.99507 | 6 |
| 8,128 | 0.32094 | 0.95696 | 8 |

The most likely token was the same structural token at all checkpoints.
At 8,128 tokens, configuring zero far-page retrieval reduced cosine similarity to 0.62383 and top-10 overlap to two.
With the selected configuration a separate near-limit server request retrieved the correct hex marker after a 7,286-token prompt.
After an interleaved request, the original session retrieved the same marker with a 7,471-token prompt and reused 7,462 tokens.

## Scope of verification

These results apply to the earlier patched `inkling-ikv` server with 128-token sparse prefill chunks and the accompanying erisinky engine changes. The server now lives in the sibling Pinky repository with 256-token chunks; this report does not validate that later configuration.
The [server spec](pi-server-spec.md) gives the current ownership and protocol contract.
The enabled benchmark used build 93338 and the disabled baseline and final behavior checks used build 91407.
The delta between those builds handles a checked summary result in the existing companion task benchmark command.
Both use the same Pi server and checked inference paths.
The normal path exercised the checked Metal command waits, and source inspection traces their failures to explicit errors and session cleanup.
No hardware failure was induced.

The raw scripts and logs were temporary local evidence. The workload, configuration, observed behavior, and numerical results needed to interpret the checks are recorded above.
