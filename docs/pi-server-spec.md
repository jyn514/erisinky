# Inkling server for Pi — provisional specification

## Purpose and status

Run Pi against Inkling 2 Mini on one Apple Silicon machine, using erisinky for inference. Pi owns the transcript and executes tools. A new server command in `inkling-ikv` translates Pi requests, queues work, and selects a retained model session; erisinky holds that session's live KV and convolution state. Pi connects through an OpenAI Chat Completions model entry; retained sessions also require the affinity settings below. The server recognizes reusable file-read results from the tool calls and results already in each request.

The Pi protocol and ownership boundaries are selected. The sparse pool and `.ikv` are candidate inference and cache paths until they pass the Pi integration checks below; this is not an implementation claim. Tool-call handling, session reuse, and cache payoff still need end-to-end checks. The local checkout contains the `Q4_K_M` GGUF and a vision projector. The M4 pair-wide layout runs dense inference and a two-session `Kv256kPool` decode check (`src/engine.rs`, `src/kv256k.rs`); a short companion `.ikv` pack and sparse mount also completed on this machine.

```text
[EXISTING] Pi: transcript and tool execution
      |
      | Chat Completions requests and streamed replies
      v
[NEW] Pi server command in inkling-ikv
      | Translates messages, queues requests, selects sessions
      |
      +--> [EXISTING] erisinky
      |    One Engine and Kv256kPool; live Kv256kSession per conversation
      |
      +--> [EXISTING] inkling-ikv cartridge code
           Packs text and mounts it into the selected session
```

## Inputs and ownership

- The operator supplies one GGUF path at startup. The server loads that model once and fails startup with the path and OS error if it cannot open it. It does not download weights. The 69.4 GB shown for the [LM Studio repository](https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF/tree/main) is the sum of its files; its `Q4_K_M` GGUF is 17.5 GB.
- Erisinky provides the tokenizer and owns weights, prefill, decode, sampling, and live KV and convolution state. The server renders messages in Inkling's format, calls that tokenizer, and records the resulting token IDs for exact-prefix checks. The selected sparse path already has `Kv256kPool` and `Kv256kSession` (`src/kv256k.rs`); the first server retains these sessions in memory and does not require a new erisinky snapshot API. The dense `Engine::snapshot` omits full-attention KV (`src/engine.rs`) and is not used for session retention.
- Pi owns its transcript, tool definitions, tool execution, and tool-result text. The server never runs a Pi tool or edits Pi's transcript.
- The new server command in `inkling-ikv` owns HTTP translation, a queue, the mapping from Pi session identity to `Kv256kSession`, and the exact rendered tokens used to decide reuse. It calls erisinky for model work; it does not copy KV or convolution buffers. It accepts tool calls from the model and returns them to Pi without executing them.
- Existing `inkling-ikv` code owns cartridge packing, validation, and mounting. Its packer accepts token IDs, and its sparse mount takes a `Kv256kPool` and the selected `Kv256kSession`. The current TUI worker keeps one conversation and runs its own tools, so the new server does not use that worker loop. Its native output parser may be shared after extraction, but the cartridge format needs no rewrite ([source](https://github.com/Eriskii/inkling-ikv)). This document lives here because erisinky supplies the inference and session contracts.

## Client contract

Expose `POST /v1/chat/completions` on loopback for Pi's streaming requests. Pi configures the server as an `openai-completions` provider with `baseUrl` ending in `/v1`; [Pi documents this configuration](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md). Set Pi's `compat.sendSessionAffinityHeaders: true` and `compat.sessionAffinityFormat: "openai-nosession"`; Pi then sends `x-session-affinity` for its session when cache retention is enabled ([Pi configuration](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models-configuration.md), [provider source](https://github.com/earendil-works/pi/blob/main/packages/ai/src/api/openai-completions.ts)). A request without that header runs from its supplied history and keeps no session state.

Accept text `system`, `developer`, `user`, `assistant`, and `tool` messages, plus Pi's function-tool definitions. An assistant message with `content: null` and `tool_calls` is valid. Serialize them deterministically to Inkling's native message and tool-declaration format. Preserve message order, tool-call IDs, and tool-result association. The effective reasoning setting comes from a supported request `reasoning_effort` value, or the server's configured default when absent. Unsupported content, options, or model IDs receive a clear 4xx JSON error; they are never silently dropped. Images, custom/grammar tools, enforced `strict: true` schemas, and the Responses API are outside this contract.

Pi's current Chat Completions provider sends `stream: true`, `stream_options.include_usage: true`, usually `max_completion_tokens`, and function tools with `strict: false`; it may send `store: false`, sampling values, and `reasoning_effort` when the model is configured for reasoning. The server must accept those fields and provide the standard usage trailer when requested. It exposes Inkling's thinking text as streamed `reasoning_content` and accepts that field when Pi replays an assistant message. The Pi configuration must declare text input, reasoning support, and a context limit that the selected backend can actually serve. [Pi provider source](https://github.com/earendil-works/pi/blob/main/packages/ai/src/api/openai-completions.ts)

Support Pi's `stream: true` requests with Chat Completions SSE chunks and `[DONE]`; reject `stream: false` explicitly. Stream confirmed prose as it is generated; hold ambiguous output until it is known to be prose or a tool call, so native tool markup never leaks as text. Emit a tool call only after its name and JSON arguments are complete, with `finish_reason: "tool_calls"`; a normal answer ends with `finish_reason: "stop"`. If output ends at the token limit, report `length`. Never execute a tool inside the server.

For `tool_choice`, support omitted/`auto` and `none`. A named forced choice remains unsupported until tested with the base model; reject it explicitly. The transport guarantees that emitted tool calls are syntactically valid and refer to a declared tool. It cannot guarantee that the model chooses the right tool or chooses one at all. A truncated candidate call yields `finish_reason: "length"` without a tool call; a malformed completed call yields an explicit response error, or an SSE error if streaming has started. Neither becomes an executable tool call.

## Request path and scheduling

1. Validate and render the complete request before scheduling GPU work. Include model identity, tool declarations, reasoning setting, and message content in the rendered token sequence.
2. For the `x-session-affinity` identity, compare the new rendered tokens with the retained session's tokens. Reuse the live `Kv256kSession` only when its tokens are an **exact prefix** of the request; otherwise release that session and replay the request from the start. Track any generated token awaiting prefill separately from tokens already committed to KV, as the existing single-conversation harness does. A token count alone cannot establish a match. No older checkpoints or cross-session prefix lookup are required. Exact matching does not imply numerical identity with dense raw prefill: sparse KV compression or an earlier `.ikv` mount may already have changed the state.
3. Process eligible `.ikv` spans in message order after the exact prefix. For each span, prefill preceding ordinary tokens, mount the cartridge for the matching tool-result text, then continue with later tokens or spans. This reuse is **approximate** because the cartridge was produced under a different prefix. If the cartridge is missing, stale, invalid, or unsuitable at that position, prefill the original text.
4. Generate the response, stream it to the client, and retain a resumable state for future exact-prefix matches.

Multiple clients may hold distinct conversations and wait in the queue. One engine performs one generation or cartridge-pack operation at a time; queued requests use arrival order and take priority over packing. Packing runs only while no request is queued and yields at a safe chunk boundary when a request arrives. Network reads and SSE writes must not hold the engine idle unnecessarily. A disconnected queued request is removed. An active cancellation stops at a safe generation boundary and publishes no reusable state from an incomplete turn.

Use one `Kv256kPool` for the loaded model and one live `Kv256kSession` per retained Pi identity: the pool allocates across multiple sessions, and the companion `.ikv` mount path already targets it (`src/kv256k.rs`, [companion source](https://github.com/Eriskii/inkling-ikv)). The server records each session's rendered tokens and pending generated token; erisinky keeps its KV pages, sliding-window pages, and convolution slot. Size the pool for the configured number of retained sessions even though only one request generates at a time. Never share a live session between Pi identities. An edited transcript or an evicted session is replayed from the start, which preserves separate conversations without a general prefix-cache index.

## `.ikv` admission and reuse

For each received text `tool` message, find its preceding assistant `tool_calls` entry by `tool_call_id`. If that call names Pi's file-read tool `read`, the message's `content` is eligible for cartridge packing; the server already sees Pi's final normalized text ([Pi provider source](https://github.com/earendil-works/pi/blob/main/packages/ai/src/api/openai-completions.ts)). The server tokenizes and hashes that exact text, schedules packing only when the engine is idle, and stores the cartridge under its cache directory. The first request uses ordinary prefill if no cartridge is ready; packing failure cannot block the model request.

When a later Chat Completions request contains the same text as a complete `read` tool-result body, the server verifies exact bytes and token IDs before using its cartridge. The tool name or path alone is never sufficient to match. A changed file result has different content and therefore misses; a cold or invalid cartridge uses normal prefill. This mechanism can later admit other stable text blocks, but the first integration admits `read` results only.

Only complete text tool-result bodies are eligible. The server must not infer a reusable file span from a path string, a `bash` command, or a substring of unrelated message text.

## Resource and failure behavior

Use one selected GGUF, not every file in a model repository. MoE reduces active computation. The engine maps the whole selected file, although not every page must be resident at once; if active weight pages exceed available memory, paging can make inference impractical. The machine checked for this draft is an Apple M4 with 32 GB of unified memory (`system_profiler SPHardwareDataType`); the README's 48 GB M5 Pro measurements do not establish its performance. Memory planning must include resident weights, each retained session, scratch buffers, and any `.ikv` pack work. Set a configurable memory budget and evict idle session state before accepting work that would exceed it; if a single request cannot fit, return a clear resource error instead of crashing or silently truncating context.

Return a clear error for invalid requests, exhausted context, unavailable model, and engine failure. A cartridge error falls back to raw prefill only if the original text is still available and the fallback fits; expose that miss in diagnostics. Default logs report request outcome, queue time, prefill tokens, exact-prefix reuse, `.ikv` reuse, and failures without logging prompt or tool-result bodies.

## Acceptance evidence

Local wire check on Pi 0.84.4 (2026-11-28): an isolated Pi configuration sent a streamed request to a loopback mock with `stream_options.include_usage`, `store: false`, `max_completion_tokens`, `reasoning_effort: "low"`, and `x-session-affinity`. The mock returned a `read` tool call; Pi executed it and sent a second request whose `tool` message contained the file text and matching `tool_call_id`. This checks the client protocol and file-result identification, not Inkling inference, state reuse, or answer quality.

Local engine check on the 32 GB M4 (2026-11-28): erisinky built offline and loaded `models/Inkling-2-Mini-Q4_K_M.gguf`, reporting 16.3 GiB of mapped weights. A layout probe identified pair-wide tensor accumulators, and a dense optimized path was added for them. One 777-token prompt measured 265 tok/s on that path versus 202 tok/s on the fallback from the same build; its next-token distributions were closer to token-by-token decode than the fallback at 65, 256, and 777 tokens. Two identical 53-token raw prompts produced the same two tokens as single-stream decode in packed and shared-prefix batch modes. The 6-class MoE parity check at batch 64 had relative L2 error below 0.00016, and a two-session sparse pool decode completed. The disk expert offloader matched resident batch logits bit for bit across 16 outputs in each of two policies. These checks do not establish `.ikv` quality, long-context correctness, or speed on other workloads.

Local companion check on the 32 GB M4 (2026-11-28): a temporary `inkling-ikv` checkout built against this erisinky source. It packed a 79-token file as KV4, mounted it through the dense `read` command, and answered its marker question correctly. Its sparse TUI compiled a 77-token copy, mounted it into `Kv256kPool` through `/mount`, mounted it again for `read_file`, and answered `ORCHID-73`; the two sparse mount reports were 51.4 and 34.2 ms. A separate raw base-model prompt with one declared `read_file` function emitted a native `read_file` call for the requested path. These short checks establish that the local pack and mount path runs on M4; they do not test the Pi server or repeated-read time savings. Compare sparse long-context logits against a reference before calling that backend validated for the intended workload.

The main `.ikv` integration work is matching the complete tool-result text, scheduling packing, and mounting into the selected Pi session. Check one real repeated file-read task for correct integration and time savings; this is not a general test of whether `.ikv` is useful. Session selection needs precise token accounting but can use existing live sparse sessions; a wrong match is serious, so verify it with interleaved turns, an edited message, cancellation, and a response stopped at the token limit. Streaming tool calls needs Pi protocol checks for partial and malformed native output; the companion TUI already contains a native output parser, which can be reused without its worker loop.

- A Pi session backed by the implemented Inkling server completes a plain text turn, a second turn, and a tool call with its result; tool execution occurs in Pi. Check thinking replay, usage trailer, and finish reason in Pi's streaming path.
- Two interleaved Pi sessions with session-affinity headers produce distinct continuations while the engine executes one request at a time. Editing an earlier message causes full replay for that session. Advancing one session cannot change another's saved state.
- A repeated unmodified transcript reuses its exact prefix. After one `read` result is packed, a different conversation containing the same result mounts `.ikv`; changed content and failed packing take the raw-prefill path.
- On the 32 GB M4, run a real Pi coding task that reads a file, wait for cartridge packing, then repeat the task in a fresh Pi session with the same file content. Compare the sparse server with `.ikv` enabled and disabled, using the same model, tools, and task success check. Record packing time, first-use and repeated-task time to first token, total elapsed time, and task result. This checks the Pi integration and whether the repeated read repays packing; repeat a timing only if variation obscures that answer.
- Run the chosen GGUF on the intended machine with two retained sessions and a cartridge pack. Record peak resident memory, queue delay, and paging behavior before setting a default session budget.

## Deferred decisions

Codex's Responses API, image input, non-streaming Chat Completions, model listing, cross-session prefix lookup, forced named tools, remote access, parallel GPU generations, and on-disk persistence of live conversation states are separate work. The selected Pi version, the exact cartridge eligibility policy, and the session memory budget remain to be fixed by the acceptance checks above.
