# Chronicle Memory — SillyTavern / TauriTavern Extension

Self-contained thin client extension ready to be copied into your SillyTavern or TauriTavern extensions directory as `chronicle-memory`:

- SillyTavern: `data/default-user/extensions/chronicle-memory/` (or `public/scripts/extensions/third-party/chronicle-memory/`)
- TauriTavern: `<tauri-data>/default-user/extensions/chronicle-memory/`

## Highlights
- **Explicit Per-Chat Opt-In**: Utility cards stay isolated; click **+ Enable for This Chat** after sending your first chat message to enroll a story.
- **Card & Lorebook Seeding (`Scan Card`)**: Populate initial NPCs, visual descriptions, locations, and starting relationships directly from active character card fields and lorebooks.
- **Gapless Prompt Trimming (`chronicle_memory_intercept`)**: Calls `POST /v1/retrieve`, injects the `[CHRONICLE MEMORY]` block at `IN_CHAT` depth, and hides only already-extracted messages using batched `trimStride` for cache stability.
- **Top Bar & Built-in Wand Menu Popup**: Automatically adds **Chronicle Memory** to SillyTavern's built-in wand menu (`#extensionsMenu`) and extension drawer, and optionally mounts a status brain icon + badge on `#extensionTopBar` if the Chat Top Bar extension is installed, opening **Review Queue**, **Jobs**, **Inspector & Linter**, **Entities & Locks**, and **Token Usage** tabs.
- **Speculative Prefetch & Continuity Linter**: Runs `/v1/prefetch` and `/v1/lint` right after replies arrive to catch weekday drift, visual contradictions, or off-scene knowledge leaks.
- **Extractor Relay**: Connects to local LM Studio / Ollama (preempting when local ComfyUI `/queue` is busy) OR any remote OpenAI-compatible API with `json_schema -> json_object -> plain` fallback.
- **Inline Help Tooltips & `/mem` Commands**: Hover `?` beside any setting for concise guidance, or use `/mem enable | disable | status | inspect | sync | extract | visual <name> | time YYYY-MM-DD HH:MM`.

## Before Enabling
Disable overlapping memory extensions (`SillyTavern-MemoryBooks`, `sillytavern-character-memory`, `ST-NPC-Book`, etc.) to avoid duplicate prompt injection and unnecessary token bloat.
