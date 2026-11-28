# kyty-capture: frame captures of the native path

A RenderDoc/PIX-style capture of what a title gives the GPU, for the BC-250 native path (and Kyty's Vulkan
path for the buffers and shaders that still go through it). The emulator writes a `.kcap` file; `kcap.py`
reads it on any machine (pure Python, no packages).

Code: `src/graphics/native_gpu/frameCapture.{h,cpp}`, hooked into `agc.cpp` (the title's submissions),
`nativeShadow.cpp` (what the native path did with each buffer), `pipelineCache.cpp` (Kyty's shader
recompiler), `videoOut.cpp` (flips and presented frames) and `window.cpp` (the hotkey).

## Taking a capture (on the board)

| | |
|---|---|
| **Ctrl+7** | capture the next frame: everything its buffers reach, plus a snapshot of all GPU-mapped guest memory first (`full`) |
| `KYTY_CAPTURE_MODE=refs` | make Ctrl+7 (and a bare `capture`) skip the full snapshot: smaller, faster, may miss memory only shader code computes |
| `KYTY_NATIVE_GPU_CTL=1`, then `echo "capture 2 full" \| socat - UNIX-CONNECT:/tmp/kyty-ctl.sock` | from a script / ssh: N frames, `full` or `refs` |
| `KYTY_CAPTURE_AT_FLIP=3000` (or `=3000:2`) | once, at the title's 3000th flip request (N frames) |

The capture starts one frame after the request: that frame only tracks the register state the title set
earlier and does not set again. The log says `capture: recording ...` and, when done,
`capture: <path> written (...)`. Files go to `./kyty-captures/capture-<date>-f<flip>.kcap`
(`KYTY_CAPTURE_DIR`). The game stalls while it records (seconds; longer with `full`), then runs on.

The window needs keyboard focus for the hotkey. Under gamescope / Steam Game Mode use the control socket
over ssh, or `KYTY_CAPTURE_AT_FLIP`.

### RAM and disk

Nothing is accumulated in RAM. Memory is read page by page and streamed to disk by a writer thread through a
queue capped at `KYTY_CAPTURE_QUEUE_MB` (64): when the disk is slower, the game waits. The capture's own
indexes (page dedup, pages already read) are capped at `KYTY_CAPTURE_INDEX_MB` (96) in total. Past that,
repeated pages are written again rather than remembered, so only disk use grows. A `full` snapshot never
keeps per-page state. SPIR-V of Kyty's recompiler is kept in RAM (a few MB) so a capture has the modules
compiled before it (`KYTY_CAPTURE_SPIRV=window` keeps only those compiled while capturing).

Disk: pages are stored once per distinct content (XXH3-128), all-zero pages not at all. A `refs` frame is
typically hundreds of MB to a few GB, a `full` one up to the title's GPU memory (several GB).
`KYTY_CAPTURE_MAX_MB` (32768) caps the page data; past it pages are marked truncated, and `info`/`verify`
say so. Compress the file for transfer (`zstd -T0 -19 x.kcap`); it compresses well.

## What is in a capture

- **Every command buffer as the title submitted it**: DCBs, ACBs (each compute queue) and AGR DCBs, before any
  translation. Each one also comes as the CP runs it (INDIRECT_BUFFER calls and chains, AgcCbBranch, REWIND
  stretches inlined by the native path's own `FlattenIndirectBuffers`), with where each stretch came from.
- **The memory they reach, as of the submission**: register tables (`SET_*_REG_INDIRECT`, `LOAD_*_REG`), every
  stage's shader code (swept to `s_endpgm` with the gfx10 decoder, plus a page), and user data. Every user-data
  pair that is a pointer is followed into its table and the tables behind it (two levels), with the V#
  (buffer) and T# (texture) ranges found there. Also: index buffers, indirect arguments, DMA/COPY sources,
  waited-on labels, and color/depth/stencil/HTILE/DCC/CMASK/FMASK surfaces. Small ranges
  (`KYTY_CAPTURE_RECAPTURE_KB`, 256) are read again at every submission that reaches them, because titles
  rewrite constants between submissions. Large ones are read once per capture.
- **`full` mode**: every GPU-mapped guest range besides, at the start. That is the "nothing can be missing" mode:
  use it when the result has to match retail exactly.
- **The targets' final contents** when the capture ends, and every **presented frame** (the pixels shown).
- **The native path's result** for each buffer: the IB that ran on the gfx/compute ring, or the refusal (packet
  and offset) that sent it to Kyty's Vulkan path, plus the translator's full register shadow before the buffer
  (the exact state the GPU started from).
- **Kyty's recompiled shaders**: for each guest shader the Vulkan path used, its guest code, the SPIR-V
  module, and the dispatches the recompiler skipped (with the reason).
- The title's own **debug markers** (libSceAgc push/pop/set) become the event tree.

## Reading it (anywhere)

```
python3 kcap.py info    x.kcap                 # summary, refusals, coverage
python3 kcap.py events  x.kcap                 # event list under the title's markers
python3 kcap.py state   x.kcap 1234            # full state of event 1234 (JSON)
python3 kcap.py packets x.kcap 5 [--raw]       # PM4 listing of submission 5, registers named
python3 kcap.py mem     x.kcap 0x2fa000000 0x10000 --at 1234 -o buf.bin
python3 kcap.py export  x.kcap out/ --states --resources
python3 kcap.py verify  x.kcap
```

`state` gives, per event:
- the shaders (address, length, VGPR/SGPR counts, user SGPRs);
- the **scalar loads each shader makes from its user data**, resolved against captured memory. These are the
  descriptors the shader really fetches: T# decoded (base, format, size, mips, swizzle mode), V# decoded
  (base, stride, records, format), S#, and nested tables one level deep;
- color targets, depth/stencil, viewports, raster and blend state;
- the native path's verdict and the Vulkan modules bound for those shaders;
- every register by name (names from `src/graphics/guest_gpu/pm4.h`).

`export` writes:
- `events.json` and `submits.json`;
- per submission the raw, inlined and native IB dwords and the translator shadow;
- shaders as `.bin`, with a `.s` disassembly when `llvm-objdump`/`llvm-objcopy` (LLVM 15 or later, gfx1013) are
  on PATH;
- SPIR-V as `.spv`, with `.spvasm` when `spirv-dis` is on PATH;
- presented frames as `.raw`, `.json` and `.png` (linear and SW_64KB_R_X at 32 bpp; `--order bgra|rgba|rgb10`);
- with `--states`, one JSON per event;
- with `--resources`, the bytes behind every V#/T# a shader loads, with the decoded descriptor next to them.
  Textures stay as the GPU lays them out (swizzle mode in the JSON).

`kcap_selftest.py` builds a synthetic capture in the exact on-disk format and checks the reader against it.
`FORMAT.md` documents the file for your own tools.

## Limits worth knowing

- Memory is captured **when the title submits** a buffer (the CPU timeline, as RenderDoc does). Data the GPU
  itself produces during the frame shows as it was before. That covers render targets, GPU-written buffers and
  indirect arguments a compute pass fills. The final targets and the presented frames show the result. There
  is no replay yet: no per-draw output images.
- In `refs` mode, what a shader reaches through addresses computed in its own code (not from user data or the
  tables behind it) can be missed. `full` mode covers it.
- T# and render-target sizes are upper bounds (16 bytes a texel), capped at `KYTY_CAPTURE_IMAGE_MB` (64)
  per range, so a capture may hold a little memory around each resource.
- The per-event register state is exact when the native path dumped its shadow for the buffer (`state_from`
  says which). Otherwise it is carried from the preroll frame and earlier buffers in the capture.
