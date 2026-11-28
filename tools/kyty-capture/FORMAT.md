# .kcap format, version 1

Little-endian, no padding. Written by `src/graphics/native_gpu/frameCapture.cpp`, read by `kcap.py`.

## Header (32 bytes)

| offset | type | |
|---|---|---|
| 0 | char[4] | `KCAP` |
| 4 | u32 | version (1) |
| 8 | u32 | header size (32) |
| 12 | u32 | page size (4096) |
| 16 | u64 | CLOCK_MONOTONIC ns at the start |
| 24 | u64 | 0 |

## Chunks

Then chunks until the end of the file: `u32 type, u32 0, u64 payload_bytes`, payload. A reader skips the
types it does not know. A file without an END chunk was cut short (the emulator stopped).

`seq` is one counter for the whole capture: each event takes the next value, and the memory read for
an event carries its seq. **Memory as of seq S** is, for each page, the MEMMAP entry with the largest
seq not above S.

| type | name | payload |
|---|---|---|
| 1 | INFO | JSON: tool, version, frames, mode (`refs`/`full`), flip_request, gem, cmdline, env |
| 2 | PAGE | u64 id_lo, u64 id_hi (XXH3-128 of the page), 4096 bytes. An id can appear again once the writer's dedup index is full: the copies are identical |
| 3 | MEMMAP | u64 seq, u64 base (page aligned), u64 requested va, u64 requested size, u32 pages, u32 reason, then pages x (u64 id_lo, u64 id_hi) |
| 4 | SUBMIT | u64 seq, u64 time_ns, u32 kind (0 DCB, 1 ACB, 2 AGR DCB), u32 queue, u64 va, u32 dwords, u32 frame, char[16] thread, u32 inlined, u32 flat_dwords, u32 pieces, u32 why_bytes, dwords x u32 (as submitted), pieces x (u32 dw, u32 len, u64 va), flat_dwords x u32 (when inlined), why |
| 5 | FLIP | u64 seq, u64 time_ns, u32 frame, i32 handle, i32 index, i32 flip_mode, i64 flip_arg, u32 eop, u32 ctx |
| 6 | PRESENT | u64 seq, u64 time_ns, u64 address, u64 size, u32 width, height, bytes_per_pixel, pixel_format, tile_mode, flip_ctx, frame. Its pixels: MEMMAP reason 14 with the same seq |
| 7 | TRANSLATED | u64 seq, u64 time_ns, u32 acb, u32 agr, u64 native frame, u64 orig va, u32 orig dwords, u32 status, u32 refused op, u32 refused dw, u64 chunk source va, u64 flat XXH3-64, u32 flat dwords, u32 flat stored, u32 ib dwords, u32 shaders, u32 why bytes, [flat], ib, shaders x u64, why |
| 8 | SHADOWSTATE | u64 seq, u32 acb, u32 orig dwords, u64 orig va, text lines `cx\|sh\|uc 0x<offset> 0x<value>` |
| 9 | SPIRV | u64 module id, u64 guest hash, char[8] stage, u32 words, words |
| 10 | VKBIND | u64 seq, u64 guest hash, u64 guest base, u64 module id, char[8] stage, u32 code dwords, u32 skipped, u32 frame, u32 reason bytes, reason |
| 11 | NOTE | u64 seq, u64 time_ns, text |
| 12 | WALKSTATE | u64 seq, u32 set (0 DCB, 1 ACB, 2 AGR), u32 count, u64 index_base, u32 index_size, u32 index_type, u64 draw_base, u64 dispatch_base, count x (u32 space 0 cx / 1 sh / 2 uc, u32 offset, u32 value) |
| 13 | END | JSON: why, seconds, submits, translated, refused, page counts, truncated, frames |

Special page ids in a MEMMAP: `(0, 0)` all zero (no PAGE chunk), `(~0, ~0)` unreadable when read
(not mapped), `(~0, ~0 - 1)` dropped past `KYTY_CAPTURE_MAX_MB`.

TRANSLATED status: 0 native (the IB ran), 1 refused at an untranslatable packet, 2 refused by the packet
check, 3 refused by the check of a chunk's resume. Statuses 1 to 3 mean Kyty's Vulkan path ran the buffer.
`orig va`/`orig dwords` equal a SUBMIT's `va`/`dwords` for a whole buffer; a chunk of a streamed DCB has
`chunk source va`, the guest address of its first stretch.

MEMMAP reasons: 0 full, 1 command, 2 register table, 3 shader, 4 user-data table, 5 buffer (V#), 6 image (T#),
7 index, 8 indirect arguments, 9 DMA/COPY source, 10 label, 11 color target, 12 depth target, 13 metadata
(HTILE/DCC/CMASK/FMASK), 14 present, 15 end-of-capture target, 16 extended user data, 17 Vulkan shader,
18 LOAD_*_REG source.

Register offsets are dword offsets within their space (context from 0xA000, SH from 0x2C00, uconfig from
0xC000 in AMD's absolute numbering), as in `src/graphics/guest_gpu/pm4.h`.
