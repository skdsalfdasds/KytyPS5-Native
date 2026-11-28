#!/usr/bin/env python3
# kcap.py: reads KytyPS5-Native frame captures (.kcap, src/graphics/native_gpu/frameCapture.h) the way
# RenderDoc or PIX shows a frame: the title's command buffers as events (draws, dispatches, its own debug
# markers), the full GPU state at each event, the shaders with the descriptors they really load, the memory
# behind them as it was when the buffer was submitted, what the native path made of each buffer, and the
# presented frames.
#
#   kcap.py info    CAP                      summary: submissions, frames, memory, refusals
#   kcap.py events  CAP [--frame N] [--all]  event list (draws/dispatches under the title's markers)
#   kcap.py state   CAP EVENT                every register, shader, descriptor, target of one event
#   kcap.py packets CAP SUBMIT [--raw]       PM4 listing of one submission (flat, or as submitted)
#   kcap.py mem     CAP VA SIZE [-o F] [--at EVENT|--seq N]   guest memory as of an event
#   kcap.py export  CAP DIR [--states] [--resources]          everything to files (JSON, .bin, PNG, SPIR-V)
#   kcap.py verify  CAP                      checks the file and reports coverage holes
#
# Pure Python 3.8+, no packages. The file is indexed, not loaded: page data stays on disk, so multi-GB
# captures open with little RAM. llvm-objdump/llvm-objcopy (LLVM >= 15) on PATH adds gfx1013 disassembly;
# spirv-dis adds SPIR-V text. FORMAT.md describes the file.

import argparse
import bisect
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

PAGE = 4096
ZERO = (0, 0)
UNREADABLE = (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF)
TRUNCATED = (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFE)

CH_INFO, CH_PAGE, CH_MEMMAP, CH_SUBMIT, CH_FLIP, CH_PRESENT, CH_TRANSLATED, CH_SHADOW, CH_SPIRV, CH_VKBIND, \
    CH_NOTE, CH_WALKSTATE, CH_END = range(1, 14)

REASONS = ["full", "command", "reg-table", "shader", "user-table", "buffer", "image", "index", "indirect-args",
           "dma-src", "label", "color-target", "depth-target", "meta", "present", "end-target", "user-ext",
           "vk-shader", "load-reg"]
KINDS = ["dcb", "acb", "agr"]
STATUS = ["native", "refused: untranslatable packet", "refused: packet check", "refused: resume check"]

OPS = {
    0x10: "NOP", 0x11: "SET_BASE", 0x12: "CLEAR_STATE", 0x13: "INDEX_BUFFER_SIZE", 0x15: "DISPATCH_DIRECT",
    0x16: "DISPATCH_INDIRECT", 0x1E: "ATOMIC_MEM", 0x20: "SET_PREDICATION", 0x22: "COND_EXEC", 0x24: "DRAW_INDIRECT",
    0x25: "DRAW_INDEX_INDIRECT", 0x26: "INDEX_BASE", 0x27: "DRAW_INDEX_2", 0x28: "CONTEXT_CONTROL", 0x2A: "INDEX_TYPE",
    0x2C: "DRAW_INDIRECT_MULTI", 0x2D: "DRAW_INDEX_AUTO", 0x2F: "NUM_INSTANCES", 0x35: "DRAW_INDEX_OFFSET_2",
    0x37: "WRITE_DATA", 0x38: "DRAW_INDEX_INDIRECT_MULTI", 0x39: "MEM_SEMAPHORE", 0x3A: "DRAW_INDEX_MULTI_INST",
    0x3C: "WAIT_REG_MEM", 0x3D: "COND_INDIRECT_BUFFER", 0x3F: "INDIRECT_BUFFER", 0x40: "COPY_DATA", 0x41: "CP_DMA",
    0x42: "PFP_SYNC_ME", 0x43: "SURFACE_SYNC", 0x45: "COND_WRITE", 0x46: "EVENT_WRITE", 0x49: "RELEASE_MEM",
    0x50: "DMA_DATA", 0x58: "ACQUIRE_MEM", 0x59: "REWIND", 0x5E: "LOAD_UCONFIG_REG", 0x5F: "LOAD_SH_REG",
    0x60: "LOAD_CONFIG_REG", 0x61: "LOAD_CONTEXT_REG", 0x63: "SET_SH_REG_INDIRECT", 0x64: "SET_UCONFIG_REG_INDIRECT",
    0x68: "SET_CONFIG_REG", 0x69: "SET_CONTEXT_REG", 0x76: "SET_SH_REG", 0x78: "SET_QUEUE_REG", 0x79: "SET_UCONFIG_REG",
    0x7A: "SET_UCONFIG_REG_INDEX", 0x8D: "DISPATCH_DRAW", 0x8E: "GET_LOD_STATS", 0x93: "WAIT_REG_MEM_64",
    0x9F: "SET_CONTEXT_REG_INDIRECT",
}
DRAW_OPS = {0x24, 0x25, 0x27, 0x2C, 0x2D, 0x35, 0x38, 0x3A, 0x8D}
DISPATCH_OPS = {0x15, 0x16}
PRIM_TYPES = {0: "none", 1: "points", 2: "lines", 3: "line strip", 4: "triangles", 5: "triangle fan",
              6: "triangle strip", 8: "lines adj", 9: "line strip adj", 10: "triangles adj", 11: "tri strip adj",
              0x11: "rect list", 0x12: "line loop", 0x13: "quads", 0x14: "quad strip", 0x15: "polygon"}

# Stages: SH offsets of program, RSRC1, RSRC2, user data, user-data count, extended user-data pointer.
STAGES = [("ps", 0x008, 0x00A, 0x00B, 0x00C, 32, 0x002), ("gs", 0x088, 0x08A, 0x08B, 0x08C, 32, 0x082),
          ("es", 0x0C8, 0x0CA, 0x0CB, 0x0CC, 32, 0), ("hs", 0x108, 0x10A, 0x10B, 0x10C, 32, 0x102),
          ("ls", 0x148, 0x14A, 0x14B, 0x14C, 32, 0)]
CS_STAGE = ("cs", 0x20C, 0x212, 0x213, 0x240, 16, 0)


def u64pair(lo, hi16):
    return lo | ((hi16 & 0xFFFF) << 32)


# ---------------------------------------------------------------------------------------------------------------
# Register names, from the repo's pm4.h when it is found (or --pm4h), with a fallback for the main ones.
FALLBACK_NAMES = {
    0: {0x318: "CB_COLOR0_BASE", 0x31C: "CB_COLOR0_INFO", 0x200: "DB_DEPTH_CONTROL", 0x10F: "PA_CL_VPORT_XSCALE",
        0x1E0: "CB_BLEND0_CONTROL", 0x2D5: "VGT_SHADER_STAGES_EN", 0x010: "DB_Z_INFO", 0x012: "DB_Z_READ_BASE"},
    1: {0x008: "SPI_SHADER_PGM_LO_PS", 0x088: "SPI_SHADER_PGM_LO_GS", 0x20C: "COMPUTE_PGM_LO", 0x240: "COMPUTE_USER_DATA_0"},
    2: {0x242: "VGT_PRIMITIVE_TYPE", 0x243: "VGT_INDEX_TYPE", 0x342: "SQ_THREAD_TRACE_USERDATA_2"},
}


def load_reg_names(path):
    names = {0: {}, 1: {}, 2: {}}
    if path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        cand = os.path.join(here, "..", "..", "src", "graphics", "guest_gpu", "pm4.h")
        path = cand if os.path.exists(cand) else None
    if path is None:
        return FALLBACK_NAMES
    space = 0
    rx = re.compile(r"constexpr uint32_t ([A-Z][A-Z0-9_]*)\s*=\s*(0x[0-9A-Fa-f]+|\d+);")
    started = False
    for line in open(path, encoding="utf-8", errors="replace"):
        if "Shader registers" in line:
            space = 1
        elif "User config registers" in line:
            space = 2
        m = rx.search(line)
        if not m:
            continue
        name, val = m.group(1), int(m.group(2), 0)
        if name == "DB_RENDER_CONTROL":
            started = True
        if not started or name.endswith(("_SHIFT", "_MASK", "_NUM")) or name.startswith(("IT_", "R_", "USERDATA_TAG",
                                                                                         "FLIP_", "WAIT_FLIP")):
            continue
        names[space].setdefault(val, name)
    for s in names:
        for k, v in FALLBACK_NAMES[s].items():
            names[s].setdefault(k, v)
    return names


REG_NAMES = None


def reg_name(space, off):
    n = REG_NAMES[space].get(off)
    if n:
        return n
    # Ranges pm4.h gives as first/last only.
    if space == 0:
        if 0x318 <= off < 0x318 + 15 * 8:
            c, k = divmod(off - 0x318, 15)
            return "CB_COLOR%d_%s" % (c, ["BASE", "?", "?", "VIEW", "INFO", "ATTRIB", "DCC_CONTROL", "CMASK", "?",
                                          "FMASK", "?", "CLEAR_WORD0", "CLEAR_WORD1", "DCC_BASE", "?"][k])
        if 0x1E0 <= off < 0x1E8:
            return "CB_BLEND%d_CONTROL" % (off - 0x1E0)
        if 0x10F <= off < 0x10F + 6 * 16:
            v, k = divmod(off - 0x10F, 6)
            return "PA_CL_VPORT_%s_%d" % (["XSCALE", "XOFFSET", "YSCALE", "YOFFSET", "ZSCALE", "ZOFFSET"][k], v)
        if 0x191 <= off <= 0x1B0:
            return "SPI_PS_INPUT_CNTL_%d" % (off - 0x191)
    if space == 1:
        for st in STAGES + [CS_STAGE]:
            if st[4] <= off < st[4] + st[5]:
                return "%s_USER_DATA_%d" % ("COMPUTE" if st[0] == "cs" else "SPI_SHADER_" + st[0].upper(), off - st[4])
    return "%s_0x%03x" % (["CX", "SH", "UC"][space], off)


# ---------------------------------------------------------------------------------------------------------------
class Capture:
    """The capture file, indexed. Page contents are read from disk on demand."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        head = self.f.read(32)
        if head[:4] != b"KCAP":
            raise SystemExit("%s: not a kcap file" % path)
        self.version, hsize, self.page_size, self.start_ns = struct.unpack_from("<IIIQ", head, 4)
        self.f.seek(hsize)
        self.info, self.end = {}, None
        self.pages = {}          # hash -> file offset of its 4 KiB
        self.memmaps = []        # (seq, base, count, reason, req_va, req_size, hashes_offset)
        self.submits, self.flips, self.presents, self.translated = [], [], [], []
        self.shadows, self.spirv, self.vkbinds, self.notes, self.walkstate = [], {}, [], [], {}
        self.truncated_file = False
        self._index()
        self._page_index = None

    def _index(self):
        f = self.f
        size = os.fstat(f.fileno()).st_size
        while True:
            pos = f.tell()
            h = f.read(16)
            if len(h) < 16:
                break
            typ, _, n = struct.unpack("<IIQ", h)
            body_at = pos + 16
            if body_at + n > size:
                self.truncated_file = True
                break
            if typ == CH_PAGE:
                h0, h1 = struct.unpack("<QQ", f.read(16))
                self.pages[(h0, h1)] = body_at + 16
                f.seek(body_at + n)
                continue
            if typ == CH_MEMMAP:
                seq, base, req_va, req_size, count, reason = struct.unpack("<QQQQII", f.read(40))
                self.memmaps.append((seq, base, count, reason, req_va, req_size, body_at + 40))
                f.seek(body_at + n)
                continue
            b = f.read(n)
            if typ == CH_INFO:
                self.info = json.loads(b.decode("utf-8", "replace") or "{}")
            elif typ == CH_END:
                self.end = json.loads(b.decode("utf-8", "replace") or "{}")
            elif typ == CH_SUBMIT:
                self.submits.append(self._submit(b))
            elif typ == CH_FLIP:
                seq, t, frame, handle, index, mode, arg, eop, ctx = struct.unpack_from("<QQIiiiqII", b)
                self.flips.append(dict(seq=seq, time_ns=t, frame=frame, handle=handle, index=index, flip_mode=mode,
                                       flip_arg=arg, eop=bool(eop), ctx=ctx))
            elif typ == CH_PRESENT:
                v = struct.unpack_from("<QQQQIIIIIII", b)
                self.presents.append(dict(zip(("seq", "time_ns", "address", "size", "width", "height", "bpp",
                                               "pixel_format", "tile_mode", "flip_ctx", "frame"), v)))
            elif typ == CH_TRANSLATED:
                self.translated.append(self._translated(b))
            elif typ == CH_SHADOW:
                seq, acb, orig_dw, orig_va = struct.unpack_from("<QIIQ", b)
                self.shadows.append(dict(seq=seq, acb=bool(acb), orig_dw=orig_dw, orig_va=orig_va,
                                         text=b[24:].decode("ascii", "replace")))
            elif typ == CH_SPIRV:
                mid, gh = struct.unpack_from("<QQ", b)
                stage = b[16:24].split(b"\0")[0].decode()
                (words,) = struct.unpack_from("<I", b, 24)
                self.spirv[mid] = dict(id=mid, guest_hash=gh, stage=stage, words=b[28:28 + 4 * words])
            elif typ == CH_VKBIND:
                seq, gh, base, mid = struct.unpack_from("<QQQQ", b)
                stage = b[32:40].split(b"\0")[0].decode()
                code_dw, skipped, frame, rlen = struct.unpack_from("<IIII", b, 40)
                self.vkbinds.append(dict(seq=seq, guest_hash=gh, base=base, module=mid, stage=stage, code_dw=code_dw,
                                         skipped=bool(skipped), frame=frame, reason=b[56:56 + rlen].decode("utf-8", "replace")))
            elif typ == CH_NOTE:
                seq, t = struct.unpack_from("<QQ", b)
                self.notes.append(dict(seq=seq, time_ns=t, text=b[16:].decode("utf-8", "replace")))
            elif typ == CH_WALKSTATE:
                seq, sset, count, ib, isz, ity, db, cb = struct.unpack_from("<QIIQIIQQ", b)
                regs = {0: {}, 1: {}, 2: {}}
                for k in range(count):
                    sp, off, val = struct.unpack_from("<III", b, 48 + 12 * k)
                    regs[sp][off] = val
                self.walkstate[sset] = dict(regs=regs, index_base=ib, index_size=isz, index_type=ity, draw_base=db,
                                            dispatch_base=cb)
            f.seek(body_at + n)
        for i, s in enumerate(self.submits):
            s["index"] = i
        self._match_native()

    @staticmethod
    def _submit(b):
        seq, t, kind, queue, va, dw, frame = struct.unpack_from("<QQIIQII", b)
        thread = b[40:56].split(b"\0")[0].decode("utf-8", "replace")
        inlined, flat_dw, npieces, why_len = struct.unpack_from("<IIII", b, 56)
        o = 72
        raw = b[o:o + 4 * dw]
        o += 4 * dw
        pieces = []
        for _ in range(npieces):
            pdw, plen, pva = struct.unpack_from("<IIQ", b, o)
            pieces.append((pdw, plen, pva))
            o += 16
        flat = b[o:o + 4 * flat_dw] if inlined else None
        o += 4 * flat_dw if inlined else 0
        why = b[o:o + why_len].decode("utf-8", "replace")
        return dict(seq=seq, time_ns=t, kind=KINDS[kind] if kind < 3 else str(kind), queue=queue, va=va, dwords=dw,
                    frame=frame, thread=thread, inlined=bool(inlined), raw=raw, flat=flat, pieces=pieces, why=why,
                    native=[], shadow=None)

    @staticmethod
    def _translated(b):
        seq, t, acb, agr, frame, orig_va, orig_dw, status, rop, rdw, src_va, fh, flat_dw, store_flat, ib_dw, nsh, wl = \
            struct.unpack_from("<QQIIQQIIIIQQIIIII", b)
        o = 92
        flat = None
        if store_flat:
            flat = b[o:o + 4 * flat_dw]
            o += 4 * flat_dw
        ib = b[o:o + 4 * ib_dw]
        o += 4 * ib_dw
        shaders = list(struct.unpack_from("<%dQ" % nsh, b, o))
        o += 8 * nsh
        return dict(seq=seq, time_ns=t, acb=bool(acb), agr=bool(agr), frame=frame, orig_va=orig_va, orig_dw=orig_dw,
                    status=status, status_text=STATUS[status] if status < 4 else str(status), refused_op=rop,
                    refused_dw=rdw, source_va=src_va, flat_hash=fh, flat_dw=flat_dw, flat=flat, ib=ib, shaders=shaders,
                    why=b[o:o + wl].decode("utf-8", "replace"))

    def _match_native(self):
        # A translation names the buffer the native path was given: the title's (orig == submit va), or a chunk of
        # it (source_va inside one of the submission's pieces).
        by_va = {}
        for s in self.submits:
            by_va.setdefault((s["va"], s["dwords"]), []).append(s)
        for t in self.translated:
            cands = by_va.get((t["orig_va"], t["orig_dw"]))
            if not cands and t["source_va"]:
                cands = [s for s in self.submits if any(p[2] <= t["source_va"] < p[2] + 4 * p[1] for p in s["pieces"])
                         or s["va"] <= t["source_va"] < s["va"] + 4 * s["dwords"]]
            if cands:
                # The latest submission of that buffer before the translation.
                best = max((s for s in cands if s["seq"] < t["seq"]), key=lambda s: s["seq"], default=cands[0])
                best["native"].append(t)
        for sh in self.shadows:
            cands = by_va.get((sh["orig_va"], sh["orig_dw"]))
            if cands:
                best = max((s for s in cands if s["seq"] < sh["seq"]), key=lambda s: s["seq"], default=None)
                if best is not None and best["shadow"] is None:
                    best["shadow"] = sh

    # ---- memory ----------------------------------------------------------------------------------------------
    def _build_page_index(self):
        # page va -> sorted [(seq, memmap index, page index)], except full-snapshot pieces, which are kept as
        # sorted intervals (a full snapshot can be millions of pages).
        self._page_index = {}
        self._full = []
        for mi, (seq, base, count, reason, _, _, _) in enumerate(self.memmaps):
            if reason == 0:
                self._full.append((base, base + count * PAGE, mi))
                continue
            for i in range(count):
                self._page_index.setdefault(base + i * PAGE, []).append((seq, mi, i))
        self._full.sort()
        self._full_bases = [x[0] for x in self._full]

    def _hash_at(self, mi, i):
        self.f.seek(self.memmaps[mi][6] + 16 * i)
        return struct.unpack("<QQ", self.f.read(16))

    def page_hash(self, page_va, seq=None):
        """The page's content id as of `seq` (None: the latest), or None when the capture never read it."""
        if self._page_index is None:
            self._build_page_index()
        best = None
        for (s, mi, i) in self._page_index.get(page_va, ()):
            if (seq is None or s <= seq) and (best is None or s >= best[0]):
                best = (s, mi, i)
        if best is None:
            k = bisect.bisect_right(self._full_bases, page_va) - 1
            if k >= 0 and self._full[k][0] <= page_va < self._full[k][1]:
                mi = self._full[k][2]
                if seq is None or self.memmaps[mi][0] <= seq:
                    best = (self.memmaps[mi][0], mi, (page_va - self._full[k][0]) // PAGE)
        if best is None:
            return None
        return self._hash_at(best[1], best[2])

    def page_bytes(self, h):
        if h == ZERO:
            return bytes(PAGE)
        off = self.pages.get(h)
        if off is None:
            return None
        self.f.seek(off)
        return self.f.read(PAGE)

    def read(self, va, size, seq=None):
        """(bytes, missing): guest memory [va, va + size) as of `seq`; missing pages read as zero."""
        out = bytearray()
        missing = 0
        a = va
        end = va + size
        while a < end:
            p = a & ~(PAGE - 1)
            n = min(end, p + PAGE) - a
            h = self.page_hash(p, seq)
            data = self.page_bytes(h) if h is not None else None
            if data is None:
                missing += 1
                out += bytes(n)
            else:
                out += data[a - p:a - p + n]
            a += n
        return bytes(out), missing

    def dwords(self, va, count, seq=None):
        data, _ = self.read(va, 4 * count, seq)
        return list(struct.unpack("<%dI" % count, data))

    def has(self, va, seq=None):
        h = self.page_hash(va & ~(PAGE - 1), seq)
        return h is not None and h not in (UNREADABLE, TRUNCATED)


# ---------------------------------------------------------------------------------------------------------------
# PM4
def packets(words):
    """(offset, header, op, body) for each type-3 packet; type-2 fillers and garbage dwords are skipped."""
    i, n = 0, len(words)
    while i < n:
        h = words[i]
        if (h >> 30) != 3:
            i += 1
            continue
        size = 1 if (h & 0x3FFFFF00) == 0x3FFF1000 else ((h >> 16) & 0x3FFF) + 2
        if i + size > n:
            yield i, h, -1, words[i + 1:]
            return
        yield i, h, (h >> 8) & 0xFF, words[i + 1:i + size]
        i += size


def words_of(b):
    return list(struct.unpack("<%dI" % (len(b) // 4), b[:len(b) // 4 * 4])) if b else []


class Regs:
    def __init__(self, src=None):
        if src is None:
            self.r = {0: {}, 1: {}, 2: {}}
            self.index_base = self.index_size = self.index_type = self.draw_base = self.dispatch_base = 0
            self.num_instances = 1
        else:
            self.r = {k: dict(v) for k, v in src.r.items()}
            for k in ("index_base", "index_size", "index_type", "draw_base", "dispatch_base", "num_instances"):
                setattr(self, k, getattr(src, k))

    def get(self, space, off, default=0):
        return self.r[space].get(off, default)

    def set(self, space, off, value):
        off &= ~0x70000000
        self.r[space][off & 0xFFFF] = value


class Walker:
    """Applies packets to a register state with the capture's memory as of a submission (tables, loads)."""

    def __init__(self, cap, seq, compute_queue):
        self.cap, self.seq, self.compute_queue = cap, seq, compute_queue

    def apply(self, r, op, h, b):
        n = len(b)
        cs = bool(h & 2) or self.compute_queue
        if op in (0x69, 0x76, 0x79, 0x7A, 0x68) and n >= 1:
            space = 0 if op == 0x69 else (1 if op == 0x76 else 2)
            base = (b[0] & 0x0FFFFFFF if op == 0x7A else b[0]) & 0xFFFF
            for k in range(1, n):
                r.set(space, base + k - 1, b[k])
        elif op in (0x9F, 0x63, 0x64) and n >= 4:
            table = (b[0] & 0xFFFFFFFC) | (b[1] << 32)
            num = b[3] & 0x3FFF
            if table and num:
                pairs = self.cap.dwords(table, 2 * num, self.seq)
                space = 0 if op == 0x9F else (1 if op == 0x63 else 2)
                for k in range(num):
                    if pairs[2 * k] != 0xFFFFFFFF:
                        r.set(space, pairs[2 * k] & 0xFFFF, pairs[2 * k + 1])
        elif op in (0x5E, 0x5F, 0x60, 0x61) and n >= 2:
            mem = (b[0] & 0xFFFFFFFC) | ((b[1] & 0xFFFF) << 32)
            space = 0 if op == 0x61 else (1 if op == 0x5F else 2)
            for k in range(2, n - 1, 2):
                off, count = b[k] & 0xFFFF, b[k + 1] & 0x3FFF
                vals = self.cap.dwords(mem + 4 * off, count, self.seq)
                for q, v in enumerate(vals):
                    r.set(space, off + q, v)
        elif op == 0x11 and n >= 3 and (b[0] & 0xF) == 1:
            base = (b[1] & 0xFFFFFFF8) | ((b[2] & 0xFFFF) << 32)
            if cs:
                r.dispatch_base = base
            else:
                r.draw_base = base
        elif op == 0x26 and n >= 2:
            r.index_base = (b[0] & 0xFFFFFFFE) | ((b[1] & 0xFFFF) << 32)
        elif op == 0x13 and n >= 1:
            r.index_size = b[0]
        elif op == 0x2A and n >= 1:
            r.index_type = b[0] & 3
        elif op == 0x2F and n >= 1:
            r.num_instances = b[0]


def submit_stream(cap, s):
    """The dwords the CP runs for a submission: the inlined stream, or the buffer with its INDIRECT_BUFFER
    targets expanded from captured memory."""
    if s["flat"] is not None:
        return words_of(s["flat"])
    out = []

    def expand(words, depth):
        for off, h, op, b in packets(words):
            if op == 0x3F and len(b) >= 3 and depth < 8:
                target = (b[0] & 0xFFFFFFFC) | ((b[1] & 0xFFFF) << 32)
                dw = b[2] & 0xFFFFF
                if target and dw and cap.has(target, s["seq"]):
                    expand(cap.dwords(target, dw, s["seq"]), depth + 1)
                    continue
            size = 1 if (h & 0x3FFFFF00) == 0x3FFF1000 else len(b) + 1
            out.extend([h] + list(b[:size - 1]))
    expand(words_of(s["raw"]), 0)
    return out


def parse_shadow_text(text):
    regs = {0: {}, 1: {}, 2: {}}
    for line in text.splitlines():
        p = line.split()
        if len(p) == 3 and p[0] in ("cx", "sh", "uc"):
            regs[("cx", "sh", "uc").index(p[0])][int(p[1], 16)] = int(p[2], 16)
    return regs


# ---------------------------------------------------------------------------------------------------------------
# Events
def decode_marker(value, more_text):
    tag = value >> 24
    kind = {0xC0: "set", 0xC1: "push", 0xC2: "pop"}.get(tag)
    return kind


class Event:
    __slots__ = ("id", "submit", "dw", "op", "name", "args", "markers", "frame", "shaders", "summary")


def build_events(cap):
    """Walks every submission in capture order with the register state carried per queue kind, and returns
    (events, start_state_by_submit). The start state of a submission is the translator's shadow when the
    native path dumped one for it, else the state carried from the walk (seeded by the preroll frame)."""
    carried = {}
    for k in range(3):
        ws = cap.walkstate.get(k)
        r = Regs()
        if ws:
            r.r = {sp: dict(v) for sp, v in ws["regs"].items()}
            r.index_base, r.index_size, r.index_type = ws["index_base"], ws["index_size"], ws["index_type"]
            r.draw_base, r.dispatch_base = ws["draw_base"], ws["dispatch_base"]
        carried[k] = r
    events, starts = [], {}
    for s in cap.submits:
        k = KINDS.index(s["kind"]) if s["kind"] in KINDS else 0
        r = carried[k]
        if s["shadow"] is not None:
            # The translator's view is the exact state the GPU started from; the walk's own registers fill in
            # whatever it does not hold.
            r = Regs(r)
            for sp, vals in parse_shadow_text(s["shadow"]["text"]).items():
                r.r[sp].update(vals)
        starts[s["index"]] = Regs(r)
        w = Walker(cap, s["seq"], s["kind"] == "acb")
        stack = []
        pending = None  # a marker whose text comes in the next WRITE_DATA
        for off, h, op, b in packets(submit_stream(cap, s)):
            if op < 0:
                break
            if op in (0x79, 0x7A) and len(b) >= 2 and (b[0] & 0xFFFF) == 0x342:
                kind = decode_marker(b[1], None)
                if kind in ("push", "set"):
                    text = struct.pack("<I", b[2]).split(b"\0")[0].decode("latin-1") if len(b) >= 3 else ""
                    pending = [kind, text]
                    if kind == "push":
                        stack.append(pending)
                elif kind == "pop" and stack:
                    stack.pop()
                    pending = None
            elif op == 0x37 and len(b) >= 4 and pending is not None and (b[1] & 0xFFFF) == 0xC343:
                pending[1] += b"".join(struct.pack("<I", x) for x in b[3:]).split(b"\0")[0].decode("latin-1")
                pending = None
            w.apply(r, op, h, b)
            if op in DRAW_OPS or op in DISPATCH_OPS:
                e = Event()
                e.id, e.submit, e.dw, e.op, e.name, e.args = len(events), s["index"], off, op, OPS.get(op), list(b)
                e.markers = [m[1] for m in stack]
                e.frame = s["frame"]
                stages = [CS_STAGE] if op in DISPATCH_OPS else STAGES
                e.shaders = {}
                for st in stages:
                    if st[1] in r.r[1]:
                        pgm = (r.get(1, st[1]) << 8) | ((r.get(1, st[1] + 1) & 0xFF) << 40)
                        if pgm:
                            e.shaders[st[0]] = pgm
                e.summary = event_summary(op, b, r)
                events.append(e)
        carried[k] = r
    return events, starts


def event_summary(op, b, r):
    if op == 0x15 and len(b) >= 3:
        return "%dx%dx%d groups" % (b[0], b[1], b[2])
    if op == 0x16:
        return "indirect @0x%x" % (r.dispatch_base + (b[0] if b else 0))
    if op == 0x27 and len(b) >= 4:
        return "%d indices x%d" % (b[3], r.num_instances)
    if op == 0x35 and len(b) >= 3:
        return "%d indices from %d x%d" % (b[2], b[1], r.num_instances)
    if op == 0x2D and len(b) >= 1:
        return "%d vertices x%d" % (b[0], r.num_instances)
    if op in (0x24, 0x25, 0x2C, 0x38):
        return "indirect @0x%x" % (r.draw_base + (b[0] if b else 0))
    return ""


def replay_to(cap, starts, ev):
    """The register state right before event `ev`'s packet runs, and the submission."""
    s = cap.submits[ev.submit]
    r = Regs(starts[s["index"]])
    w = Walker(cap, s["seq"], s["kind"] == "acb")
    for off, h, op, b in packets(submit_stream(cap, s)):
        if off >= ev.dw or op < 0:
            break
        w.apply(r, op, h, b)
    return r, s


# ---------------------------------------------------------------------------------------------------------------
# Shaders: instruction lengths (shaderPatcher.cpp InstructionDwords) and the scalar loads that fetch descriptors.
def _vop_extra(src0):
    return 1 if src0 in (0xFF, 0xFA, 0xE9, 0xEA, 0xF9) else 0


def _vop3_lit(w1):
    return 1 if (w1 & 0x1FF) == 0xFF or ((w1 >> 9) & 0x1FF) == 0xFF or ((w1 >> 18) & 0x1FF) == 0xFF else 0


def inst_dwords(code, i):
    w = code[i]
    if (w >> 31) == 0:
        enc7, src0 = w >> 25, w & 0x1FF
        if enc7 in (0x3F, 0x3E):
            n = 1 + _vop_extra(src0)
        else:
            n = 1 + (1 if enc7 in (0x20, 0x21, 0x2C, 0x2D, 0x37, 0x38) else _vop_extra(src0))
    elif (w >> 30) == 2:
        enc9 = w >> 23
        if enc9 == 0x17D:
            n = 1 + (1 if (w & 0xFF) == 0xFF else 0)
        elif enc9 == 0x17E:
            n = 1 + (1 if (w & 0xFF) == 0xFF or ((w >> 8) & 0xFF) == 0xFF else 0)
        elif enc9 == 0x17F:
            n = 1
        elif (w >> 28) == 0xB:
            n = 1 + (1 if ((w >> 23) & 0x1F) == 0x15 else 0)
        else:
            n = 1 + (1 if (w & 0xFF) == 0xFF or ((w >> 8) & 0xFF) == 0xFF else 0)
    else:
        e = w >> 26
        if e == 0x32:
            n = 1
        elif e == 0x35:
            n = 2 + _vop3_lit(code[i + 1]) if i + 1 < len(code) else 0
        elif e == 0x33:
            n = 2 + _vop3_lit(code[i + 1]) if (w >> 23) == 0x198 and i + 1 < len(code) else 0
        elif e in (0x36, 0x37, 0x38, 0x3A, 0x3D, 0x3E):
            n = 2
        elif e == 0x3C:
            n = 2 + ((w >> 1) & 3)
        else:
            n = 0
    return n if i + n <= len(code) else 0


def shader_length(code):
    """Dwords up to and including s_endpgm (0xbf810000), or None when the sweep fails."""
    i = 0
    while i < len(code):
        if code[i] == 0xBF810000:
            return i + 1
        n = inst_dwords(code, i)
        if n == 0:
            return None
        i += n
    return None


SMEM_LOADS = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16}          # s_load_dword[xN]
SMEM_BUFFER_LOADS = {8: 1, 9: 2, 10: 4, 11: 8, 12: 16}  # s_buffer_load_dword[xN]


def resolve_descriptors(cap, seq, code, n_dw, user_sgprs):
    """Follows the shader's scalar loads from its user SGPRs: which tables it reads, at which offsets, and what it
    loads (V# x4, T# x8, pointers x2). One level of nesting: an SGPR pair loaded with s_load_dwordx2 becomes a known
    pointer. Linear sweep, no control flow: an approximation that holds for the descriptor-fetch prologue."""
    known = {}  # sgpr -> value, for user SGPRs and what loads put there
    for k, v in enumerate(user_sgprs):
        known[k] = v
    loads = []
    i = 0
    while i < n_dw:
        w = code[i]
        n = inst_dwords(code, i)
        if n == 0:
            break
        if (w >> 26) == 0x3D and n == 2:
            op = (w >> 18) & 0xFF
            sdata = (w >> 6) & 0x7F
            sbase = (w & 0x3F) * 2
            w1 = code[i + 1]
            imm = w1 & 0x1FFFFF
            if imm & 0x100000:
                imm -= 0x200000
            soffset = (w1 >> 25) & 0x7F
            count = SMEM_LOADS.get(op) or SMEM_BUFFER_LOADS.get(op)
            if count and soffset == 0x7D and sbase in known and sbase + 1 in known:
                if op in SMEM_LOADS:
                    base = u64pair(known[sbase], known[sbase + 1])
                else:  # s_buffer_load: sbase holds a V#
                    base = u64pair(known[sbase], known[sbase + 1])
                addr = base + imm
                vals = cap.dwords(addr, count, seq) if cap.has(addr, seq) else None
                loads.append(dict(at_dw=i, op=("s_load" if op in SMEM_LOADS else "s_buffer_load") +
                                  ("_dword" if count == 1 else "_dwordx%d" % count),
                                  sgpr_base=sbase, sdata=sdata, offset=imm, address=addr, values=vals))
                if vals is not None:
                    for q, v in enumerate(vals):
                        known[sdata + q] = v
                else:
                    for q in range(count):
                        known.pop(sdata + q, None)
            elif count:
                for q in range(count):
                    known.pop(sdata + q, None)
        i += n
    return loads


def decode_vsharp(d):
    base = u64pair(d[0], d[1])
    stride = (d[1] >> 16) & 0x3FFF
    return dict(kind="V#", base=hex(base), stride=stride, num_records=d[2],
                dst_sel="".join("0001xyzw"[(d[3] >> (3 * c)) & 7] for c in range(4)), format=(d[3] >> 12) & 0x7F,
                index_stride=(d[3] >> 21) & 3, add_tid=bool(d[3] & (1 << 23)), oob_select=(d[3] >> 28) & 3,
                type=(d[3] >> 30) & 3, bytes=stride * d[2] if stride else d[2])


def decode_tsharp(d):
    base = ((d[0] | ((d[1] & 0xFF) << 32)) << 8)
    width = ((d[1] >> 30) | ((d[2] & 0x3FFF) << 2)) + 1
    height = ((d[2] >> 14) & 0xFFFF) + 1
    t = dict(kind="T#", base=hex(base), format=(d[1] >> 20) & 0x1FF, width=width, height=height,
             min_lod=(d[1] >> 8) & 0xFFF, dst_sel="".join("0001xyzw"[(d[3] >> (3 * c)) & 7] for c in range(4)),
             base_level=(d[3] >> 12) & 0xF, last_level=(d[3] >> 16) & 0xF, swizzle_mode=(d[3] >> 20) & 0x1F,
             type=(d[3] >> 28) & 0xF, depth=(d[4] & 0x1FFF) + 1 if len(d) > 4 else None, words=[hex(x) for x in d])
    if len(d) >= 8:
        t["base_array"] = (d[4] >> 16) & 0x1FFF
        t["meta_address"] = hex(((d[7] << 8) | (d[6] >> 24)) << 8)
    return t


def decode_ssharp(d):
    return dict(kind="S#", clamp_x=d[0] & 7, clamp_y=(d[0] >> 3) & 7, clamp_z=(d[0] >> 6) & 7,
                max_aniso=(d[0] >> 9) & 7, depth_compare=(d[0] >> 12) & 7, min_lod=d[1] & 0xFFF, max_lod=(d[1] >> 12) & 0xFFF,
                lod_bias=d[2] & 0x3FFF, xy_mag=(d[2] >> 20) & 3, xy_min=(d[2] >> 22) & 3, z_filter=(d[2] >> 24) & 3,
                mip_filter=(d[2] >> 26) & 3, border_color_type=(d[3] >> 30) & 3, words=[hex(x) for x in d])


def stage_info(cap, seq, r, st):
    name, pgm_lo, rsrc1_off, rsrc2_off, ud, ud_n, ext_lo = st
    pgm = (r.get(1, pgm_lo) << 8) | ((r.get(1, pgm_lo + 1) & 0xFF) << 40)
    rsrc1, rsrc2 = r.get(1, rsrc1_off), r.get(1, rsrc2_off)
    user_count = ((rsrc2 >> 1) & 0x1F) | (((rsrc2 >> 27) & 1) << 5 if name != "cs" else 0)
    user = [r.get(1, ud + k) for k in range(ud_n)]
    info = dict(stage=name, address=hex(pgm), rsrc1=hex(rsrc1), rsrc2=hex(rsrc2),
                vgprs=((rsrc1 & 0x3F) + 1) * (4 if name == "cs" else 4), sgprs=(((rsrc1 >> 6) & 0xF) + 1) * 8,
                user_sgpr_count=user_count, user_data=[hex(x) for x in user[:max(user_count, 1)]],
                captured=cap.has(pgm, seq) if pgm else False)
    if ext_lo:
        ext = u64pair(r.get(1, ext_lo), r.get(1, ext_lo + 1))
        if ext:
            info["user_data_ext"] = hex(ext)
    if pgm and cap.has(pgm, seq):
        code = cap.dwords(pgm, 16384, seq)
        n = shader_length(code)
        info["length_dw"] = n
        loads = resolve_descriptors(cap, seq, code, n or 4096, user[:user_count] if user_count else user)
        for ld in loads:
            v = ld["values"]
            if v is None:
                ld["decoded"] = "not captured"
            elif len(v) == 4:
                ld["decoded"] = [decode_vsharp(v), decode_ssharp(v)]
            elif len(v) == 8:
                ld["decoded"] = decode_tsharp(v)
            elif len(v) == 2:
                ld["decoded"] = dict(kind="pointer", value=hex(u64pair(v[0], v[1])))
            ld["address"] = hex(ld["address"])
            ld["values"] = [hex(x) for x in v] if v else None
        info["scalar_loads"] = loads
    return info


def color_targets(r):
    out = []
    for c in range(8):
        info = r.get(0, 0x31C + 15 * c)
        fmt = (info >> 2) & 0x1F
        if fmt == 0:
            continue
        a2, a3 = r.get(0, 0x3B0 + c), r.get(0, 0x3B8 + c)
        out.append(dict(slot=c, base=hex((r.get(0, 0x318 + 15 * c) << 8) | ((r.get(0, 0x390 + c) & 0xFF) << 40)),
                        info=hex(info), format=fmt, number_type=(info >> 8) & 7, comp_swap=(info >> 11) & 3,
                        dcc=bool(info & (1 << 28)), attrib=hex(r.get(0, 0x31D + 15 * c)), view=hex(r.get(0, 0x31B + 15 * c)),
                        width=((a2 >> 14) & 0x3FFF) + 1, height=(a2 & 0x3FFF) + 1, max_mip=(a2 >> 28) & 0xF,
                        attrib3=hex(a3), swizzle_mode=(a3 >> 14) & 0x1F if a3 else None,
                        dcc_base=hex((r.get(0, 0x325 + 15 * c) << 8) | ((r.get(0, 0x3A8 + c) & 0xFF) << 40)),
                        blend=hex(r.get(0, 0x1E0 + c)), clear=[hex(r.get(0, 0x323 + 15 * c)), hex(r.get(0, 0x324 + 15 * c))]))
    return out


def as_float(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def full_state(cap, starts, ev):
    r, s = replay_to(cap, starts, ev)
    seq = s["seq"]
    st = dict(event=ev.id, op=ev.name, args=[hex(x) for x in ev.args], summary=ev.summary, markers=ev.markers,
              submit=dict(index=s["index"], kind=s["kind"], queue=s["queue"], va=hex(s["va"]), dwords=s["dwords"],
                          frame=s["frame"], thread=s["thread"], packet_dw=ev.dw,
                          state_from="translator shadow" if s["shadow"] else "walk (preroll + earlier buffers)"),
              native=[dict(status=t["status_text"], refused_op=OPS.get(t["refused_op"], hex(t["refused_op"])) if t["status"] else None,
                           refused_dw=t["refused_dw"] if t["status"] else None, ib_dwords=len(t["ib"]) // 4,
                           chunk_of=hex(t["source_va"]) if t["source_va"] else None) for t in s["native"]])
    stages = [CS_STAGE] if ev.op in DISPATCH_OPS else STAGES
    st["shaders"] = []
    for x in stages:
        pgm = (r.get(1, x[1]) << 8) | ((r.get(1, x[1] + 1) & 0xFF) << 40)
        if not pgm:
            continue
        info = stage_info(cap, seq, r, x)
        info["vulkan"] = [dict(module=hex(b["module"]), stage=b["stage"], skipped=b["skipped"], reason=b["reason"],
                               spirv_words=len(cap.spirv[b["module"]]["words"]) // 4 if b["module"] in cap.spirv else None)
                          for b in cap.vkbinds if b["base"] == pgm]
        st["shaders"].append(info)
    if ev.op in DRAW_OPS:
        prim = r.get(2, 0x242)
        st["draw"] = dict(primitive=PRIM_TYPES.get(prim & 0x3F, hex(prim)), index_type=["16", "32", "8", "?"][
            (r.get(2, 0x243) if 0x243 in r.r[2] else r.index_type) & 3], index_base=hex(r.index_base),
                          index_buffer_size=r.index_size, instances=r.num_instances, draw_base=hex(r.draw_base),
                          shader_stages_en=hex(r.get(0, 0x2D5)))
        st["color_targets"] = color_targets(r)
        zinfo = r.get(0, 0x010)
        st["depth"] = dict(z_info=hex(zinfo), z_format=zinfo & 3, stencil_info=hex(r.get(0, 0x011)),
                           z_read=hex((r.get(0, 0x012) << 8) | ((r.get(0, 0x01A) & 0xFF) << 40)),
                           z_write=hex((r.get(0, 0x014) << 8) | ((r.get(0, 0x01C) & 0xFF) << 40)),
                           htile=hex((r.get(0, 0x005) << 8) | ((r.get(0, 0x01E) & 0xFF) << 40)),
                           size_xy=hex(r.get(0, 0x007)), depth_control=hex(r.get(0, 0x200)),
                           depth_clear=as_float(r.get(0, 0x00B)), stencil_control=hex(r.get(0, 0x10B)))
        st["viewports"] = []
        for v in range(16):
            vals = [r.get(0, 0x10F + 6 * v + k, None) for k in range(6)]
            if any(x is not None for x in vals):
                st["viewports"].append(dict(index=v, **{k: as_float(x or 0) for k, x in
                                                        zip(("xscale", "xoffset", "yscale", "yoffset", "zscale", "zoffset"), vals)}))
        st["raster"] = dict(su_sc_mode_cntl=hex(r.get(0, 0x205)), cl_clip_cntl=hex(r.get(0, 0x204)),
                            cl_vte_cntl=hex(r.get(0, 0x206)), cb_color_control=hex(r.get(0, 0x202)),
                            cb_target_mask=hex(r.get(0, 0x08E)), cb_shader_mask=hex(r.get(0, 0x08F)),
                            sc_mode_cntl_0=hex(r.get(0, 0x292)), aa_config=hex(r.get(0, 0x2F8)),
                            spi_ps_input_ena=hex(r.get(0, 0x1B3)), spi_shader_col_format=hex(r.get(0, 0x1C5)),
                            spi_shader_z_format=hex(r.get(0, 0x1C4)))
    else:
        st["dispatch"] = dict(threads=[r.get(1, 0x207), r.get(1, 0x208), r.get(1, 0x209)],
                              start=[r.get(1, 0x204), r.get(1, 0x205), r.get(1, 0x206)], dispatch_base=hex(r.dispatch_base))
    st["registers"] = {["context", "sh", "uconfig"][sp]: {reg_name(sp, off): hex(v) for off, v in sorted(r.r[sp].items())}
                       for sp in range(3)}
    return st


# ---------------------------------------------------------------------------------------------------------------
# Output helpers
def write_png(path, width, height, rgb_rows):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(row) for row in rgb_rows)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# SW_64KB_R_X, 32 bpp (tools/bc250-frame-diff): in-block offset = X term ^ Y term.
RT_X = [((x << 2) & 0x00C) ^ ((x << 5) & 0x380) ^ ((x << 4) & 0x400) ^ ((x << 6) & 0x800) ^ ((x << 9) & 0xA000) for x in range(128)]
RT_Y = [((y << 4) & 0x070) ^ ((y << 5) & 0xF00) ^ ((y << 9) & 0x1000) ^ ((y << 8) & 0x4000) for y in range(128)]


def present_png(data, p, path, order="bgra"):
    w, h, bpp, tile = p["width"], p["height"], p["bpp"], p["tile_mode"]
    if bpp != 4 or tile not in (0x00, 0x1B):
        return "unsupported surface (bpp %d, tile 0x%x): raw only" % (bpp, tile)
    bpr = (w + 127) // 128
    rows = []
    for y in range(h):
        row = bytearray(3 * w)
        for x in range(w):
            o = (y * w + x) * 4 if tile == 0 else ((y >> 7) * bpr + (x >> 7)) * 65536 + (RT_X[x & 127] ^ RT_Y[y & 127])
            px = data[o:o + 4]
            if len(px) < 4:
                continue
            if order == "rgb10":
                v = struct.unpack("<I", px)[0]
                c = ((v >> 20) & 0x3FF, (v >> 10) & 0x3FF, v & 0x3FF)
                row[3 * x:3 * x + 3] = bytes(k >> 2 for k in c)
            elif order == "rgba":
                row[3 * x:3 * x + 3] = px[0:3]
            else:
                row[3 * x:3 * x + 3] = bytes((px[2], px[1], px[0]))
        rows.append(row)
    write_png(path, w, h, rows)
    return None


def disassemble(code_bytes, out_path):
    """gfx1013 disassembly through LLVM when it is installed; None otherwise."""
    objcopy, objdump = shutil.which("llvm-objcopy"), shutil.which("llvm-objdump")
    if not objcopy or not objdump:
        return None
    with tempfile.TemporaryDirectory() as d:
        b, e = os.path.join(d, "s.bin"), os.path.join(d, "s.elf")
        open(b, "wb").write(code_bytes)
        if subprocess.run([objcopy, "-I", "binary", "-O", "elf64-amdgpu", "--rename-section=.data=.text,code", b, e],
                          capture_output=True).returncode != 0:
            return None
        res = subprocess.run([objdump, "-d", "--mcpu=gfx1013", e], capture_output=True, text=True)
        if res.returncode != 0:
            return None
        open(out_path, "w").write(res.stdout)
        return out_path


# ---------------------------------------------------------------------------------------------------------------
# Commands
def cmd_info(cap, args):
    i = cap.info
    print("%s: kcap v%d, %s mode, %s frame(s) from flip request %s" % (cap.path, cap.version, i.get("mode"), i.get("frames"),
                                                                      i.get("flip_request")))
    print("  emulator: %s" % i.get("cmdline", "?"))
    print("  env: %s" % i.get("env", ""))
    kinds = {}
    for s in cap.submits:
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
    print("  submissions: %d (%s), flips %d, presents %d" % (len(cap.submits), ", ".join("%s %d" % kv for kv in kinds.items()),
                                                             len(cap.flips), len(cap.presents)))
    nat = sum(1 for t in cap.translated if t["status"] == 0)
    ref = [t for t in cap.translated if t["status"] != 0]
    print("  native path: %d translated, %d refused (to Vulkan)" % (nat, len(ref)))
    for t in ref[:20]:
        print("    %s buffer 0x%x: %s, op %s at dw %d" % ("acb" if t["acb"] else "dcb", t["orig_va"], t["status_text"],
                                                       OPS.get(t["refused_op"], hex(t["refused_op"])), t["refused_dw"]))
    unmatched = sum(1 for s in cap.submits if not s["native"])
    if cap.translated:
        print("  submissions without a native record: %d (Vulkan-only mode, or translated after the capture closed)" % unmatched)
    print("  Vulkan path: %d SPIR-V modules, %d binds, %d skipped dispatches" % (
        len(cap.spirv), sum(1 for b in cap.vkbinds if not b["skipped"]), sum(1 for b in cap.vkbinds if b["skipped"])))
    reasons = {}
    for m in cap.memmaps:
        reasons[REASONS[m[3]] if m[3] < len(REASONS) else m[3]] = reasons.get(REASONS[m[3]] if m[3] < len(REASONS) else m[3], 0) + m[2]
    print("  memory: %d unique pages (%.1f MiB stored), %d ranges; pages by reason: %s" % (
        len(cap.pages), len(cap.pages) * PAGE / 2 ** 20, len(cap.memmaps), ", ".join("%s %d" % kv for kv in sorted(reasons.items()))))
    if cap.end:
        print("  end: %s" % json.dumps(cap.end))
    else:
        print("  NO END RECORD: the capture did not finish (the emulator stopped or the file is cut)")
    if cap.truncated_file:
        print("  FILE CUT SHORT: the last chunk is incomplete")
    for n in cap.notes:
        print("  note: %s" % n["text"])


def cmd_events(cap, args):
    events, _ = build_events(cap)
    last_sub, last_markers = None, None
    for e in events:
        if args.frame is not None and e.frame != args.frame:
            continue
        s = cap.submits[e.submit]
        if e.submit != last_sub:
            nat = ", ".join(t["status_text"] for t in s["native"]) or "no native record"
            print("submit %d: %s queue 0x%x @0x%x %d dw, frame %d, thread %s [%s]" % (
                s["index"], s["kind"], s["queue"], s["va"], s["dwords"], s["frame"], s["thread"], nat))
            last_sub, last_markers = e.submit, None
        if e.markers != last_markers:
            print("  " + " / ".join(e.markers) if e.markers else "  (no marker)")
            last_markers = e.markers
        sh = " ".join("%s=0x%x" % kv for kv in e.shaders.items())
        print("    #%-6d %-24s %-28s %s" % (e.id, e.name, e.summary, sh))
    print("%d events" % len(events))


def cmd_state(cap, args):
    events, starts = build_events(cap)
    if not 0 <= args.event < len(events):
        raise SystemExit("event %d: there are %d" % (args.event, len(events)))
    print(json.dumps(full_state(cap, starts, events[args.event]), indent=1))


def cmd_packets(cap, args):
    s = cap.submits[args.submit]
    words = words_of(s["raw"]) if args.raw else submit_stream(cap, s)
    print("submit %d (%s, %d dw as submitted, %d dw %s)" % (s["index"], s["kind"], s["dwords"], len(words),
                                                           "as submitted" if args.raw else "as the CP runs it"))
    for off, h, op, b in packets(words):
        name = OPS.get(op, "op_0x%02x" % op)
        extra = ""
        if op in (0x69, 0x76, 0x79, 0x7A) and b:
            sp = 0 if op == 0x69 else (1 if op == 0x76 else 2)
            base = b[0] & 0xFFFF
            extra = " ".join("%s=0x%x" % (reg_name(sp, base + k - 1), b[k]) for k in range(1, len(b)))
        else:
            extra = " ".join("0x%x" % x for x in b[:8]) + (" ..." if len(b) > 8 else "")
        print("%7d: %-26s %s" % (off, name, extra))


def parse_int(x):
    return int(x, 0)


def cmd_mem(cap, args):
    seq = args.seq
    if args.at is not None:
        events, _ = build_events(cap)
        seq = cap.submits[events[args.at].submit]["seq"]
    data, missing = cap.read(args.va, args.size, seq)
    if args.o:
        open(args.o, "wb").write(data)
        print("%d bytes to %s (%d pages not captured, zero-filled)" % (len(data), args.o, missing))
    else:
        for o in range(0, min(len(data), 4096), 16):
            print("%012x: %s" % (args.va + o, " ".join("%02x" % c for c in data[o:o + 16])))
        if missing:
            print("(%d pages not captured)" % missing)


def cmd_export(cap, args):
    out = args.dir
    os.makedirs(out, exist_ok=True)
    for d in ("submits", "shaders", "spirv", "presents", "events", "resources"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    events, starts = build_events(cap)
    json.dump(dict(info=cap.info, end=cap.end, flips=cap.flips, presents=cap.presents, notes=cap.notes),
              open(os.path.join(out, "capture.json"), "w"), indent=1)
    # Submissions: as submitted, as the CP runs them, and what ran on the GPU.
    subs = []
    for s in cap.submits:
        base = os.path.join(out, "submits", "%04d_%s" % (s["index"], s["kind"]))
        open(base + ".raw.bin", "wb").write(s["raw"])
        flat = submit_stream(cap, s)
        open(base + ".flat.bin", "wb").write(struct.pack("<%dI" % len(flat), *flat))
        for k, t in enumerate(s["native"]):
            if t["ib"]:
                open(base + ".native%d.ib.bin" % k, "wb").write(t["ib"])
        if s["shadow"]:
            open(base + ".shadow.txt", "w").write(s["shadow"]["text"])
        subs.append(dict(index=s["index"], kind=s["kind"], queue=s["queue"], va=hex(s["va"]), dwords=s["dwords"],
                         frame=s["frame"], thread=s["thread"], inlined=s["inlined"], why=s["why"],
                         pieces=[dict(dw=p[0], len=p[1], va=hex(p[2])) for p in s["pieces"]],
                         native=[dict(status=t["status_text"], refused_op=t["refused_op"], refused_dw=t["refused_dw"],
                                      ib_dw=len(t["ib"]) // 4) for t in s["native"]]))
    json.dump(subs, open(os.path.join(out, "submits.json"), "w"), indent=1)
    # Events.
    json.dump([dict(id=e.id, submit=e.submit, dw=e.dw, op=e.name, summary=e.summary, markers=e.markers, frame=e.frame,
                    shaders={k: hex(v) for k, v in e.shaders.items()}) for e in events],
              open(os.path.join(out, "events.json"), "w"), indent=1)
    # Shaders: every program address any event used, as captured at its first use.
    seen = {}
    for e in events:
        for stg, a in e.shaders.items():
            seen.setdefault(a, (stg, cap.submits[e.submit]["seq"]))
    have_llvm = None
    for a, (stg, seq) in sorted(seen.items()):
        if not cap.has(a, seq):
            continue
        code = cap.dwords(a, 16384, seq)
        n = shader_length(code) or 16384
        path = os.path.join(out, "shaders", "%s_%012x.bin" % (stg, a))
        open(path, "wb").write(struct.pack("<%dI" % n, *code[:n]))
        have_llvm = disassemble(open(path, "rb").read(), path[:-4] + ".s")
    for mid, sp in cap.spirv.items():
        p = os.path.join(out, "spirv", "%s_%016x_%016x.spv" % (sp["stage"], sp["guest_hash"], mid))
        open(p, "wb").write(sp["words"])
        dis = shutil.which("spirv-dis")
        if dis:
            subprocess.run([dis, p, "-o", p[:-4] + ".spvasm"], capture_output=True)
    json.dump(cap.vkbinds, open(os.path.join(out, "vulkan_binds.json"), "w"), indent=1)
    # Presented frames.
    for k, p in enumerate(cap.presents):
        data, missing = cap.read(p["address"], p["size"], p["seq"])
        base = os.path.join(out, "presents", "%02d_frame%d" % (k, p["frame"]))
        open(base + ".raw", "wb").write(data)
        json.dump(dict(p, missing_pages=missing), open(base + ".json", "w"), indent=1)
        err = present_png(data, p, base + ".png", args.order)
        if err:
            print("present %d: %s" % (k, err))
    # Full per-event state, and the memory every resolved descriptor points at.
    if args.states or args.resources:
        done = set()
        for e in events:
            st = full_state(cap, starts, e)
            if args.states:
                json.dump(st, open(os.path.join(out, "events", "%06d.json" % e.id), "w"), indent=1)
            if args.resources:
                seq = cap.submits[e.submit]["seq"]
                for sh in st["shaders"]:
                    for ld in sh.get("scalar_loads", []):
                        dec = ld.get("decoded")
                        cands = dec if isinstance(dec, list) else [dec]
                        for d in cands:
                            if not isinstance(d, dict) or d.get("kind") not in ("V#", "T#"):
                                continue
                            base = int(d["base"], 16)
                            size = d.get("bytes") if d["kind"] == "V#" else d["width"] * d["height"] * (d.get("depth") or 1) * 16
                            if not base or not size or size > (256 << 20) or (base, d["kind"], seq) in done:
                                continue
                            if d["kind"] == "V#" and (d["stride"] == 0 and d["num_records"] > (64 << 20)):
                                continue
                            done.add((base, d["kind"], seq))
                            data, missing = cap.read(base, size, seq)
                            if missing * PAGE >= size:
                                continue
                            name = os.path.join(out, "resources", "%s_%012x_s%d" % ("tex" if d["kind"] == "T#" else "buf", base, seq))
                            open(name + ".bin", "wb").write(data)
                            json.dump(dict(d, event=e.id, stage=sh["stage"], load=ld["op"], missing_pages=missing),
                                      open(name + ".json", "w"), indent=1)
    print("exported %d submissions, %d events, %d shaders%s, %d SPIR-V modules, %d presents to %s" % (
        len(cap.submits), len(events), len(seen), "" if have_llvm else " (no llvm-objdump: no disassembly)",
        len(cap.spirv), len(cap.presents), out))


def cmd_verify(cap, args):
    bad = 0
    unread = trunc = refs = 0
    for (seq, base, count, reason, _, _, hoff) in cap.memmaps:
        cap.f.seek(hoff)
        hs = cap.f.read(16 * count)
        for i in range(count):
            h = struct.unpack_from("<QQ", hs, 16 * i)
            refs += 1
            if h == UNREADABLE:
                unread += 1
            elif h == TRUNCATED:
                trunc += 1
            elif h != ZERO and h not in cap.pages:
                bad += 1
    print("%d page references: %d unreadable (not mapped when read), %d dropped past KYTY_CAPTURE_MAX_MB, %d dangling" % (
        refs, unread, trunc, bad))
    events, _ = build_events(cap)
    no_shader = 0
    for e in events:
        for a in e.shaders.values():
            if not cap.has(a, cap.submits[e.submit]["seq"]):
                no_shader += 1
    print("%d events; %d shader references without captured code" % (len(events), no_shader))
    if not cap.end:
        print("no END record: capture incomplete")
    if cap.truncated_file:
        print("file cut short")
    return 1 if bad or cap.truncated_file else 0


def main():
    global REG_NAMES
    ap = argparse.ArgumentParser(description=__doc__ if False else "KytyPS5-Native frame capture reader")
    ap.add_argument("--pm4h", help="pm4.h for register names (default: the repo's)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info"); p.add_argument("cap")
    p = sub.add_parser("events"); p.add_argument("cap"); p.add_argument("--frame", type=int)
    p = sub.add_parser("state"); p.add_argument("cap"); p.add_argument("event", type=int)
    p = sub.add_parser("packets"); p.add_argument("cap"); p.add_argument("submit", type=int); p.add_argument("--raw", action="store_true")
    p = sub.add_parser("mem"); p.add_argument("cap"); p.add_argument("va", type=parse_int); p.add_argument("size", type=parse_int)
    p.add_argument("-o"); p.add_argument("--at", type=int); p.add_argument("--seq", type=int)
    p = sub.add_parser("export"); p.add_argument("cap"); p.add_argument("dir")
    p.add_argument("--states", action="store_true", help="a JSON of the full state of every event")
    p.add_argument("--resources", action="store_true", help="the bytes behind every V#/T# the shaders load")
    p.add_argument("--order", default="bgra", choices=("bgra", "rgba", "rgb10"), help="channel layout of presented frames")
    p = sub.add_parser("verify"); p.add_argument("cap")
    args = ap.parse_args()
    REG_NAMES = load_reg_names(args.pm4h)
    cap = Capture(args.cap)
    rc = {"info": cmd_info, "events": cmd_events, "state": cmd_state, "packets": cmd_packets, "mem": cmd_mem,
          "export": cmd_export, "verify": cmd_verify}[args.cmd](cap, args)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
