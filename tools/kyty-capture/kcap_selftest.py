#!/usr/bin/env python3
# Self-test for kcap.py: writes a synthetic capture exactly as frameCapture.cpp lays it out (FORMAT.md) and
# checks what the reader makes of it: markers, events, register state through a PS5 register table, the shader's
# scalar loads resolved to a T# and a V#, the native path's refusal, the Vulkan module, the presented frame.
# No title data: every byte is made up here. Usage: kcap_selftest.py [WORKDIR]

import json
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kcap  # noqa: E402

PAGE = 4096


class W:
    def __init__(self):
        self.b = bytearray(b"KCAP" + struct.pack("<IIIQ", 1, 32, PAGE, 123) + bytes(8))
        self.seq = 0
        self.pages = set()

    def chunk(self, t, payload):
        self.b += struct.pack("<IIQ", t, 0, len(payload)) + payload

    def next(self):
        self.seq += 1
        return self.seq

    def mem(self, seq, va, data, reason):
        base = va & ~(PAGE - 1)
        data = bytes(va - base) + data
        data += bytes(-len(data) % PAGE)
        hashes = b""
        for i in range(0, len(data), PAGE):
            page = data[i:i + PAGE]
            if page == bytes(PAGE):
                h = (0, 0)
            else:
                h = (hash(page) & 0xFFFFFFFFFFFFFFFF, i + 7)
                if h not in self.pages:
                    self.pages.add(h)
                    self.chunk(2, struct.pack("<QQ", *h) + page)
            hashes += struct.pack("<QQ", *h)
        self.chunk(3, struct.pack("<QQQQII", seq, base, va, len(data), len(data) // PAGE, reason) + hashes)


def pkt(op, body, shader_type=False):
    return [0xC0000000 | ((len(body) - 1) << 16) | (op << 8) | (2 if shader_type else 0)] + body


def smem(op, sdata, sbase, offset):
    return [(0x3D << 26) | (op << 18) | (sdata << 6) | (sbase >> 1), (offset & 0x1FFFFF) | (0x7D << 25)]


def build(path):
    w = W()
    w.chunk(1, json.dumps(dict(tool="selftest", version=1, frames=1, mode="refs", flip_request=10)).encode())
    w.chunk(12, struct.pack("<QIIQIIQQ", w.next(), 0, 0, 0, 0, 0, 0, 0))

    ps, cs, table, tex, buf, regtab, surf = 0x200000000, 0x200001000, 0x300000000, 0x400000000, 0x500000000, 0x310000000, 0x600000000
    # PS: s_load_dwordx8 s[8:15], s[0:1], 0 (the T#); s_load_dwordx4 s[16:19], s[0:1], 0x20 (the V#); s_endpgm.
    ps_code = smem(3, 8, 0, 0) + smem(2, 16, 0, 0x20) + [0xBF810000]
    cs_code = smem(2, 4, 0, 0x20) + [0xBF810000]
    tsharp = [tex >> 8 & 0xFFFFFFFF, ((tex >> 40) & 0xFF) | (56 << 20) | ((255 & 3) << 30), (255 >> 2) | (127 << 14),
              (4 << 0) | (5 << 3) | (6 << 6) | (7 << 9) | (0 << 16) | (9 << 20) | (9 << 28), 0, 0, 0, 0]
    vsharp = [buf & 0xFFFFFFFF, (buf >> 32) | (16 << 16), 4, 0x00027FAC]
    table_words = tsharp + vsharp

    marker = 0xC1000000 | ((((4 << 13) + 0x6000) & 0x7F8000))
    dcb = []
    dcb += pkt(0x79, [0x342, marker, struct.unpack("<I", b"Main")[0]])
    dcb += pkt(0x76, [0x008, ps >> 8 & 0xFFFFFFFF, ps >> 40])
    dcb += pkt(0x76, [0x00B, 2 << 1])
    dcb += pkt(0x76, [0x00C, table & 0xFFFFFFFF, table >> 32])
    dcb += pkt(0x69, [0x318, 0x00700000])                       # CB_COLOR0_BASE
    dcb += pkt(0x69, [0x31C, 10 << 2])                           # CB_COLOR0_INFO format 10
    dcb += pkt(0x69, [0x3B0, (63 << 14) | 3])                    # ATTRIB2: 64x4
    dcb += pkt(0x9F, [regtab & 0xFFFFFFFC, regtab >> 32, 0x80000000, 1])  # PS5 register table
    dcb += pkt(0x79, [0x242, 4])                                 # triangles
    dcb += pkt(0x2D, [3, 2])                                     # DRAW_INDEX_AUTO 3
    dcb += pkt(0x79, [0x342, 0xC2000000])                        # pop
    dcb += pkt(0x76, [0x20C, cs >> 8 & 0xFFFFFFFF, cs >> 40], True)
    dcb += pkt(0x76, [0x213, 2 << 1], True)
    dcb += pkt(0x76, [0x240, table & 0xFFFFFFFF, table >> 32], True)
    dcb += pkt(0x15, [4, 2, 1, 1], True)
    dcb_va = 0x700000000

    seq = w.next()
    raw = struct.pack("<%dI" % len(dcb), *dcb)
    w.chunk(4, struct.pack("<QQIIQII", seq, 1000, 0, 0, dcb_va, len(dcb), 0) + b"GPUex".ljust(16, b"\0") +
            struct.pack("<IIII", 0, 0, 0, 0) + raw)
    w.mem(seq, dcb_va, raw, 1)
    w.mem(seq, ps, struct.pack("<%dI" % len(ps_code), *ps_code), 3)
    w.mem(seq, cs, struct.pack("<%dI" % len(cs_code), *cs_code), 3)
    w.mem(seq, table, struct.pack("<%dI" % len(table_words), *table_words), 4)
    w.mem(seq, tex, bytes(range(256)) * 16, 6)
    w.mem(seq, buf, struct.pack("<16f", *range(16)), 5)
    w.mem(seq, regtab, struct.pack("<II", 0x200, 0x77), 2)

    # The native path refused it (GET_LOD_STATS), the Vulkan path compiled its pixel shader.
    t = w.next()
    w.chunk(7, struct.pack("<QQIIQQIIIIQQIIIII", t, 2000, 0, 0, 5, dcb_va, len(dcb), 1, 0x8E, 12, 0, 0, len(dcb), 0, 0, 1, 0)
            + struct.pack("<Q", ps))
    spirv = struct.pack("<5I", 0x07230203, 0x10000, 0, 1, 0)
    w.chunk(9, struct.pack("<QQ", 0xABC, 0x1234) + b"ps".ljust(8, b"\0") + struct.pack("<I", 5) + spirv)
    w.chunk(10, struct.pack("<QQQQ", w.next(), 0x1234, ps, 0xABC) + b"ps".ljust(8, b"\0") + struct.pack("<IIII", 0, 0, 0, 0))
    w.chunk(5, struct.pack("<QQIiiiqII", w.next(), 3000, 0, 1, 0, 1, 0, 1, 0x55))
    pseq = w.next()
    pixels = b"".join(struct.pack("<BBBB", x * 4, y * 60, 200, 255) for y in range(4) for x in range(64))
    w.chunk(6, struct.pack("<QQQQIIIIIII", pseq, 4000, surf, len(pixels), 64, 4, 4, 0, 0, 0x55, 1))
    w.mem(pseq, surf, pixels, 14)
    w.chunk(13, json.dumps(dict(why="selftest", truncated=False)).encode())
    open(path, "wb").write(bytes(w.b))
    return ps, cs, tex, buf


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="kcap-selftest-")
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, "synthetic.kcap")
    ps, cs, tex, buf = build(path)
    kcap.REG_NAMES = kcap.load_reg_names(None)
    cap = kcap.Capture(path)
    assert len(cap.submits) == 1 and len(cap.translated) == 1 and len(cap.presents) == 1, "chunks"
    assert cap.submits[0]["native"] and cap.submits[0]["native"][0]["status"] == 1, "native match"
    events, starts = kcap.build_events(cap)
    assert [e.name for e in events] == ["DRAW_INDEX_AUTO", "DISPATCH_DIRECT"], [e.name for e in events]
    assert events[0].markers == ["Main"], events[0].markers
    assert events[1].markers == [], events[1].markers
    assert events[0].shaders == {"ps": ps} and events[1].shaders == {"cs": cs}, (events[0].shaders, events[1].shaders)
    st = kcap.full_state(cap, starts, events[0])
    assert st["registers"]["context"]["DB_DEPTH_CONTROL"] == "0x77", "register table"
    assert st["draw"]["primitive"] == "triangles"
    assert st["color_targets"][0]["width"] == 64 and st["color_targets"][0]["height"] == 4
    loads = st["shaders"][0]["scalar_loads"]
    assert loads[0]["decoded"]["kind"] == "T#" and loads[0]["decoded"]["base"] == hex(tex), loads[0]
    assert loads[0]["decoded"]["width"] == 256 and loads[0]["decoded"]["height"] == 128, loads[0]["decoded"]
    assert loads[1]["decoded"][0]["base"] == hex(buf) and loads[1]["decoded"][0]["stride"] == 16, loads[1]
    assert st["shaders"][0]["vulkan"][0]["module"] == "0xabc"
    assert st["native"][0]["refused_op"] == "GET_LOD_STATS"
    data, missing = cap.read(buf, 64, cap.submits[0]["seq"])
    assert missing == 0 and struct.unpack("<16f", data)[5] == 5.0
    st1 = kcap.full_state(cap, starts, events[1])
    assert st1["dispatch"] and st1["shaders"][0]["scalar_loads"][0]["decoded"][0]["base"] == hex(buf)
    # The command line, end to end.
    tool = os.path.join(HERE, "kcap.py")
    for args in (["info", path], ["events", path], ["state", path, "0"], ["packets", path, "0"], ["verify", path],
                 ["mem", path, hex(buf), "64", "--at", "0"], ["export", path, os.path.join(work, "export"), "--states", "--resources"]):
        r = subprocess.run([sys.executable, tool] + args, capture_output=True, text=True)
        assert r.returncode == 0, (args, r.stdout, r.stderr)
    out = os.path.join(work, "export")
    for f in ("events.json", "submits.json", "capture.json", "presents/00_frame1.png", "events/000000.json",
              "shaders/ps_%012x.bin" % ps, "spirv/ps_0000000000001234_0000000000000abc.spv"):
        assert os.path.exists(os.path.join(out, f)), f
    assert any(n.startswith("tex_%012x" % tex) for n in os.listdir(os.path.join(out, "resources")))
    print("kcap selftest: ok (%s)" % work)


if __name__ == "__main__":
    main()
