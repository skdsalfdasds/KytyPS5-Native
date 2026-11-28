#ifndef EMULATOR_SRC_GRAPHICS_NATIVE_GPU_FRAMECAPTURE_H_
#define EMULATOR_SRC_GRAPHICS_NATIVE_GPU_FRAMECAPTURE_H_

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>

// Frame capture (kcap): a RenderDoc/PIX-style capture of what a title gives the GPU, for offline
// inspection with tools/kyty-capture/kcap.py. Records, between two of the title's flip requests:
//
//   - every raw guest command buffer as the title submitted it (DCB, ACB, AGR DCB), before any
//     translation, with every buffer it calls or chains to (INDIRECT_BUFFER, AgcCbBranch, REWIND
//     stretches as FlattenIndirectBuffers reads them);
//   - the guest memory those buffers reach, at the time of submission: register tables
//     (SET_*_REG_INDIRECT, LOAD_*_REG), shader code (every stage's PGM_LO/HI), user-data pointers and
//     the descriptor tables behind them (V#, T#, S#, two levels deep), index buffers, indirect
//     arguments, DMA/COPY sources, labels waited on, render, depth, HTILE, DCC, CMASK and FMASK
//     surfaces; with KYTY_CAPTURE_MODE=full, every GPU-mapped guest range besides;
//   - what the native path did with each buffer: the translated IB the gfx/compute ring ran, or why it
//     refused it (the buffer then went to Kyty's Vulkan path), with the translator's register shadow
//     as it stood before the buffer;
//   - the shaders that still go through Kyty's recompiler (Vulkan path): the guest code, the SPIR-V
//     made from it and every bind of it in the window, plus dispatches the recompiler skipped;
//   - each flip (CPU timeline) and each presented surface, with the presented pixels.
//
// Memory goes to disk in 4 KiB pages deduplicated by content (XXH3-128), all-zero pages elided, through
// a writer thread with a bounded queue (KYTY_CAPTURE_QUEUE_MB, default 64): the title thread waits
// when the disk is slower. The capture's indexes are capped too (KYTY_CAPTURE_INDEX_MB, default 96): past
// it repeated pages are written again instead of remembered. RAM use does not grow with the capture.
//
// Starting a capture:
//   - Ctrl+7 in the game window: the next frame (KYTY_CAPTURE_FRAMES, default 1), in KYTY_CAPTURE_MODE;
//   - KYTY_NATIVE_GPU_CTL=1 control socket: "capture [N] [full|refs]";
//   - KYTY_CAPTURE_AT_FLIP=<n>: once, at the title's n-th flip request (=n:N for N frames).
// Switches: KYTY_CAPTURE_DIR (default ./kyty-captures), KYTY_CAPTURE_MODE=full|refs (default full),
// KYTY_CAPTURE_MAX_MB (default 32768: past it pages are no longer written, the capture says so),
// KYTY_CAPTURE_RECAPTURE_KB (default 256: a range this small is read again at each submission that
// reaches it, a larger one once per capture), KYTY_CAPTURE_IMAGE_MB (default 64: cap on one T#/V# range).
// KYTY_CAPTURE=0 turns it all off (nothing is retained, the hotkey and socket refuse).
//
// File format: tools/kyty-capture/FORMAT.md. Every hook is a single relaxed load when no capture runs.

namespace Libs::Graphics::NativeGpu::Capture {

enum class SubmitKind : uint32_t { Dcb = 0, Acb = 1, AgrDcb = 2 };

// What the native path did with a buffer (OnTranslated).
enum class NativeStatus : uint32_t {
	Native          = 0, // translated; `ib` ran on the GPU
	RefusedPacket   = 1, // an untranslatable packet: Kyty's Vulkan path ran the buffer
	RefusedValidate = 2, // the packet check refused the translated IB: Vulkan path
	RefusedResume   = 3, // the packet check refused the chunk's resume: Vulkan path
};

namespace Detail {
extern std::atomic<int> g_state; // 0 off, 1 armed, 2 preroll, 3 active, 4 draining
} // namespace Detail

// True while submissions are being recorded or registers tracked for one (preroll). Cheap.
inline bool Tracking() {
	return Detail::g_state.load(std::memory_order_relaxed) >= 2;
}
// True while anything may still be written to an open capture (active or draining).
inline bool Open() {
	return Detail::g_state.load(std::memory_order_relaxed) >= 3;
}

// KYTY_CAPTURE is not 0.
bool Available();

// Arms a capture of `frames` frames, starting at the next flip request. `full`: also every GPU-mapped
// guest range at the start. -1 keeps KYTY_CAPTURE_MODE. False when one is already armed or running.
// `out` (optional) gets a one-line reply.
bool Request(uint32_t frames, int full, char* reply = nullptr, size_t reply_size = 0);

// The title submits a command buffer (agc.cpp submit_dcb / submit_acb), on its own thread, before
// anything else sees it. `queue`: as for ShadowEnqueue.
void OnSubmit(SubmitKind kind, uint32_t queue, const uint32_t* buffer, uint32_t size_in_dwords);

// The title requests a flip (sceVideoOutSubmitFlip, sceVideoOutSubmitEopFlip): the frame boundary.
void OnFlipRequest(int handle, int index, int flip_mode, int64_t flip_arg, bool eop, uint32_t ctx);

// The presenter shows a guest surface (videoOut.cpp, next to ShadowOnFlip).
void OnPresent(uint64_t address, uint64_t size, uint32_t width, uint32_t height, uint32_t bytes_per_pixel,
               uint32_t pixel_format, uint32_t tile_mode, uint32_t flip_ctx);

// The native path, before it translates a buffer it was given as `orig` (the guest's buffer, or a chunk
// of it): `dump` writes the translator's register shadow ("cx|sh|uc <offset> <value>" lines).
void OnTranslatorState(bool acb, const uint32_t* orig, uint32_t orig_dwords, const std::function<void(std::FILE*)>& dump);

struct TranslatedInfo {
	bool                      acb        = false;
	bool                      agr        = false;
	uint64_t                  frame      = 0; // the native path's own buffer counter
	const uint32_t*           orig       = nullptr; // the buffer the native path was given
	uint32_t                  orig_dw    = 0;
	uint64_t                  source_va  = 0; // a chunk's first guest piece, else 0
	std::span<const uint32_t> flat;           // what was translated (inlined), may equal orig
	std::span<const uint32_t> ib;             // the IB that went to the GPU (empty when refused)
	NativeStatus              status     = NativeStatus::Native;
	uint32_t                  refused_op = 0;
	uint32_t                  refused_dw = 0;
	const char*               flat_why   = nullptr; // why it could not be inlined, if it could not
	std::span<const uint64_t> shader_addrs;
};
void OnTranslated(const TranslatedInfo& info);

// Kyty's shader recompiler (pipelineCache.cpp). OnSpirv: a module was compiled (any time: SPIR-V is
// retained while KYTY_CAPTURE is not 0, a few MB, so a capture has the modules compiled before it).
// OnVulkanBind: a draw or dispatch of the Vulkan path uses the module for the guest shader at `base`.
void OnSpirv(uint64_t module_id, uint64_t guest_hash, const char* stage, std::span<const uint32_t> spirv);
void OnVulkanBind(uint64_t guest_hash, uint64_t base, const char* stage, std::span<const uint32_t> guest_code,
                  uint64_t module_id);
void OnVulkanSkip(uint64_t guest_hash, uint64_t base, const char* stage, const char* reason);

// Free text into the capture (shown in the report's log).
void Note(const char* text);

} // namespace Libs::Graphics::NativeGpu::Capture

#endif // EMULATOR_SRC_GRAPHICS_NATIVE_GPU_FRAMECAPTURE_H_
