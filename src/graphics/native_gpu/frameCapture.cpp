#include "graphics/native_gpu/frameCapture.h"

#include "graphics/native_gpu/gemBacking.h"
#include "graphics/native_gpu/nativePm4.h"
#include "graphics/native_gpu/shaderPatcher.h"

#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <xxhash.h>

#if defined(__linux__)
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

// See frameCapture.h for what is captured and tools/kyty-capture/FORMAT.md for the file layout.

namespace Libs::Graphics::NativeGpu::Capture {

namespace Detail {
std::atomic<int> g_state {0};
} // namespace Detail

namespace {

using Detail::g_state;

constexpr int kOff      = 0;
constexpr int kArmed    = 1;
constexpr int kPreroll  = 2;
constexpr int kActive   = 3;
constexpr int kDraining = 4;

constexpr uint64_t kPage      = 4096;
constexpr uint32_t kVersion   = 1;
constexpr uint64_t kGuestLow  = 0x100000000ull;   // below this nothing the GPU reads lives (stacks, the host)
constexpr uint64_t kGuestHigh = 0x10000000000ull; // 40-bit guest GPU VA

// Chunk types (FORMAT.md).
enum Chunk : uint32_t {
	kInfo         = 1,
	kPageData     = 2,
	kMemMap       = 3,
	kSubmit       = 4,
	kFlip         = 5,
	kPresent      = 6,
	kTranslated   = 7,
	kShadowState  = 8,
	kSpirv        = 9,
	kVkBind       = 10,
	kNote         = 11,
	kWalkState    = 12,
	kEnd          = 13,
};

// Why a range was captured (MEMMAP reason).
enum Reason : uint32_t {
	kFull         = 0,
	kCommand      = 1,
	kRegTable     = 2,
	kShader       = 3,
	kUserTable    = 4,
	kBuffer       = 5,
	kImage        = 6,
	kIndex        = 7,
	kIndirectArgs = 8,
	kDmaSrc       = 9,
	kLabel        = 10,
	kColorTarget  = 11,
	kDepthTarget  = 12,
	kMeta         = 13,
	kPresentPix   = 14,
	kEndTarget    = 15,
	kUserExt      = 16,
	kVkShader     = 17,
	kLoadReg      = 18,
};

double NowSec() {
	struct timespec ts {};
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}
uint64_t NowNs() {
	struct timespec ts {};
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

uint64_t EnvU64(const char* name, uint64_t def) {
	const char* v = std::getenv(name);
	if (v == nullptr || v[0] == '\0') {
		return def;
	}
	return std::strtoull(v, nullptr, 0);
}

// ------------------------------------------------------------------------------------------------
// Little-endian chunk builder.
struct Buf {
	std::vector<uint8_t> b;
	void Raw(const void* p, size_t n) {
		const auto* c = static_cast<const uint8_t*>(p);
		b.insert(b.end(), c, c + n);
	}
	void U32(uint32_t v) { Raw(&v, 4); }
	void I32(int32_t v) { Raw(&v, 4); }
	void U64(uint64_t v) { Raw(&v, 8); }
	void I64(int64_t v) { Raw(&v, 8); }
	void Str(const std::string& s) { Raw(s.data(), s.size()); }
	void Fixed(const char* s, size_t n) {
		char tmp[64] = {};
		if (s != nullptr) {
			std::strncpy(tmp, s, std::min(n, sizeof(tmp)) - 1);
		}
		Raw(tmp, n);
	}
};

// ------------------------------------------------------------------------------------------------
// The writer thread: chunks go through a queue bounded in bytes, so a slow disk stalls the producer
// instead of filling RAM.
class Writer {
public:
	bool Open(const std::string& path, uint64_t queue_limit) {
#if defined(__linux__)
		m_fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
#endif
		if (m_fd < 0) {
			return false;
		}
		m_limit   = std::max<uint64_t>(queue_limit, 8ull << 20u);
		m_stop    = false;
		m_written = 0;
		m_error   = false;
		m_thread  = std::thread([this] { Run(); });
		return true;
	}

	// Takes the chunk (type + payload). Blocks while the queue is over its limit.
	void Put(uint32_t type, Buf&& payload) {
		Buf head;
		head.U32(type);
		head.U32(0);
		head.U64(payload.b.size());
		std::unique_lock lock(m_mu);
		m_space.wait(lock, [&] { return m_queued < m_limit || m_stop; });
		m_queued += head.b.size() + payload.b.size();
		m_queue.push_back(std::move(head.b));
		m_queue.push_back(std::move(payload.b));
		m_ready.notify_one();
	}
	void PutRaw(std::vector<uint8_t>&& bytes) {
		std::unique_lock lock(m_mu);
		m_queued += bytes.size();
		m_queue.push_back(std::move(bytes));
		m_ready.notify_one();
	}

	void Close() {
		{
			std::lock_guard lock(m_mu);
			m_stop = true;
			m_ready.notify_all();
			m_space.notify_all();
		}
		if (m_thread.joinable()) {
			m_thread.join();
		}
#if defined(__linux__)
		if (m_fd >= 0) {
			::fsync(m_fd);
			::close(m_fd);
		}
#endif
		m_fd = -1;
	}

	[[nodiscard]] uint64_t Written() const { return m_written.load(std::memory_order_relaxed); }
	[[nodiscard]] uint64_t Queued() {
		std::lock_guard lock(m_mu);
		return m_queued;
	}
	[[nodiscard]] bool Error() const { return m_error.load(std::memory_order_relaxed); }

private:
	void Run() {
		for (;;) {
			std::vector<uint8_t> item;
			{
				std::unique_lock lock(m_mu);
				m_ready.wait(lock, [&] { return !m_queue.empty() || m_stop; });
				if (m_queue.empty()) {
					return; // stopped and drained
				}
				item = std::move(m_queue.front());
				m_queue.pop_front();
			}
			const uint8_t* p = item.data();
			size_t         n = item.size();
#if defined(__linux__)
			while (n > 0) {
				const ssize_t w = ::write(m_fd, p, n);
				if (w < 0 && errno == EINTR) {
					continue;
				}
				if (w <= 0) {
					m_error.store(true, std::memory_order_relaxed);
					break;
				}
				p += w;
				n -= static_cast<size_t>(w);
			}
#endif
			m_written.fetch_add(item.size(), std::memory_order_relaxed);
			{
				std::lock_guard lock(m_mu);
				m_queued -= item.size();
			}
			m_space.notify_all();
		}
	}

	int                              m_fd = -1;
	std::thread                      m_thread;
	std::mutex                       m_mu;
	std::condition_variable          m_ready;
	std::condition_variable          m_space;
	std::deque<std::vector<uint8_t>> m_queue;
	uint64_t                         m_queued = 0;
	uint64_t                         m_limit  = 256ull << 20u;
	bool                             m_stop   = false;
	std::atomic<uint64_t>            m_written {0};
	std::atomic<bool>                m_error {false};
};

// ------------------------------------------------------------------------------------------------
// Guest memory reads that never fault: through the GEM backing's alias where it holds the range (always
// readable, whatever the title's protection), else process_vm_readv on ourselves (EFAULT, not SIGSEGV).
uint64_t SafeRead(uint64_t va, void* dst, uint64_t size) {
	if (va < kGuestLow || va >= kGuestHigh || size == 0) {
		return 0;
	}
	uint64_t done = 0;
#if KYTY_GEM_BACKING_SUPPORTED
	if (GemBacking* gem = LibKernel::Memory::GetGemBacking(); gem != nullptr) {
		while (done < size) {
			const uint64_t n = gem->ReadGuest(va + done, static_cast<uint8_t*>(dst) + done, size - done);
			if (n == 0) {
				break;
			}
			done += n;
		}
		if (done == size) {
			return done;
		}
	}
#endif
#if defined(__linux__)
	while (done < size) {
		// Page by page from here, so one hole does not lose the rest.
		const uint64_t chunk = std::min<uint64_t>(size - done, kPage - ((va + done) & (kPage - 1)));
		struct iovec   local {static_cast<uint8_t*>(dst) + done, chunk};
		struct iovec   remote {reinterpret_cast<void*>(va + done), chunk};
		const ssize_t  n = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
		if (n != static_cast<ssize_t>(chunk)) {
			break;
		}
		done += chunk;
	}
#endif
	return done;
}

// ------------------------------------------------------------------------------------------------
// The register state a walk keeps: the three spaces the title writes, as dword offsets.
struct Regs {
	static constexpr uint32_t kSize = 0x1000;
	std::array<uint32_t, kSize> cx {};
	std::array<uint32_t, kSize> sh {};
	std::array<uint32_t, kSize> uc {};
	std::bitset<kSize>          vcx, vsh, vuc;
	uint64_t index_base   = 0;
	uint32_t index_size   = 0;  // INDEX_BUFFER_SIZE (indices)
	uint32_t index_type   = 0;  // 0 16-bit, 1 32-bit, 2 8-bit
	uint64_t draw_base    = 0;  // SET_BASE 1, graphics
	uint64_t dispatch_base = 0; // SET_BASE 1, compute

	void Set(int space, uint32_t off, uint32_t value) {
		off &= ~0x70000000u; // the indexed-SET selector bits
		if (off >= kSize) {
			return;
		}
		switch (space) {
			case 0: cx[off] = value; vcx.set(off); break;
			case 1: sh[off] = value; vsh.set(off); break;
			default: uc[off] = value; vuc.set(off); break;
		}
	}
};

// SH offsets of the per-stage program and user data (pm4.h).
struct Stage {
	const char* name;
	uint32_t    pgm_lo;
	uint32_t    rsrc2;
	uint32_t    user_data;
	uint32_t    user_count;
	uint32_t    ud_addr_lo; // SPI_SHADER_USER_DATA_ADDR_LO_* (0: none)
};
constexpr std::array<Stage, 5> kGfxStages {{
    {"ps", 0x008, 0x00B, 0x00C, 32, 0x002},
    {"gs", 0x088, 0x08B, 0x08C, 32, 0x082},
    {"es", 0x0C8, 0x0CB, 0x0CC, 32, 0},
    {"hs", 0x108, 0x10B, 0x10C, 32, 0x102},
    {"ls", 0x148, 0x14B, 0x14C, 32, 0},
}};
constexpr Stage kCsStage {"cs", 0x20C, 0x213, 0x240, 16, 0};

// ------------------------------------------------------------------------------------------------
class Capture {
public:
	struct SpirvEntry {
		uint64_t              hash = 0;
		std::string           stage;
		std::vector<uint32_t> words;
	};

	static Capture& Get() {
		static Capture* c = new Capture(); // never destroyed: hooks may run during exit
		return *c;
	}

	bool Available() const { return m_available; }

	bool Request(uint32_t frames, int full, char* reply, size_t reply_size) {
		const bool say = reply != nullptr && reply_size != 0;
		if (!m_available) {
			if (say) {
				std::snprintf(reply, reply_size, "capture: off (KYTY_CAPTURE=0)\n");
			}
			return false;
		}
		std::lock_guard lock(m_mu);
		if (g_state.load() != kOff) {
			if (say) {
				std::snprintf(reply, reply_size, "capture: one is already armed or running\n");
			}
			return false;
		}
		m_req_frames = frames == 0 ? 1 : std::min<uint32_t>(frames, 64);
		m_req_full   = full < 0 ? m_default_full : full != 0;
		g_state.store(kArmed);
		std::fprintf(stderr, "capture: armed for %u frame(s)%s, starts at the next flip request\n", m_req_frames,
		             m_req_full ? " with a full memory snapshot" : "");
		if (say) {
			std::snprintf(reply, reply_size, "capture: armed, %u frame(s), %s; output in %s\n", m_req_frames, m_req_full ? "full" : "refs",
			              m_dir.c_str());
		}
		return true;
	}

	void OnFlipRequest(int handle, int index, int flip_mode, int64_t flip_arg, bool eop, uint32_t ctx) {
		const uint64_t n = m_flip_requests.fetch_add(1, std::memory_order_relaxed) + 1;
		if (m_at_flip != 0 && n == m_at_flip) {
			Request(m_at_frames, -1, nullptr, 0);
		}
		const int state = g_state.load(std::memory_order_relaxed);
		if (state == kOff) {
			return;
		}
		std::unique_lock lock(m_mu);
		switch (g_state.load()) {
			case kArmed:
				// One frame of register tracking first: state the title set in earlier frames and does not set again.
				m_regs[0] = Regs {};
				m_regs[1] = Regs {};
				m_regs[2] = Regs {};
				g_state.store(kPreroll);
				break;
			case kPreroll:
				if (!BeginLocked()) {
					g_state.store(kOff);
				} else {
					g_state.store(kActive);
					m_frames_left = m_req_frames;
					m_frame       = 0;
				}
				break;
			case kActive: {
				Buf b;
				b.U64(NextSeq());
				b.U64(NowNs());
				b.U32(m_frame);
				b.I32(handle);
				b.I32(index);
				b.I32(flip_mode);
				b.I64(flip_arg);
				b.U32(eop ? 1u : 0u);
				b.U32(ctx);
				m_w.Put(kFlip, std::move(b));
				m_frame++;
				if (--m_frames_left == 0) {
					g_state.store(kDraining);
					m_drain_until   = NowSec() + m_drain_seconds;
					m_presents_left = 4;
					m_drain_cv.notify_all();
				}
				break;
			}
			default: break;
		}
	}

	void OnSubmit(SubmitKind kind, uint32_t queue, const uint32_t* buffer, uint32_t dwords) {
		if (buffer == nullptr || dwords == 0) {
			return;
		}
		std::lock_guard lock(m_mu);
		const int  state = g_state.load();
		const bool rec   = state == kActive;
		if (state != kPreroll && !rec) {
			return;
		}
		const int space_set = kind == SubmitKind::Acb ? 1 : (kind == SubmitKind::AgrDcb ? 2 : 0);
		// The CP's view of the buffer: chains and calls inlined, where each stretch came from.
		std::vector<uint32_t>    flat;
		std::string              why;
		std::vector<SourcePiece> pieces;
		const std::span<const uint32_t> raw(buffer, dwords);
		const bool inlined = FlattenIndirectBuffers(raw, &flat, &why, &pieces);
		const std::span<const uint32_t> walk = inlined ? std::span<const uint32_t>(flat) : raw;

		uint64_t seq = 0;
		if (rec) {
			seq = NextSeq();
			m_submits++;
			m_read_this_submit.clear();
			m_shaders_this_submit.clear();
			Buf b;
			b.U64(seq);
			b.U64(NowNs());
			b.U32(static_cast<uint32_t>(kind));
			b.U32(queue);
			b.U64(reinterpret_cast<uint64_t>(buffer));
			b.U32(dwords);
			b.U32(m_frame);
			char name[16] = "?";
#if defined(__linux__)
			pthread_getname_np(pthread_self(), name, sizeof(name));
#endif
			b.Fixed(name, 16);
			b.U32(inlined ? 1u : 0u);
			b.U32(inlined ? static_cast<uint32_t>(flat.size()) : 0u);
			b.U32(static_cast<uint32_t>(pieces.size()));
			b.U32(static_cast<uint32_t>(why.size()));
			b.Raw(buffer, dwords * 4ull);
			for (const auto& p: pieces) {
				b.U32(p.dw);
				b.U32(p.len);
				b.U64(p.va);
			}
			if (inlined) {
				b.Raw(flat.data(), flat.size() * 4);
				m_flat_hashes.insert(XXH3_64bits(flat.data(), flat.size() * 4));
			} else {
				m_flat_hashes.insert(XXH3_64bits(buffer, dwords * 4ull));
			}
			b.Str(why);
			m_w.Put(kSubmit, std::move(b));
			// The command memory itself, as pages: what the title may still change after the submit.
			CaptureRange(seq, reinterpret_cast<uint64_t>(buffer), dwords * 4ull, kCommand, true);
			for (const auto& p: pieces) {
				CaptureRange(seq, p.va, p.len * 4ull, kCommand, true);
			}
		}
		Walk(seq, rec, m_regs[space_set], walk, kind == SubmitKind::Acb, 0, inlined);
	}

	void OnPresent(uint64_t address, uint64_t size, uint32_t width, uint32_t height, uint32_t bpp, uint32_t pixel_format,
	               uint32_t tile_mode, uint32_t flip_ctx) {
		std::lock_guard lock(m_mu);
		const int state = g_state.load();
		if (state != kActive && state != kDraining) {
			return;
		}
		const uint64_t seq = NextSeq();
		Buf            b;
		b.U64(seq);
		b.U64(NowNs());
		b.U64(address);
		b.U64(size);
		b.U32(width);
		b.U32(height);
		b.U32(bpp);
		b.U32(pixel_format);
		b.U32(tile_mode);
		b.U32(flip_ctx);
		b.U32(m_frame);
		m_w.Put(kPresent, std::move(b));
		CaptureRange(seq, address, size, kPresentPix, true);
		if (state == kDraining && m_presents_left > 0 && --m_presents_left == 0) {
			FinishLocked("presents seen");
		}
	}

	void OnTranslatorState(bool acb, const uint32_t* orig, uint32_t orig_dw, const std::function<void(std::FILE*)>& dump) {
#if defined(__linux__)
		std::lock_guard lock(m_mu);
		const int state = g_state.load();
		if (state != kActive && state != kDraining) {
			return;
		}
		char*       text = nullptr;
		size_t      len  = 0;
		std::FILE*  f    = open_memstream(&text, &len);
		if (f == nullptr) {
			return;
		}
		dump(f);
		std::fclose(f);
		Buf b;
		b.U64(NextSeq());
		b.U32(acb ? 1u : 0u);
		b.U32(orig_dw);
		b.U64(reinterpret_cast<uint64_t>(orig));
		b.Raw(text, len);
		std::free(text);
		m_w.Put(kShadowState, std::move(b));
#else
		(void)acb;
		(void)orig;
		(void)orig_dw;
		(void)dump;
#endif
	}

	void OnTranslated(const TranslatedInfo& t) {
		std::lock_guard lock(m_mu);
		const int state = g_state.load();
		if (state != kActive && state != kDraining) {
			return;
		}
		m_translated++;
		if (t.status != NativeStatus::Native) {
			m_refused++;
		}
		const uint64_t flat_hash = XXH3_64bits(t.flat.data(), t.flat.size_bytes());
		const bool     store_flat = m_flat_hashes.insert(flat_hash).second;
		const std::string why = t.flat_why != nullptr ? t.flat_why : "";
		Buf b;
		b.U64(NextSeq());
		b.U64(NowNs());
		b.U32(t.acb ? 1u : 0u);
		b.U32(t.agr ? 1u : 0u);
		b.U64(t.frame);
		b.U64(reinterpret_cast<uint64_t>(t.orig));
		b.U32(t.orig_dw);
		b.U32(static_cast<uint32_t>(t.status));
		b.U32(t.refused_op);
		b.U32(t.refused_dw);
		b.U64(t.source_va);
		b.U64(flat_hash);
		b.U32(static_cast<uint32_t>(t.flat.size()));
		b.U32(store_flat ? 1u : 0u);
		b.U32(static_cast<uint32_t>(t.ib.size()));
		b.U32(static_cast<uint32_t>(t.shader_addrs.size()));
		b.U32(static_cast<uint32_t>(why.size()));
		if (store_flat) {
			b.Raw(t.flat.data(), t.flat.size_bytes());
		}
		b.Raw(t.ib.data(), t.ib.size_bytes());
		for (uint64_t a: t.shader_addrs) {
			b.U64(a);
		}
		b.Str(why);
		m_w.Put(kTranslated, std::move(b));
	}

	void OnSpirv(uint64_t module_id, uint64_t guest_hash, const char* stage, std::span<const uint32_t> spirv) {
		if (!m_available || (!m_retain_spirv_all && g_state.load(std::memory_order_relaxed) == kOff)) {
			return;
		}
		std::lock_guard lock(m_spirv_mu);
		auto& s = m_spirv[module_id];
		s.hash  = guest_hash;
		s.stage = stage != nullptr ? stage : "?";
		s.words.assign(spirv.begin(), spirv.end());
	}

	void OnVulkanBind(uint64_t guest_hash, uint64_t base, const char* stage, std::span<const uint32_t> code, uint64_t module_id,
	                  const char* skip_reason) {
		std::lock_guard lock(m_mu);
		const int state = g_state.load();
		if (state != kActive && state != kDraining) {
			return;
		}
		// Each distinct (module, shader) pair once per capture, with the frame it was first seen in.
		if (!m_vk_seen.insert({module_id ^ (base * 0x9e3779b97f4a7c15ull), guest_hash}).second) {
			return;
		}
		const uint64_t    seq    = NextSeq();
		const std::string reason = skip_reason != nullptr ? skip_reason : "";
		Buf               b;
		b.U64(seq);
		b.U64(guest_hash);
		b.U64(base);
		b.U64(module_id);
		b.Fixed(stage, 8);
		b.U32(static_cast<uint32_t>(code.size()));
		b.U32(skip_reason != nullptr ? 1u : 0u);
		b.U32(m_frame);
		b.U32(static_cast<uint32_t>(reason.size()));
		b.Str(reason);
		m_w.Put(kVkBind, std::move(b));
		if (!code.empty()) {
			CaptureRange(seq, reinterpret_cast<uint64_t>(code.data()), code.size_bytes(), kVkShader, false);
		} else if (base != 0) {
			CaptureShader(seq, base, kVkShader);
		}
		if (module_id != 0) {
			m_vk_modules.insert(module_id);
		}
	}

	void Note(const char* text) {
		std::lock_guard lock(m_mu);
		const int state = g_state.load();
		if (state != kActive && state != kDraining) {
			return;
		}
		Buf b;
		b.U64(NextSeq());
		b.U64(NowNs());
		b.Str(text != nullptr ? text : "");
		m_w.Put(kNote, std::move(b));
	}

private:
	Capture() {
		const char* v = std::getenv("KYTY_CAPTURE");
		m_available   = v == nullptr || v[0] != '0';
		const char* d = std::getenv("KYTY_CAPTURE_DIR");
		m_dir         = d != nullptr && d[0] != '\0' ? d : "kyty-captures";
		const char* m = std::getenv("KYTY_CAPTURE_MODE");
		m_default_full = m == nullptr || std::strcmp(m, "refs") != 0; // full unless asked otherwise
		m_max_bytes    = EnvU64("KYTY_CAPTURE_MAX_MB", 32768) << 20u;
		m_queue_bytes  = EnvU64("KYTY_CAPTURE_QUEUE_MB", 64) << 20u;
		// The capture's own bookkeeping, whatever the size of what it captures: past these the pages are
		// written again instead of being remembered (more disk, never more RAM).
		const uint64_t book = EnvU64("KYTY_CAPTURE_INDEX_MB", 96) << 20u;
		m_max_dedup   = book / 2 / 48;  // content ids (16 bytes and the set's overhead)
		m_max_seen    = book / 4 / 32;  // page addresses read once in this capture
		m_max_submit  = book / 4 / 48;  // pages read in the current submission
		m_recapture    = EnvU64("KYTY_CAPTURE_RECAPTURE_KB", 256) << 10u;
		m_image_cap    = EnvU64("KYTY_CAPTURE_IMAGE_MB", 64) << 20u;
		m_frames_env   = static_cast<uint32_t>(EnvU64("KYTY_CAPTURE_FRAMES", 1));
		m_drain_seconds = static_cast<double>(EnvU64("KYTY_CAPTURE_DRAIN_MS", 3000)) / 1000.0;
		const char* s  = std::getenv("KYTY_CAPTURE_SPIRV");
		m_retain_spirv_all = s == nullptr || std::strcmp(s, "window") != 0;
		if (const char* at = std::getenv("KYTY_CAPTURE_AT_FLIP"); at != nullptr && at[0] != '\0') {
			char* end  = nullptr;
			m_at_flip  = std::strtoull(at, &end, 0);
			m_at_frames = end != nullptr && *end == ':' ? static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 0)) : m_frames_env;
		}
	}

	uint64_t NextSeq() { return ++m_seq; }

	// ---- open / close -------------------------------------------------------------------------
	bool BeginLocked() {
#if defined(__linux__)
		::mkdir(m_dir.c_str(), 0755);
		const std::time_t now = std::time(nullptr);
		std::tm           tm {};
		localtime_r(&now, &tm);
		char stamp[64];
		std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tm);
		m_path = m_dir + "/capture-" + stamp + "-f" + std::to_string(m_flip_requests.load()) + ".kcap";
#else
		m_path = m_dir + "/capture.kcap";
#endif
		if (!m_w.Open(m_path, m_queue_bytes)) {
			std::fprintf(stderr, "capture: cannot create %s (errno %d)\n", m_path.c_str(), errno);
			return false;
		}
		m_seq = 0;
		m_read_this_submit.clear();
		m_shaders_this_submit.clear();
		m_pages.clear();
		m_page_seen.clear();
		m_flat_hashes.clear();
		m_vk_seen.clear();
		m_vk_modules.clear();
		m_targets.clear();
		m_submits = m_translated = m_refused = m_page_bytes = m_pages_unique = m_pages_zero = m_pages_unreadable = 0;
		m_truncated = false;
		m_t_begin   = NowSec();

		std::vector<uint8_t> header(32, 0);
		std::memcpy(header.data(), "KCAP", 4);
		const uint32_t version = kVersion, hsize = 32, page = kPage;
		const uint64_t start = NowNs();
		std::memcpy(header.data() + 4, &version, 4);
		std::memcpy(header.data() + 8, &hsize, 4);
		std::memcpy(header.data() + 12, &page, 4);
		std::memcpy(header.data() + 16, &start, 8);
		m_w.PutRaw(std::move(header));

		Buf info;
		info.Str(InfoJson());
		m_w.Put(kInfo, std::move(info));

		// What the walk learned in the preroll frame: the register state the window starts from.
		for (uint32_t set = 0; set < 3; set++) {
			Buf b;
			b.U64(NextSeq());
			b.U32(set);
			const Regs& r     = m_regs[set];
			uint32_t    count = 0;
			Buf         body;
			for (uint32_t i = 0; i < Regs::kSize; i++) {
				if (r.vcx.test(i)) { body.U32(0); body.U32(i); body.U32(r.cx[i]); count++; }
				if (r.vsh.test(i)) { body.U32(1); body.U32(i); body.U32(r.sh[i]); count++; }
				if (r.vuc.test(i)) { body.U32(2); body.U32(i); body.U32(r.uc[i]); count++; }
			}
			b.U32(count);
			b.U64(r.index_base);
			b.U32(r.index_size);
			b.U32(r.index_type);
			b.U64(r.draw_base);
			b.U64(r.dispatch_base);
			b.Raw(body.b.data(), body.b.size());
			m_w.Put(kWalkState, std::move(b));
		}

		// SPIR-V of Kyty's recompiler compiled so far.
		{
			std::lock_guard sl(m_spirv_mu);
			for (const auto& [id, s]: m_spirv) {
				PutSpirvLocked(id, s);
			}
			m_spirv_written = m_spirv.size();
		}

		if (m_req_full) {
			FullSnapshotLocked();
		}
		std::fprintf(stderr, "capture: recording %u frame(s) to %s\n", m_req_frames, m_path.c_str());
		// Ends the capture if the presenter never shows the frames (a hang, Kyty's path stopped).
		m_drain_thread = std::thread([this] {
			std::unique_lock lock(m_mu);
			for (;;) {
				if (g_state.load() == kOff) {
					return;
				}
				if (g_state.load() == kDraining && NowSec() >= m_drain_until) {
					FinishLocked("drain timeout");
					return;
				}
				m_drain_cv.wait_for(lock, std::chrono::milliseconds(100));
			}
		});
		m_drain_thread.detach();
		return true;
	}

	std::string InfoJson() const {
		std::string j = "{";
		auto        kv = [&](const char* k, const std::string& v, bool quote = true) {
			if (j.size() > 1) {
				j += ",";
			}
			j += "\"";
			j += k;
			j += "\":";
			if (quote) {
				j += "\"";
				for (char c: v) {
					if (c == '"' || c == '\\') {
						j += '\\';
						j += c;
					} else if (static_cast<unsigned char>(c) < 0x20) {
						j += ' ';
					} else {
						j += c;
					}
				}
				j += "\"";
			} else {
				j += v;
			}
		};
		kv("tool", "KytyPS5-Native frame capture");
		kv("version", std::to_string(kVersion), false);
		kv("frames", std::to_string(m_req_frames), false);
		kv("mode", m_req_full ? "full" : "refs");
		kv("flip_request", std::to_string(m_flip_requests.load()), false);
		kv("gem", LibKernel::Memory::GetGemBacking() != nullptr ? "true" : "false", false);
		kv("recapture_bytes", std::to_string(m_recapture), false);
		kv("image_cap_bytes", std::to_string(m_image_cap), false);
#if defined(__linux__)
		if (std::FILE* f = std::fopen("/proc/self/cmdline", "rb"); f != nullptr) {
			char   buf[1024];
			size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
			std::fclose(f);
			for (size_t i = 0; i < n; i++) {
				if (buf[i] == '\0') {
					buf[i] = ' ';
				}
			}
			buf[n] = '\0';
			kv("cmdline", buf);
		}
#endif
		std::string env;
		for (const char* name: {"KYTY_NATIVE_GPU", "KYTY_NATIVE_GPU_GEM", "KYTY_NATIVE_GPU_SHADOW", "KYTY_NATIVE_GPU_PRIMARY",
		                        "KYTY_NATIVE_GPU_THREAD", "KYTY_NATIVE_GPU_LABELS", "KYTY_NATIVE_GPU_ACB", "KYTY_NATIVE_GPU_ACB_RINGS",
		                        "KYTY_NATIVE_GPU_CHUNK", "KYTY_NATIVE_GPU_NULL", "KYTY_DIRECT_PRESENT"}) {
			if (const char* v = std::getenv(name); v != nullptr) {
				env += std::string(name) + "=" + v + " ";
			}
		}
		kv("env", env);
		j += "}";
		return j;
	}

	void FullSnapshotLocked() {
#if KYTY_GEM_BACKING_SUPPORTED
		GemBacking* gem = LibKernel::Memory::GetGemBacking();
		if (gem == nullptr) {
			std::fprintf(stderr, "capture: full mode needs the GEM backing (KYTY_NATIVE_GPU_GEM=1); references only\n");
			return;
		}
		const auto     ranges = gem->ViewRanges();
		const uint64_t seq    = NextSeq();
		uint64_t       total  = 0;
		for (const auto& [b, e]: ranges) {
			total += e - b;
		}
		std::fprintf(stderr, "capture: full snapshot of %zu ranges, %.1f GiB (zero and repeated pages are not stored)\n", ranges.size(),
		             static_cast<double>(total) / (1ull << 30u));
		const double t0 = NowSec();
		for (const auto& [b, e]: ranges) {
			// In pieces of 64 MiB, so a MEMMAP never gets huge.
			for (uint64_t a = b; a < e; a += 64ull << 20u) {
				CaptureRange(seq, a, std::min<uint64_t>(e - a, 64ull << 20u), kFull, true);
			}
		}
		std::fprintf(stderr, "capture: full snapshot done in %.1f s\n", NowSec() - t0);
#else
		std::fprintf(stderr, "capture: full mode needs the GEM backing; references only\n");
#endif
	}

	void PutSpirvLocked(uint64_t id, const SpirvEntry& s);

	void FinishLocked(const char* why) {
		if (g_state.load() == kOff) {
			return;
		}
		// The targets' final contents: what the frames left in them.
		const uint64_t seq = NextSeq();
		for (const auto& [addr, size]: m_targets) {
			CaptureRange(seq, addr, size, kEndTarget, true);
		}
		{
			std::lock_guard sl(m_spirv_mu);
			// Modules compiled during the window (the earlier ones went at the start).
			size_t i = 0;
			for (const auto& [id, s]: m_spirv) {
				if (i++ >= m_spirv_written || m_vk_modules.count(id) != 0) {
					PutSpirvLocked(id, s);
				}
			}
		}
		char end[1024];
		std::snprintf(end, sizeof(end),
		              "{\"why\":\"%s\",\"seconds\":%.3f,\"submits\":%llu,\"translated\":%llu,\"refused\":%llu,"
		              "\"pages_unique\":%llu,\"pages_zero\":%llu,\"pages_unreadable\":%llu,\"page_bytes\":%llu,"
		              "\"truncated\":%s,\"frames\":%u}",
		              why, NowSec() - m_t_begin, static_cast<unsigned long long>(m_submits), static_cast<unsigned long long>(m_translated),
		              static_cast<unsigned long long>(m_refused), static_cast<unsigned long long>(m_pages_unique),
		              static_cast<unsigned long long>(m_pages_zero), static_cast<unsigned long long>(m_pages_unreadable),
		              static_cast<unsigned long long>(m_page_bytes), m_truncated ? "true" : "false", m_frame);
		Buf b;
		b.Str(end);
		m_w.Put(kEnd, std::move(b));
		m_w.Close();
		g_state.store(kOff);
		m_pages.clear();
		m_page_seen.clear();
		std::fprintf(stderr, "capture: %s written (%s, %.1f MiB, %llu submissions, %llu refused by the native path)%s\n", m_path.c_str(), why,
		             static_cast<double>(m_w.Written()) / (1ull << 20u), static_cast<unsigned long long>(m_submits),
		             static_cast<unsigned long long>(m_refused), m_truncated ? " TRUNCATED: raise KYTY_CAPTURE_MAX_MB" : "");
		m_drain_cv.notify_all();
	}

	// ---- memory -----------------------------------------------------------------------------
	// Captures [va, va + size) as pages at `seq`. `always`: read again even if this capture has the pages
	// already (command memory, tables: the title rewrites them between submissions); otherwise a range larger
	// than KYTY_CAPTURE_RECAPTURE_KB whose pages were all read once in this capture is left as it was read.
	void CaptureRange(uint64_t seq, uint64_t va, uint64_t size, uint32_t reason, bool always) {
		if (size == 0 || va < kGuestLow || va >= kGuestHigh) {
			return;
		}
		size = std::min(size, kGuestHigh - va);
		const uint64_t first = va & ~(kPage - 1);
		const uint64_t last  = (va + size + kPage - 1) & ~(kPage - 1);
		const bool     big   = size > m_recapture && reason != kPresentPix && reason != kEndTarget && reason != kFull;
		if (big && !always) {
			bool all = true;
			for (uint64_t p = first; p < last && all; p += kPage) {
				all = m_page_seen.count(p) != 0;
			}
			if (all) {
				return;
			}
		}
		// In MEMMAPs of at most 4096 pages (16 MiB).
		std::vector<uint8_t> page(kPage);
		for (uint64_t base = first; base < last; base += 4096 * kPage) {
			const uint64_t count = std::min<uint64_t>((last - base) / kPage, 4096);
			Buf            map;
			map.U64(seq);
			map.U64(base);
			map.U64(va);
			map.U64(size);
			map.U32(static_cast<uint32_t>(count));
			map.U32(reason);
			for (uint64_t i = 0; i < count; i++) {
				const uint64_t p = base + i * kPage;
				// One read of a page per submission is enough, whatever references it.
				uint64_t h0 = 0, h1 = 0;
				const bool fresh = reason == kPresentPix || reason == kEndTarget || reason == kFull;
				if (auto it = fresh ? m_read_this_submit.end() : m_read_this_submit.find(p); it != m_read_this_submit.end()) {
					h0 = it->second.first;
					h1 = it->second.second;
				} else {
					const uint64_t got = SafeRead(p, page.data(), kPage);
					if (got != kPage) {
						h0 = h1 = ~0ull; // unreadable (not mapped, or a hole in it)
						m_pages_unreadable++;
					} else if (std::all_of(page.begin(), page.end(), [](uint8_t c) { return c == 0; })) {
						m_pages_zero++;
					} else {
						const XXH128_hash_t h = XXH3_128bits(page.data(), kPage);
						h0                    = h.low64;
						h1                    = h.high64;
						if (h0 == 0 && h1 == 0) {
							h0 = 1; // never the zero page's id
						}
						// Known content is not written again; once the id set is full, new content is written
						// every time it is read (the reader keeps the last copy of an id).
						const bool known = m_pages.count({h0, h1}) != 0;
						if (!known) {
							if (m_page_bytes + kPage > m_max_bytes) {
								m_truncated = true;
								h0 = ~0ull; // truncated: past KYTY_CAPTURE_MAX_MB
								h1 = ~1ull;
							} else {
								if (m_pages.size() < m_max_dedup) {
									m_pages.insert({h0, h1});
								} else if (!m_dedup_full_logged) {
									m_dedup_full_logged = true;
									std::fprintf(stderr, "capture: dedup index full (KYTY_CAPTURE_INDEX_MB); repeated pages are written again\n");
								}
								Buf pd;
								pd.U64(h0);
								pd.U64(h1);
								pd.Raw(page.data(), kPage);
								m_w.Put(kPageData, std::move(pd));
								m_page_bytes += kPage;
								m_pages_unique++;
							}
						}
					}
					if (reason != kFull && m_read_this_submit.size() < m_max_submit) {
						m_read_this_submit[p] = {h0, h1}; // (a full snapshot would make these maps as large as memory)
					}
				}
				if (reason != kFull && m_page_seen.size() < m_max_seen) {
					m_page_seen.insert(p);
				}
				map.U64(h0);
				map.U64(h1);
			}
			m_w.Put(kMemMap, std::move(map));
		}
	}

	bool Readable(uint64_t va) {
		if (va < kGuestLow || va >= kGuestHigh) {
			return false;
		}
		const uint64_t p = va & ~(kPage - 1);
		if (auto it = m_readable.find(p); it != m_readable.end()) {
			return it->second;
		}
		uint32_t   probe = 0;
		const bool ok    = SafeRead(va & ~3ull, &probe, 4) == 4;
		if (m_readable.size() > 65536) {
			m_readable.clear();
		}
		m_readable[p] = ok;
		return ok;
	}

	// A shader's code: a sweep to its s_endpgm (gfx10 decoder), plus a page for data the code reads after it.
	void CaptureShader(uint64_t seq, uint64_t base, uint32_t reason) {
		if (!Readable(base)) {
			return;
		}
		uint64_t bytes = 64 * 1024;
		std::vector<uint32_t> code(16 * 1024);
		const uint64_t got = SafeRead(base, code.data(), code.size() * 4) / 4;
		if (got != 0) {
			const Dot2cScan scan = CountDot2c(std::span<const uint32_t>(code.data(), got), static_cast<uint32_t>(got));
			if (scan.ended && !scan.decode_error) {
				bytes = scan.dwords * 4ull + kPage;
			}
		}
		CaptureRange(seq, base, bytes, reason, true);
	}

	// A table of descriptors (user-data pointer, extended user data): the table itself, then what its dwords
	// look like they point at: V# bases (48-bit, with stride and records for the size), T# bases (40-bit << 8).
	void CaptureTable(uint64_t seq, uint64_t table, int depth) {
		if (!Readable(table) || !m_tables_this_submit.insert(table).second || m_tables_this_submit.size() > 8192) {
			return;
		}
		constexpr uint32_t kTableDw = 1024;
		CaptureRange(seq, table, kTableDw * 4, kUserTable, true);
		std::vector<uint32_t> d(kTableDw);
		const size_t n = SafeRead(table, d.data(), kTableDw * 4) / 4;
		for (size_t i = 0; i + 1 < n; i++) {
			// V#: base [47:0] in dwords 0-1, stride [61:48], records in dword 2.
			const uint64_t ptr = d[i] | (static_cast<uint64_t>(d[i + 1] & 0xffffu) << 32u);
			if (ptr >= kGuestLow && Readable(ptr)) {
				const uint64_t stride  = (d[i + 1] >> 16u) & 0x3fffu;
				const uint64_t records = i + 2 < n ? d[i + 2] : 0;
				uint64_t       bytes   = stride != 0 ? stride * records : records;
				bytes                  = std::clamp<uint64_t>(bytes, kPage, m_image_cap);
				CaptureRange(seq, ptr, bytes, kBuffer, false);
				if (depth < 2) {
					CaptureTable(seq, ptr, depth + 1);
				}
			}
			// T#: base [39:0] << 8 in dwords 0-1; size from its width, height, depth and mips at 16 bytes a texel.
			const uint64_t image = (d[i] | (static_cast<uint64_t>(d[i + 1] & 0xffu) << 32u)) << 8u;
			if (image >= kGuestLow && image != ptr && Readable(image)) {
				CaptureRange(seq, image, ImageBytes(d.data() + i, n - i), kImage, false);
			}
		}
	}

	// Upper bound of a T#'s memory when `t` is one (gfx10 layout), else a plain cap.
	uint64_t ImageBytes(const uint32_t* t, size_t avail) const {
		if (avail < 8) {
			return std::min<uint64_t>(m_image_cap, 4ull << 20u);
		}
		const uint64_t width  = ((t[1] >> 30u) | ((t[2] & 0x3fffu) << 2u)) + 1u;
		const uint64_t height = ((t[2] >> 14u) & 0xffffu) + 1u;
		const uint64_t depth  = (t[4] & 0x1fffu) + 1u;
		const uint64_t mips   = ((t[3] >> 16u) & 0xfu) + 1u;
		uint64_t       bytes  = width * height * depth * 16u;
		if (mips > 1) {
			bytes = bytes * 4 / 3;
		}
		return std::clamp<uint64_t>(bytes, kPage, m_image_cap);
	}

	// ---- the walk ---------------------------------------------------------------------------
	// Follows the buffer's packets with the register state, capturing (when `rec`) what each packet and
	// each draw or dispatch reaches. `inlined`: the stream already has its chains and calls inlined;
	// otherwise INDIRECT_BUFFER targets are walked here (depth `depth`).
	void Walk(uint64_t seq, bool rec, Regs& r, std::span<const uint32_t> s, bool compute_queue, int depth, bool inlined) {
		if (depth == 0) {
			m_tables_this_submit.clear();
			m_readable.clear();
		}
		size_t i = 0;
		while (i < s.size()) {
			const uint32_t h = s[i];
			if ((h >> 30u) != 3u) {
				// Type 2 filler or garbage: one dword (the CP skips type-2 headers too).
				i++;
				continue;
			}
			const uint32_t size = (h & 0x3fffff00u) == 0x3fff1000u ? 1u : ((h >> 16u) & 0x3fffu) + 2u;
			if (i + size > s.size()) {
				break;
			}
			const uint32_t  op       = (h >> 8u) & 0xffu;
			const uint32_t* b        = s.data() + i + 1;
			const uint32_t  n        = size - 1;
			const bool      cs_type  = (h & 2u) != 0 || compute_queue;
			auto            addr64   = [&](uint32_t k) { return n > k + 1 ? (b[k] | (static_cast<uint64_t>(b[k + 1]) << 32u)) : 0ull; };
			switch (op) {
				case 0x69: // SET_CONTEXT_REG
				case 0x76: // SET_SH_REG
				case 0x79: // SET_UCONFIG_REG
				case 0x7A: // SET_UCONFIG_REG_INDEX
				case 0x68: // SET_CONFIG_REG
					if (n >= 1) {
						const int space = op == 0x69 ? 0 : (op == 0x76 ? 1 : 2);
						const uint32_t base = (op == 0x7A ? (b[0] & 0x0fffffffu) : b[0]) & 0xffffu;
						for (uint32_t k = 1; k < n; k++) {
							r.Set(space, base + k - 1, b[k]);
						}
					}
					break;
				case 0x9F: // SET_CONTEXT_REG_INDIRECT (the PS5's register tables)
				case 0x63: // SET_SH_REG_INDIRECT
				case 0x64: // SET_UCONFIG_REG_INDIRECT
					if (n >= 4) {
						const uint64_t table = (b[0] & 0xfffffffcull) | (static_cast<uint64_t>(b[1]) << 32u);
						const uint32_t num   = b[3] & 0x3fffu;
						if (table != 0 && num != 0) {
							if (rec) {
								CaptureRange(seq, table, num * 8ull, kRegTable, true);
							}
							std::vector<uint32_t> pairs(num * 2ull);
							const uint64_t got = SafeRead(table, pairs.data(), pairs.size() * 4) / 8;
							const int space = op == 0x9F ? 0 : (op == 0x63 ? 1 : 2);
							for (uint64_t k = 0; k < got; k++) {
								if (pairs[2 * k] != 0xffffffffu) {
									r.Set(space, pairs[2 * k] & 0xffffu, pairs[2 * k + 1]);
								}
							}
						}
					}
					break;
				case 0x5E: // LOAD_UCONFIG_REG
				case 0x5F: // LOAD_SH_REG
				case 0x61: // LOAD_CONTEXT_REG
				case 0x60: // LOAD_CONFIG_REG
					if (n >= 2) {
						const uint64_t mem = (b[0] & 0xfffffffcull) | (static_cast<uint64_t>(b[1] & 0xffffu) << 32u);
						const int space = op == 0x61 ? 0 : (op == 0x5F ? 1 : 2);
						for (uint32_t k = 2; k + 1 < n; k += 2) {
							const uint32_t off = b[k] & 0xffffu, count = b[k + 1] & 0x3fffu;
							if (rec) {
								// The registers sit at their offset from the base (a register shadow); the base itself too,
								// in case a title packs them.
								CaptureRange(seq, mem + off * 4ull, count * 4ull, kLoadReg, true);
								CaptureRange(seq, mem, count * 4ull, kLoadReg, true);
							}
							std::vector<uint32_t> v(count);
							const uint64_t got = SafeRead(mem + off * 4ull, v.data(), count * 4ull) / 4;
							for (uint64_t q = 0; q < got; q++) {
								r.Set(space, off + static_cast<uint32_t>(q), v[q]);
							}
						}
					}
					break;
				case 0x11: // SET_BASE
					if (n >= 3 && (b[0] & 0xfu) == 1u) {
						const uint64_t base = (b[1] & 0xfffffff8ull) | (static_cast<uint64_t>(b[2] & 0xffffu) << 32u);
						(cs_type ? r.dispatch_base : r.draw_base) = base;
					}
					break;
				case 0x26: // INDEX_BASE
					if (n >= 2) {
						r.index_base = (b[0] & 0xfffffffeull) | (static_cast<uint64_t>(b[1] & 0xffffu) << 32u);
					}
					break;
				case 0x13: // INDEX_BUFFER_SIZE
					if (n >= 1) {
						r.index_size = b[0];
					}
					break;
				case 0x2A: // INDEX_TYPE
					if (n >= 1) {
						r.index_type = b[0] & 3u;
					}
					break;
				case 0x27: // DRAW_INDEX_2: max size, base lo/hi, count, initiator
					if (n >= 4 && rec) {
						const uint64_t ib = (b[1] & 0xfffffffeull) | (static_cast<uint64_t>(b[2] & 0xffffu) << 32u);
						CaptureRange(seq, ib, std::max(b[0], b[3]) * static_cast<uint64_t>(IndexBytes(r)), kIndex, false);
					}
					Draw(seq, rec, r);
					break;
				case 0x35: // DRAW_INDEX_OFFSET_2: max size, offset, count, initiator
					if (n >= 3 && rec) {
						const uint64_t eb = IndexBytes(r);
						CaptureRange(seq, r.index_base + b[1] * eb, b[2] * eb, kIndex, false);
					}
					Draw(seq, rec, r);
					break;
				case 0x2D: // DRAW_INDEX_AUTO
				case 0x3A: // DRAW_INDEX_MULTI_INST
				case 0x8D: // DISPATCH_DRAW
					Draw(seq, rec, r);
					break;
				case 0x24: // DRAW_INDIRECT
				case 0x25: // DRAW_INDEX_INDIRECT
				case 0x2C: // DRAW_INDIRECT_MULTI
				case 0x38: // DRAW_INDEX_INDIRECT_MULTI
					if (n >= 1 && rec) {
						uint64_t bytes = 64;
						// The MULTI forms: data offset, base vertex, start instance | draw index, count, count address
						// lo/hi (COUNT_INDIRECT_ENABLE, dword 2 bit 30), stride, initiator.
						if ((op == 0x2C || op == 0x38) && n >= 7) {
							bytes = std::max<uint64_t>(64, static_cast<uint64_t>(b[3]) * std::max<uint32_t>(b[6], 16));
							const uint64_t count_addr = (b[4] & ~3u) | (static_cast<uint64_t>(b[5] & 0xffffu) << 32u);
							if ((b[2] & (1u << 30u)) != 0 && count_addr != 0) {
								CaptureRange(seq, count_addr, 8, kIndirectArgs, true);
							}
						}
						CaptureRange(seq, r.draw_base + b[0], std::min<uint64_t>(bytes, 1ull << 20u), kIndirectArgs, true);
						if (op == 0x25 || op == 0x38) {
							CaptureRange(seq, r.index_base, std::max<uint64_t>(r.index_size, 1) * IndexBytes(r), kIndex, false);
						}
					}
					Draw(seq, rec, r);
					break;
				case 0x15: // DISPATCH_DIRECT
					Dispatch(seq, rec, r);
					break;
				case 0x16: // DISPATCH_INDIRECT
					if (n >= 1 && rec) {
						CaptureRange(seq, r.dispatch_base + b[0], 16, kIndirectArgs, true);
					}
					Dispatch(seq, rec, r);
					break;
				case 0x50: // DMA_DATA: control, src lo/hi, dst lo/hi, command (byte count [25:0])
					if (n >= 6 && rec) {
						const uint32_t src_sel = (b[0] >> 29u) & 3u;
						if (src_sel == 0 || src_sel == 3) {
							CaptureRange(seq, addr64(1), b[5] & 0x3ffffffu, kDmaSrc, true);
						}
					}
					break;
				case 0x40: // COPY_DATA: control, src lo/hi, dst lo/hi
					if (n >= 5 && rec) {
						const uint32_t src_sel = b[0] & 0xfu;
						if (src_sel == 1 || src_sel == 2) {
							CaptureRange(seq, addr64(1) & ~3ull, 8, kDmaSrc, true);
						}
					}
					break;
				case 0x3C: // WAIT_REG_MEM: function | mem space [4], poll lo/hi, ref, mask
				case 0x93: // WAIT_REG_MEM_64
					if (n >= 3 && rec && (b[0] & 0x10u) != 0) {
						CaptureRange(seq, addr64(1) & ~3ull, 8, kLabel, true);
					}
					break;
				case 0x22: // COND_EXEC: address lo/hi
					if (n >= 2 && rec) {
						CaptureRange(seq, addr64(0) & ~3ull, 8, kLabel, true);
					}
					break;
				case 0x3F: // INDIRECT_BUFFER: address lo/hi, size [19:0]
					if (!inlined && n >= 3 && depth < 8) {
						const uint64_t target = (b[0] & 0xfffffffcull) | (static_cast<uint64_t>(b[1] & 0xffffu) << 32u);
						const uint32_t dw     = b[2] & 0xfffffu;
						if (target >= kGuestLow && dw != 0 && Readable(target)) {
							if (rec) {
								CaptureRange(seq, target, dw * 4ull, kCommand, true);
							}
							std::vector<uint32_t> sub(dw);
							const uint64_t        got = SafeRead(target, sub.data(), dw * 4ull) / 4;
							Walk(seq, rec, r, std::span<const uint32_t>(sub.data(), got), compute_queue, depth + 1, false);
						}
					}
					break;
				default: break;
			}
			i += size;
		}
	}

	static uint64_t IndexBytes(const Regs& r) {
		// VGT_INDEX_TYPE (uconfig 0x243) when set, else INDEX_TYPE.
		const uint32_t t = r.vuc.test(0x243) ? (r.uc[0x243] & 3u) : r.index_type;
		return t == 1 ? 4 : (t == 2 ? 1 : 2);
	}

	void StageResources(uint64_t seq, Regs& r, const Stage& st) {
		const uint64_t pgm = (static_cast<uint64_t>(r.sh[st.pgm_lo]) << 8u) | (static_cast<uint64_t>(r.sh[st.pgm_lo + 1] & 0xffu) << 40u);
		if (pgm == 0 || !r.vsh.test(st.pgm_lo)) {
			return;
		}
		if (m_shaders_this_submit.insert(pgm).second) {
			CaptureShader(seq, pgm, kShader);
		}
		// User data as written: pairs that read as 48-bit pointers, inline V#/T# bases among them.
		for (uint32_t k = 0; k + 1 < st.user_count; k++) {
			const uint32_t lo = r.sh[st.user_data + k], hi = r.sh[st.user_data + k + 1];
			const uint64_t ptr = lo | (static_cast<uint64_t>(hi & 0xffffu) << 32u);
			if (ptr >= kGuestLow && Readable(ptr)) {
				CaptureTable(seq, ptr, 0);
			}
			const uint64_t image = (lo | (static_cast<uint64_t>(hi & 0xffu) << 32u)) << 8u;
			if (image >= kGuestLow && image != ptr && Readable(image)) {
				CaptureRange(seq, image, ImageBytes(r.sh.data() + st.user_data + k, st.user_count - k), kImage, false);
			}
		}
		if (st.ud_addr_lo != 0) {
			const uint64_t ext = r.sh[st.ud_addr_lo] | (static_cast<uint64_t>(r.sh[st.ud_addr_lo + 1] & 0xffffu) << 32u);
			if (ext >= kGuestLow && Readable(ext)) {
				CaptureRange(seq, ext, 1024, kUserExt, true);
				CaptureTable(seq, ext, 0);
			}
		}
	}

	void Draw(uint64_t seq, bool rec, Regs& r) {
		if (!rec) {
			return;
		}
		for (const auto& st: kGfxStages) {
			StageResources(seq, r, st);
		}
		// Color targets: CB_COLORn_BASE (<< 8, bits 47:40 in CB_COLORn_BASE_EXT), size from ATTRIB2's mip 0.
		for (uint32_t c = 0; c < 8; c++) {
			const uint32_t info = r.cx[0x31C + 15 * c];
			if (((info >> 2u) & 0x1fu) == 0) {
				continue; // COLOR_INVALID
			}
			const uint64_t base = (static_cast<uint64_t>(r.cx[0x318 + 15 * c]) << 8u) | (static_cast<uint64_t>(r.cx[0x390 + c] & 0xffu) << 40u);
			const uint32_t a2   = r.cx[0x3B0 + c];
			const uint32_t a3   = r.cx[0x3B8 + c];
			const uint64_t w = ((a2 >> 14u) & 0x3fffu) + 1u, h = (a2 & 0x3fffu) + 1u, d = (a3 & 0x1fffu) + 1u;
			const uint64_t bytes = std::clamp<uint64_t>(w * h * d * 16u, kPage, m_image_cap * 4);
			Target(seq, base, bytes, kColorTarget);
			const uint64_t cmask = (static_cast<uint64_t>(r.cx[0x31F + 15 * c]) << 8u) | (static_cast<uint64_t>(r.cx[0x398 + c] & 0xffu) << 40u);
			const uint64_t fmask = (static_cast<uint64_t>(r.cx[0x321 + 15 * c]) << 8u) | (static_cast<uint64_t>(r.cx[0x3A0 + c] & 0xffu) << 40u);
			const uint64_t dcc   = (static_cast<uint64_t>(r.cx[0x325 + 15 * c]) << 8u) | (static_cast<uint64_t>(r.cx[0x3A8 + c] & 0xffu) << 40u);
			const uint64_t meta  = std::clamp<uint64_t>(bytes / 64, kPage, 16ull << 20u);
			if ((info & (1u << 28u)) != 0) { // DCC_ENABLE
				Target(seq, dcc, meta, kMeta);
			}
			if (cmask != base) {
				Target(seq, cmask, meta, kMeta);
			}
			if (fmask != base && fmask != cmask) {
				Target(seq, fmask, bytes / 4, kMeta);
			}
		}
		// Depth and stencil: DB_Z_INFO format (0 invalid), sizes from DB_DEPTH_SIZE_XY.
		const uint32_t zxy = r.cx[0x007];
		const uint64_t zw = (zxy & 0x3fffu) + 1u, zh = ((zxy >> 16u) & 0x3fffu) + 1u;
		const uint64_t slices = ((r.cx[0x002] >> 13u) & 0x7ffu) + 1u; // DB_DEPTH_VIEW SLICE_MAX
		const uint64_t zbytes = std::clamp<uint64_t>(zw * zh * slices * 4u, kPage, m_image_cap * 4);
		auto hi_lo = [&](uint32_t lo, uint32_t hi) { return (static_cast<uint64_t>(r.cx[lo]) << 8u) | (static_cast<uint64_t>(r.cx[hi] & 0xffu) << 40u); };
		if ((r.cx[0x010] & 3u) != 0) { // DB_Z_INFO.FORMAT
			Target(seq, hi_lo(0x012, 0x01A), zbytes, kDepthTarget);
			Target(seq, hi_lo(0x014, 0x01C), zbytes, kDepthTarget);
			Target(seq, hi_lo(0x005, 0x01E), std::max<uint64_t>(zbytes / 16, kPage), kMeta); // HTILE
		}
		if ((r.cx[0x011] & 1u) != 0) { // DB_STENCIL_INFO.FORMAT
			Target(seq, hi_lo(0x013, 0x01B), zbytes / 4, kDepthTarget);
			Target(seq, hi_lo(0x015, 0x01D), zbytes / 4, kDepthTarget);
		}
	}

	void Dispatch(uint64_t seq, bool rec, Regs& r) {
		if (!rec) {
			return;
		}
		StageResources(seq, r, kCsStage);
	}

	void Target(uint64_t seq, uint64_t base, uint64_t bytes, uint32_t reason) {
		if (base < kGuestLow || !Readable(base)) {
			return;
		}
		auto& t = m_targets[base];
		t       = std::max(t, bytes);
		CaptureRange(seq, base, bytes, reason, false);
	}

	struct PairHash {
		size_t operator()(const std::pair<uint64_t, uint64_t>& p) const { return p.first ^ (p.second * 0x9e3779b97f4a7c15ull); }
	};

	std::mutex m_mu;
	Writer     m_w;
	bool       m_available     = true;
	bool       m_default_full  = false;
	bool       m_req_full      = false;
	bool       m_retain_spirv_all = true;
	std::string m_dir;
	std::string m_path;
	uint32_t   m_req_frames    = 1;
	uint32_t   m_frames_env    = 1;
	uint32_t   m_frames_left   = 0;
	uint32_t   m_frame         = 0;
	uint32_t   m_presents_left = 0;
	uint32_t   m_at_frames     = 1;
	uint64_t   m_at_flip       = 0;
	uint64_t   m_max_bytes     = 0;
	uint64_t   m_queue_bytes   = 0;
	uint64_t   m_recapture     = 0;
	uint64_t   m_image_cap     = 0;
	uint64_t   m_max_dedup     = 0;
	uint64_t   m_max_seen      = 0;
	uint64_t   m_max_submit    = 0;
	bool       m_dedup_full_logged = false;
	double     m_drain_seconds = 3.0;
	double     m_drain_until   = 0.0;
	double     m_t_begin       = 0.0;
	uint64_t   m_seq           = 0;
	std::atomic<uint64_t> m_flip_requests {0};
	std::condition_variable m_drain_cv;
	std::thread             m_drain_thread;

	std::array<Regs, 3> m_regs; // walk state: DCBs, ACBs, AGR DCBs

	std::unordered_set<std::pair<uint64_t, uint64_t>, PairHash>                       m_pages; // page contents written
	std::unordered_set<uint64_t>                                                      m_page_seen; // page addresses read once
	std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>>                       m_read_this_submit;
	std::unordered_map<uint64_t, bool>                                                m_readable;
	std::unordered_set<uint64_t>                                                      m_tables_this_submit;
	std::unordered_set<uint64_t>                                                      m_shaders_this_submit;
	std::unordered_set<uint64_t>                                                      m_flat_hashes;
	std::unordered_set<std::pair<uint64_t, uint64_t>, PairHash>                       m_vk_seen;
	std::unordered_set<uint64_t>                                                      m_vk_modules;
	std::map<uint64_t, uint64_t>                                                      m_targets;
	uint64_t m_submits = 0, m_translated = 0, m_refused = 0, m_page_bytes = 0, m_pages_unique = 0, m_pages_zero = 0,
	         m_pages_unreadable = 0;
	bool     m_truncated = false;

	std::mutex                             m_spirv_mu;
	std::map<uint64_t, SpirvEntry>         m_spirv;
	size_t                                 m_spirv_written = 0;
};

void Capture::PutSpirvLocked(uint64_t id, const SpirvEntry& s) {
	Buf b;
	b.U64(id);
	b.U64(s.hash);
	b.Fixed(s.stage.c_str(), 8);
	b.U32(static_cast<uint32_t>(s.words.size()));
	b.Raw(s.words.data(), s.words.size() * 4);
	m_w.Put(kSpirv, std::move(b));
}

} // namespace

bool Available() {
	return Capture::Get().Available();
}

bool Request(uint32_t frames, int full, char* reply, size_t reply_size) {
	return Capture::Get().Request(frames, full, reply, reply_size);
}

void OnSubmit(SubmitKind kind, uint32_t queue, const uint32_t* buffer, uint32_t size_in_dwords) {
	if (Tracking()) {
		Capture::Get().OnSubmit(kind, queue, buffer, size_in_dwords);
	}
}

void OnFlipRequest(int handle, int index, int flip_mode, int64_t flip_arg, bool eop, uint32_t ctx) {
	Capture::Get().OnFlipRequest(handle, index, flip_mode, flip_arg, eop, ctx);
}

void OnPresent(uint64_t address, uint64_t size, uint32_t width, uint32_t height, uint32_t bytes_per_pixel, uint32_t pixel_format,
               uint32_t tile_mode, uint32_t flip_ctx) {
	if (Open()) {
		Capture::Get().OnPresent(address, size, width, height, bytes_per_pixel, pixel_format, tile_mode, flip_ctx);
	}
}

void OnTranslatorState(bool acb, const uint32_t* orig, uint32_t orig_dwords, const std::function<void(std::FILE*)>& dump) {
	if (Open()) {
		Capture::Get().OnTranslatorState(acb, orig, orig_dwords, dump);
	}
}

void OnTranslated(const TranslatedInfo& info) {
	if (Open()) {
		Capture::Get().OnTranslated(info);
	}
}

void OnSpirv(uint64_t module_id, uint64_t guest_hash, const char* stage, std::span<const uint32_t> spirv) {
	Capture::Get().OnSpirv(module_id, guest_hash, stage, spirv);
}

void OnVulkanBind(uint64_t guest_hash, uint64_t base, const char* stage, std::span<const uint32_t> guest_code, uint64_t module_id) {
	if (Open()) {
		Capture::Get().OnVulkanBind(guest_hash, base, stage, guest_code, module_id, nullptr);
	}
}

void OnVulkanSkip(uint64_t guest_hash, uint64_t base, const char* stage, const char* reason) {
	if (Open()) {
		Capture::Get().OnVulkanBind(guest_hash, base, stage, {}, 0, reason != nullptr ? reason : "skipped");
	}
}

void Note(const char* text) {
	if (Open()) {
		Capture::Get().Note(text);
	}
}

} // namespace Libs::Graphics::NativeGpu::Capture
