#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/gpuTiming.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

namespace {

constexpr size_t WATCHES_INITIAL_RESERVE = 0x4000;
constexpr size_t WATCHES_RESERVE_CHUNK   = 0x1000;

constexpr vk::AccessFlags MEMORY_ACCESS =
    vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;

[[nodiscard]] VmaAllocationCreateFlags AllocationFlags(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::Upload:
		case MemoryUsage::Stream:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT |
			       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
		case MemoryUsage::Download:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		case MemoryUsage::DeviceLocal: return {};
	}
	return {};
}

[[nodiscard]] VmaMemoryUsage AllocationUsage(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::DeviceLocal:
		case MemoryUsage::Stream: return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		case MemoryUsage::Upload:
		case MemoryUsage::Download: return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
	}
	return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
}

// What a buffer is called in a lost-device report until its owner names it (SetFaultLabel).
[[nodiscard]] const char* DefaultFaultLabel(MemoryUsage usage, uint64_t cpu_address) {
	if (cpu_address != 0) {
		return "game buffer";
	}
	switch (usage) {
		case MemoryUsage::DeviceLocal: return "device-local buffer";
		case MemoryUsage::Upload: return "upload buffer";
		case MemoryUsage::Download: return "download buffer";
		case MemoryUsage::Stream: return "stream buffer";
	}
	return "buffer";
}

[[nodiscard]] bool AlignUp(uint64_t value, uint64_t alignment, uint64_t& result) {
	if (alignment == 0) {
		result = value;
		return true;
	}
	const auto aligned = Common::AlignUp(value, alignment);
	if (aligned < value) {
		return false;
	}
	result = aligned;
	return true;
}

} // namespace

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
               uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size, bool host_readable,
               MemoryReclaim::Rule rule, Placement placement)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(usage), m_cpu_address(cpu_address),
      m_size(size) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(graphics.allocator == nullptr || size == 0);

	const bool           with_bda = bool(flags & vk::BufferUsageFlagBits::eShaderDeviceAddress);
	vk::BufferCreateInfo buffer_info {};
	buffer_info.size        = size;
	// Every buffer gets a device address, so that a lost-device report can tell which buffer a
	// faulting address lies in (GraphicContext::device_addresses).
	buffer_info.usage = flags | vk::BufferUsageFlagBits::eShaderDeviceAddress;
	VmaAllocationCreateInfo allocation_info {};
	allocation_info.flags =
	    VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | AllocationFlags(usage);
	allocation_info.usage = AllocationUsage(usage);
	allocation_info.preferredFlags = usage == MemoryUsage::DeviceLocal
	                                     ? VkMemoryPropertyFlags {}
	                                     : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	const bool moved               = placement != Placement::Any;
	if (moved) {
		allocation_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		allocation_info.flags |= placement == Placement::OwnMemory
		                             ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
		                             : VMA_ALLOCATION_CREATE_NEVER_ALLOCATE_BIT;
	}
	const bool want_mapping        = host_readable && usage == MemoryUsage::DeviceLocal;
	if (want_mapping) {
		allocation_info.flags |=
		    VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		allocation_info.requiredFlags =
		    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
	}

	// Shaders reach device buffers through device addresses without a cache lookup that could
	// mark them used, so they keep the highest residency priority. Host-side staging and
	// download buffers live in system memory, where the priority does not matter.
	const auto native_info = static_cast<const VkBufferCreateInfo*>(buffer_info);
	const bool device_side = usage == MemoryUsage::DeviceLocal || usage == MemoryUsage::Stream;
	const auto memory_class =
	    device_side ? MemoryPriority::Class::Pinned : MemoryPriority::Class::Cache;
	// Without compaction game buffers share the pool of the other pinned allocations.
	const bool game_buffer =
	    usage == MemoryUsage::DeviceLocal && cpu_address != 0 && Config::BlockCompactionEnabled();
	VmaAllocationInfo allocation_result {};
	VkBuffer          native_buffer = VK_NULL_HANDLE;
	auto              pooled_info   = allocation_info;
	const auto        allocate      = [&] {
		uint32_t memory_type = UINT32_MAX;
		if (device_side && (graphics.memory_priority_enabled || game_buffer) &&
		    vmaFindMemoryTypeIndexForBufferInfo(graphics.allocator, native_info, &allocation_info,
		                                        &memory_type) != VK_SUCCESS) {
			memory_type = UINT32_MAX;
		}
		pooled_info = allocation_info;
		graphics.PreparePriorityAllocation(pooled_info, memory_class,
		                                   device_side ? memory_type : UINT32_MAX, game_buffer);
		auto result = static_cast<vk::Result>(vmaCreateBuffer(graphics.allocator, native_info,
		                                                      &pooled_info, &native_buffer,
		                                                      &m_allocation, &allocation_result));
		if (result != vk::Result::eSuccess && pooled_info.pool != nullptr && !moved) {
			// The pool could not grow; the default pools may still have room.
			pooled_info.pool = nullptr;
			result = static_cast<vk::Result>(vmaCreateBuffer(graphics.allocator, native_info,
			                                                 &pooled_info, &native_buffer,
			                                                 &m_allocation, &allocation_result));
		}
		return result;
	};
	auto result = allocate();
	if (result != vk::Result::eSuccess && want_mapping && !moved) {
		// No mappable device-local memory, or no budget left in it: an ordinary device buffer.
		allocation_info.flags &=
		    ~(VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
		allocation_info.requiredFlags = 0;
		if (rule == MemoryReclaim::Rule::DeviceOrNull) {
			allocation_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		}
		result = allocate();
	}
	if (result != vk::Result::eSuccess) {
		if (rule != MemoryReclaim::Rule::Any || moved) {
			return;
		}
		graphics.LogMemoryBudget();
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	if (device_side) {
		m_memory =
		    graphics.TrackAllocation(m_allocation, memory_class, pooled_info.pool != nullptr);
	}

	if (game_buffer && pooled_info.pool != nullptr) {
		VmaAllocationInfo2 info {};
		vmaGetAllocationInfo2(graphics.allocator, m_allocation, &info);
		const auto type =
		    graphics.physical_device_memory_properties.memoryTypes[info.allocationInfo.memoryType];
		if (info.dedicatedMemory == VK_FALSE &&
		    (type.propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
			m_memory_block      = reinterpret_cast<uint64_t>(info.allocationInfo.deviceMemory);
			m_memory_block_size = info.blockSize;
			m_memory_type       = info.allocationInfo.memoryType;
		}
	}

	m_buffer = native_buffer;
	vk::BufferDeviceAddressInfo address_info {};
	address_info.buffer = m_buffer;
	const auto address  = graphics.device.getBufferAddress(address_info);
	m_directory_handle  = graphics.device_addresses.Add(
	    address, size, cpu_address, DefaultFaultLabel(usage, cpu_address), scheduler.CurrentTick());
	if (with_bda) {
		m_device_address = address;
		EXIT_IF(m_device_address == 0);
	}

	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationMemoryProperties(graphics.allocator, m_allocation, &properties);
	m_coherent = (properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
	// Counted for the caches' buffers only: rings and staging may live in host memory by design.
	m_host_placed = usage == MemoryUsage::DeviceLocal && cpu_address != 0 &&
	                (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0;
	if (m_host_placed) {
		auto& totals = MemoryReclaim::Count();
		totals.host_buffers.fetch_add(1, std::memory_order_relaxed);
		totals.host_buffer_bytes.fetch_add(size, std::memory_order_relaxed);
	}
	if (allocation_result.pMappedData != nullptr) {
		m_mapped = {static_cast<uint8_t*>(allocation_result.pMappedData),
		            static_cast<size_t>(size)};
	}
}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, vk::Buffer handle,
               uint64_t size)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_buffer(handle), m_size(size) {
	EXIT_IF(handle == nullptr || size == 0);
}

Buffer::~Buffer() {
	DestroyHandle();
}

void Buffer::DestroyHandle() {
	if (m_buffer != nullptr) {
		if (m_host_placed) {
			MemoryReclaim::Count().host_buffer_bytes.fetch_sub(m_size, std::memory_order_relaxed);
			m_host_placed = false;
		}
		m_graphics->device_addresses.Remove(m_directory_handle, m_scheduler->CurrentTick());
		m_graphics->UntrackAllocation(m_memory, MemoryPriority::Class::Pinned);
		vmaDestroyBuffer(m_graphics->allocator, m_buffer, m_allocation);
		m_buffer     = nullptr;
		m_allocation = nullptr;
		m_memory     = nullptr;
	}
}

namespace {

[[nodiscard]] vk::Buffer CreateSparseHandle(GraphicContext& graphics, vk::BufferUsageFlags flags,
                                            uint64_t size) {
	EXIT_IF(!SparseBuffer::Supported(graphics) || size == 0);
	vk::BufferCreateInfo info {};
	info.flags =
	    vk::BufferCreateFlagBits::eSparseBinding | vk::BufferCreateFlagBits::eSparseResidency;
	info.size         = size;
	info.usage        = flags;
	vk::Buffer handle = nullptr;
	const auto result = graphics.device.createBuffer(&info, nullptr, &handle);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	return handle;
}

} // namespace

bool SparseBuffer::Supported(const GraphicContext& graphics) noexcept {
	return graphics.sparse_buffer_residency_enabled && graphics.allocator != nullptr;
}

SparseBuffer::SparseBuffer(GraphicContext& graphics, CommandScheduler& scheduler,
                           vk::BufferUsageFlags flags, uint64_t size)
    : Buffer(graphics, scheduler, CreateSparseHandle(graphics, flags, size), size) {
	vk::MemoryRequirements requirements {};
	graphics.device.getBufferMemoryRequirements(Handle(), &requirements);
	EXIT_IF(requirements.alignment == 0 || requirements.memoryTypeBits == 0);
	m_page_size        = requirements.alignment;
	m_memory_type_bits = requirements.memoryTypeBits;
	m_resident.assign(static_cast<size_t>((size + m_page_size - 1) / m_page_size), false);

	vk::CommandPoolCreateInfo pool_info {};
	pool_info.flags            = vk::CommandPoolCreateFlagBits::eTransient;
	pool_info.queueFamilyIndex = graphics.queue_family;
	EXIT_NOT_IMPLEMENTED(graphics.device.createCommandPool(&pool_info, nullptr, &m_command_pool) !=
	                     vk::Result::eSuccess);
	vk::SemaphoreTypeCreateInfo timeline_info {};
	timeline_info.semaphoreType = vk::SemaphoreType::eTimeline;
	timeline_info.initialValue  = 0;
	vk::SemaphoreCreateInfo semaphore_info {};
	semaphore_info.pNext = &timeline_info;
	EXIT_NOT_IMPLEMENTED(graphics.device.createSemaphore(&semaphore_info, nullptr, &m_timeline) !=
	                     vk::Result::eSuccess);
	EXIT_NOT_IMPLEMENTED(graphics.device.createSemaphore(&semaphore_info, nullptr,
	                                                     &m_fill_timeline) != vk::Result::eSuccess);
	// The first pages of the reserve, zeroed while the renderer starts.
	AllocateChunk();
}

SparseBuffer::~SparseBuffer() {
	auto& device = Graphics().device;
	// Fills and binds end before the memory they use is freed, and the buffer goes first.
	const std::array<vk::Semaphore, 2> semaphores {m_timeline, m_fill_timeline};
	const std::array<uint64_t, 2>      values {m_timeline_value, m_fill_value};
	vk::SemaphoreWaitInfo              wait {};
	wait.semaphoreCount = 2;
	wait.pSemaphores    = semaphores.data();
	wait.pValues        = values.data();
	EXIT_NOT_IMPLEMENTED(device.waitSemaphores(&wait, UINT64_MAX) != vk::Result::eSuccess);
	ReleaseFills(true);
	DestroyHandle();
	for (auto& chunk: m_chunks) {
		Graphics().UntrackAllocation(chunk.memory, MemoryPriority::Class::Pinned);
		vmaFreeMemory(Graphics().allocator, chunk.allocation);
	}
	device.destroySemaphore(m_timeline, nullptr);
	device.destroySemaphore(m_fill_timeline, nullptr);
	device.destroyCommandPool(m_command_pool, nullptr);
}

bool SparseBuffer::IsResident(uint64_t offset) const {
	EXIT_IF(offset >= Size());
	return m_resident[static_cast<size_t>(offset / m_page_size)];
}

void SparseBuffer::AllocateChunk() {
	auto&      graphics = Graphics();
	const auto bytes    = uint64_t {ChunkPages} * m_page_size;

	VkMemoryRequirements requirements {};
	requirements.size           = bytes;
	requirements.alignment      = m_page_size;
	requirements.memoryTypeBits = m_memory_type_bits;
	VmaAllocationCreateInfo info {};
	info.requiredFlags   = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	uint32_t memory_type = UINT32_MAX;
	if (vmaFindMemoryTypeIndex(graphics.allocator, m_memory_type_bits, &info, &memory_type) !=
	    VK_SUCCESS) {
		info.requiredFlags = 0;
		memory_type        = UINT32_MAX;
	}
	// Shaders read the pages without a cache lookup that could mark them used (as Buffer).
	auto pooled = info;
	graphics.PreparePriorityAllocation(pooled, MemoryPriority::Class::Pinned, memory_type);
	Chunk             chunk {};
	VmaAllocationInfo result_info {};
	auto result = vmaAllocateMemory(graphics.allocator, &requirements, &pooled, &chunk.allocation,
	                                &result_info);
	if (result != VK_SUCCESS && pooled.pool != nullptr) {
		pooled.pool = nullptr;
		result = vmaAllocateMemory(graphics.allocator, &requirements, &pooled, &chunk.allocation,
		                           &result_info);
	}
	if (result != VK_SUCCESS) {
		graphics.LogMemoryBudget();
	}
	EXIT_NOT_IMPLEMENTED(result != VK_SUCCESS);
	EXIT_IF(result_info.offset % m_page_size != 0);
	chunk.memory        = graphics.TrackAllocation(chunk.allocation, MemoryPriority::Class::Pinned,
	                                               pooled.pool != nullptr);
	chunk.device_memory = result_info.deviceMemory;
	chunk.memory_offset = result_info.offset;

	// Device memory starts with undefined contents: zero it through a buffer over the same
	// memory before any page of it is bound.
	VkBufferCreateInfo fill_info {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	fill_info.size       = bytes;
	fill_info.usage      = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	VkBuffer fill_buffer = VK_NULL_HANDLE;
	EXIT_NOT_IMPLEMENTED(vmaCreateAliasingBuffer(graphics.allocator, chunk.allocation, &fill_info,
	                                             &fill_buffer) != VK_SUCCESS);
	chunk.fill_buffer = fill_buffer;
	vk::CommandBufferAllocateInfo command_info {};
	command_info.commandPool        = m_command_pool;
	command_info.level              = vk::CommandBufferLevel::ePrimary;
	command_info.commandBufferCount = 1;
	EXIT_NOT_IMPLEMENTED(graphics.device.allocateCommandBuffers(
	                         &command_info, &chunk.fill_command) != vk::Result::eSuccess);
	vk::CommandBufferBeginInfo begin {};
	begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	EXIT_NOT_IMPLEMENTED(chunk.fill_command.begin(&begin) != vk::Result::eSuccess);
	chunk.fill_command.fillBuffer(chunk.fill_buffer, 0, bytes, 0);
	EXIT_NOT_IMPLEMENTED(chunk.fill_command.end() != vk::Result::eSuccess);
	vk::FenceCreateInfo fence_info {};
	EXIT_NOT_IMPLEMENTED(graphics.device.createFence(&fence_info, nullptr, &chunk.fill_fence) !=
	                     vk::Result::eSuccess);
	// Fills signal a timeline of their own, each after the previous fill: queue operations may
	// complete out of order, and a timeline must never be signaled below its current value (a
	// later fill completing first would otherwise also release a bind's waiters early).
	const auto                   previous_fill = m_fill_value;
	const vk::PipelineStageFlags fill_stage    = vk::PipelineStageFlagBits::eTransfer;
	chunk.zeroed_value                         = ++m_fill_value;
	vk::TimelineSemaphoreSubmitInfo timeline {};
	timeline.waitSemaphoreValueCount   = 1;
	timeline.pWaitSemaphoreValues      = &previous_fill;
	timeline.signalSemaphoreValueCount = 1;
	timeline.pSignalSemaphoreValues    = &chunk.zeroed_value;
	vk::SubmitInfo submit {};
	submit.pNext                = &timeline;
	submit.waitSemaphoreCount   = 1;
	submit.pWaitSemaphores      = &m_fill_timeline;
	submit.pWaitDstStageMask    = &fill_stage;
	submit.commandBufferCount   = 1;
	submit.pCommandBuffers      = &chunk.fill_command;
	submit.signalSemaphoreCount = 1;
	submit.pSignalSemaphores    = &m_fill_timeline;
	{
		// Unordered with the schedulers' submissions: no other command uses this memory yet.
		Common::LockGuard lock(graphics.queue_mutex);
		EXIT_NOT_IMPLEMENTED(graphics.queue.submit(1, &submit, chunk.fill_fence) !=
		                     vk::Result::eSuccess);
	}
	m_chunks.push_back(chunk);
}

void SparseBuffer::ReleaseFills(bool wait) {
	auto& device = Graphics().device;
	for (auto& chunk: m_chunks) {
		if (chunk.fill_fence == nullptr) {
			continue;
		}
		if (wait) {
			EXIT_NOT_IMPLEMENTED(device.waitForFences(1, &chunk.fill_fence, VK_TRUE, UINT64_MAX) !=
			                     vk::Result::eSuccess);
		} else if (device.getFenceStatus(chunk.fill_fence) != vk::Result::eSuccess) {
			continue;
		}
		device.destroyFence(chunk.fill_fence, nullptr);
		device.freeCommandBuffers(m_command_pool, 1, &chunk.fill_command);
		device.destroyBuffer(chunk.fill_buffer, nullptr);
		chunk.fill_fence   = nullptr;
		chunk.fill_command = nullptr;
		chunk.fill_buffer  = nullptr;
	}
}

void SparseBuffer::MakeResident(uint64_t offset, uint64_t size) {
	if (size == 0) {
		return;
	}
	EXIT_IF(offset >= Size() || size > Size() - offset);
	const auto                        first = offset / m_page_size;
	const auto                        last  = (offset + size - 1) / m_page_size;
	std::vector<vk::SparseMemoryBind> binds;
	uint64_t                          zeroed_value = 0;
	size_t                            chunk_index  = 0;
	for (auto page = first; page <= last; ++page) {
		if (m_resident[static_cast<size_t>(page)]) {
			continue;
		}
		// Chunks fill in order: only the last one or two have free pages.
		while (chunk_index < m_chunks.size() && m_chunks[chunk_index].used_pages == ChunkPages) {
			++chunk_index;
		}
		if (chunk_index == m_chunks.size()) {
			AllocateChunk();
		}
		auto&                chunk = m_chunks[chunk_index];
		vk::SparseMemoryBind bind {};
		bind.resourceOffset = page * m_page_size;
		bind.size           = std::min(m_page_size, Size() - bind.resourceOffset);
		bind.memory         = chunk.device_memory;
		bind.memoryOffset   = chunk.memory_offset + uint64_t {chunk.used_pages} * m_page_size;
		binds.push_back(bind);
		zeroed_value = std::max(zeroed_value, chunk.zeroed_value);
		++chunk.used_pages;
		m_resident[static_cast<size_t>(page)] = true;
		++m_resident_pages;
	}
	if (binds.empty()) {
		return;
	}
	auto&                          graphics = Graphics();
	vk::SparseBufferMemoryBindInfo buffer_bind {};
	buffer_bind.buffer                          = Handle();
	buffer_bind.bindCount                       = static_cast<uint32_t>(binds.size());
	buffer_bind.pBinds                          = binds.data();
	// A bind waits for the fills of its pages and for the previous bind, so that the binds
	// timeline only moves forward and its value N means every bind up to N is done.
	const std::array<vk::Semaphore, 2> wait_semaphores {m_fill_timeline, m_timeline};
	const std::array<uint64_t, 2>      wait_values {zeroed_value, m_timeline_value};
	m_last_bind_waits = {
	    {{wait_semaphores[0], wait_values[0]}, {wait_semaphores[1], wait_values[1]}}};
	const auto                      bound_value = ++m_timeline_value;
	vk::TimelineSemaphoreSubmitInfo timeline {};
	timeline.waitSemaphoreValueCount   = static_cast<uint32_t>(wait_values.size());
	timeline.pWaitSemaphoreValues      = wait_values.data();
	timeline.signalSemaphoreValueCount = 1;
	timeline.pSignalSemaphoreValues    = &bound_value;
	vk::BindSparseInfo info {};
	info.pNext                = &timeline;
	info.waitSemaphoreCount   = static_cast<uint32_t>(wait_semaphores.size());
	info.pWaitSemaphores      = wait_semaphores.data();
	info.bufferBindCount      = 1;
	info.pBufferBinds         = &buffer_bind;
	info.signalSemaphoreCount = 1;
	info.pSignalSemaphores    = &m_timeline;
	{
		Common::LockGuard lock(graphics.queue_mutex);
		EXIT_NOT_IMPLEMENTED(graphics.queue.bindSparse(1, &info, nullptr) != vk::Result::eSuccess);
	}
	// Commands recorded from now on may use the pages: their submission waits for the bind.
	Scheduler().WaitBeforeNextSubmit(m_timeline, bound_value);
	++m_binds;

	// Keep zeroed pages ready, so that a bind never waits for a fill behind queued work.
	ReleaseFills(false);
	uint64_t free_pages = 0;
	for (const auto& chunk: m_chunks) {
		free_pages += ChunkPages - chunk.used_pages;
	}
	if (free_pages < ReservePages) {
		AllocateChunk();
		LOGF("SparseBuffer 0x%016" PRIx64 ": %" PRIu64 " KiB of %" PRIu64 " MiB bound in %" PRIu64
		     " binds, %" PRIu64 " KiB allocated\n",
		     reinterpret_cast<uint64_t>(static_cast<VkBuffer>(Handle())), ResidentBytes() >> 10u,
		     Size() >> 20u, m_binds, AllocatedBytes() >> 10u);
	}
}

void Buffer::SetFaultLabel(const char* label) {
	m_graphics->device_addresses.SetLabel(m_directory_handle, label);
}

void Buffer::Flush(uint64_t offset, uint64_t size) {
	EXIT_IF(m_mapped.empty() || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaFlushAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

void Buffer::ReadMapped(uint64_t offset, uint64_t size, void* destination) const {
	EXIT_IF(!IsHostReadable() || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaInvalidateAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
	const auto* source = m_mapped.data() + offset;
	auto*       target = static_cast<uint8_t*>(destination);
	// Streaming loads may be served from fill buffers that predate the GPU's write: the fence
	// orders them after every earlier load and store, so they observe the completed write.
	_mm_mfence();
	const auto lead =
	    std::min<uint64_t>(size, (16u - reinterpret_cast<uintptr_t>(source) % 16u) % 16u);
	ReadMappedEdge(source, lead, target);
	uint64_t done = lead;
	for (; done + 16 <= size; done += 16) {
		const auto value =
		    _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(source + done)));
		_mm_storeu_si128(reinterpret_cast<__m128i*>(target + done), value);
	}
	ReadMappedEdge(source + done, size - done, target + done);
}

void Buffer::ReadMappedEdge(const uint8_t* source, uint64_t size, uint8_t* target) const {
	if (size == 0) {
		return;
	}
	// A plain load of write-combined memory is a bus read of its own, far slower than a streaming
	// load, and readbacks often take islands shorter than a word: read the 16-byte words that hold
	// the bytes with streaming loads where those words lie inside the mapping.
	const auto first = reinterpret_cast<uintptr_t>(source) & ~uintptr_t {15};
	const auto last  = (reinterpret_cast<uintptr_t>(source + size - 1) & ~uintptr_t {15}) + 16;
	if (first < reinterpret_cast<uintptr_t>(m_mapped.data()) ||
	    last > reinterpret_cast<uintptr_t>(m_mapped.data() + m_mapped.size())) {
		std::memcpy(target, source, static_cast<size_t>(size));
		return;
	}
	for (auto word = first; word < last; word += 16) {
		alignas(16) uint8_t scratch[16];
		_mm_store_si128(reinterpret_cast<__m128i*>(scratch),
		                _mm_stream_load_si128(reinterpret_cast<__m128i*>(word)));
		const auto begin = std::max(word, reinterpret_cast<uintptr_t>(source));
		const auto end   = std::min(word + 16, reinterpret_cast<uintptr_t>(source + size));
		std::memcpy(target + (begin - reinterpret_cast<uintptr_t>(source)),
		            scratch + (begin - word), static_cast<size_t>(end - begin));
	}
}

void Buffer::Invalidate(uint64_t offset, uint64_t size) {
	EXIT_IF(m_usage != MemoryUsage::Download || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaInvalidateAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

vk::BufferMemoryBarrier Buffer::Barrier(uint64_t offset, uint64_t size, vk::AccessFlags source,
                                        vk::AccessFlags destination) const {
	if (Handle() == nullptr || size == 0 || offset > Size() || size > Size() - offset) {
		EXIT("Buffer: invalid DMA barrier, handle=%p offset=0x%016" PRIx64 " size=0x%016" PRIx64
		     " capacity=0x%016" PRIx64 "\n",
		     static_cast<const void*>(Handle()), offset, size, Size());
	}
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask       = source;
	barrier.dstAccessMask       = destination;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = Handle();
	barrier.offset              = offset;
	barrier.size                = size;
	return barrier;
}

void Buffer::CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
                      uint64_t destination_offset, uint64_t size) {
	if (size == 0 || source_offset > source.Size() || size > source.Size() - source_offset ||
	    destination_offset > Size() || size > Size() - destination_offset) {
		EXIT("Buffer: invalid copy range\n");
	}
	if (source.Handle() == Handle() && source_offset < destination_offset + size &&
	    destination_offset < source_offset + size) {
		EXIT("Buffer: overlapping self-copy\n");
	}
	command.EndRendering();
	const vk::BufferMemoryBarrier before[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eMemoryWrite,
	                   vk::AccessFlagBits::eTransferRead),
	    Barrier(destination_offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite),
	};
	const auto native = command.Handle();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 2, before, 0, nullptr);
	const vk::BufferCopy copy {source_offset, destination_offset, size};
	native.copyBuffer(source.Handle(), Handle(), 1, &copy);
	const vk::BufferMemoryBarrier after[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eTransferRead, LaterAccess),
	    Barrier(destination_offset, size, vk::AccessFlagBits::eTransferWrite, LaterAccess),
	};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 2, after, 0, nullptr);
}

void Buffer::Fill(uint64_t offset, uint64_t size, uint32_t value) {
	if (((offset | size) & 3u) != 0) {
		EXIT("Buffer: fill range must be dword aligned\n");
	}
	auto& command = Scheduler().Current();
	command.EndRendering();
	const auto before = Barrier(offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite);
	const auto native = command.Handle();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 1, &before, 0, nullptr);
	native.fillBuffer(Handle(), offset, size, value);
	const auto after = Barrier(offset, size, vk::AccessFlagBits::eTransferWrite, LaterAccess);
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
}

StreamBuffer::StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
                           uint64_t size)
    : Buffer(graphics, scheduler, usage, 0,
             AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size),
      m_current_watches(WATCHES_INITIAL_RESERVE), m_previous_watches(WATCHES_INITIAL_RESERVE) {}

bool StreamBuffer::NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
                                        uint64_t& alignment) {
	if (coherent) {
		return true;
	}
	if (!AlignUp(size, atom, size)) {
		return false;
	}
	const auto divisor = std::gcd(alignment, atom);
	if (alignment != 0 && alignment / divisor > UINT64_MAX / atom) {
		return false;
	}
	alignment = alignment == 0 ? atom : alignment / divisor * atom;
	return true;
}

std::pair<uint8_t*, uint64_t> StreamBuffer::Map(uint64_t size, uint64_t alignment,
                                                bool allow_wait) {
	if (Mapped().empty()) {
		return {nullptr, 0};
	}
	uint64_t   mapped_size = size;
	const auto atom        = Graphics().physical_device_properties.limits.nonCoherentAtomSize;
	if (!NormalizeReservation(IsCoherent(), atom, mapped_size, alignment)) {
		return {nullptr, 0};
	}
	if (mapped_size > Size()) {
		return {nullptr, 0};
	}

	uint64_t aligned_offset = 0;
	if (!AlignUp(m_offset, alignment, aligned_offset)) {
		return {nullptr, 0};
	}

	const bool wrap = aligned_offset > Size() - mapped_size;
	if (wrap) {
		aligned_offset = 0;
	}

	auto wait_cursor = wrap ? size_t {0} : m_wait_cursor;
	auto wait_bound  = wrap ? uint64_t {0} : m_wait_bound;
	auto invalidation_mark =
	    wrap ? std::optional<size_t> {m_current_watch_cursor} : m_invalidation_mark;
	auto& pending_watches = wrap ? m_current_watches : m_previous_watches;
	if (!WaitPendingOperations(pending_watches, invalidation_mark, aligned_offset + mapped_size,
	                           allow_wait, wait_cursor, wait_bound)) {
		return {nullptr, 0};
	}

	if (wrap) {
		m_invalidation_mark    = invalidation_mark;
		m_current_watch_cursor = 0;
		std::swap(m_previous_watches, m_current_watches);
		m_lap_start += Size();
	}
	m_wait_cursor = wait_cursor;
	m_wait_bound  = wait_bound;
	m_offset      = aligned_offset;
	m_mapped_size = mapped_size;
	return {Mapped().data() + m_offset, m_offset};
}

void StreamBuffer::Commit() {
	if (Usage() != MemoryUsage::Download && m_mapped_size != 0) {
		Flush(m_offset, m_mapped_size);
	}

	m_offset += m_mapped_size;
	const auto tick = Scheduler().CurrentTick();
	if (m_current_watch_cursor != 0 && m_current_watches[m_current_watch_cursor - 1].tick == tick) {
		m_current_watches[m_current_watch_cursor - 1].upper_bound = m_offset;
		return;
	}
	if (m_current_watch_cursor + 1 >= m_current_watches.size()) {
		m_current_watches.resize(m_current_watches.size() + WATCHES_RESERVE_CHUNK);
	}
	auto& watch       = m_current_watches[m_current_watch_cursor++];
	watch.upper_bound = m_offset;
	watch.tick        = tick;
}

StreamBuffer::Download StreamBuffer::MapDownload(uint64_t size, uint64_t alignment,
                                                 MemoryReclaim::Rule rule) {
	if (const auto [mapped, offset] = Map(size, alignment); mapped != nullptr) {
		Commit();
		return {this, mapped, offset, nullptr};
	}
	auto owner = std::make_unique<Buffer>(Graphics(), Scheduler(), Usage(), 0, AllFlags, size,
	                                      false, rule);
	if (owner->Handle() == nullptr) {
		return {nullptr, nullptr, 0, nullptr};
	}
	return {owner.get(), owner->Mapped().data(), 0, std::move(owner)};
}

uint64_t StreamBuffer::Copy(const void* source, uint64_t size, uint64_t alignment) {
	EXIT_IF(source == nullptr);
	const auto [data, offset] = Map(size, alignment);
	EXIT_IF(data == nullptr);
	std::memcpy(data, source, static_cast<size_t>(size));
	Commit();
	return offset;
}

bool StreamBuffer::WaitPendingOperations(const std::vector<Watch>& watches,
                                         std::optional<size_t>     invalidation_mark,
                                         uint64_t requested_upper_bound, bool allow_wait,
                                         size_t& wait_cursor, uint64_t& wait_bound) {
	if (!invalidation_mark.has_value()) {
		return true;
	}
	while (requested_upper_bound > wait_bound && wait_cursor < *invalidation_mark) {
		const auto& watch = watches[wait_cursor];
		if (!Scheduler().IsFree(watch.tick) && !allow_wait) {
			return false;
		}
		const Common::GpuTiming::SyncScope sync_reason(Common::GpuTiming::SyncReason::StreamWrap);
		Scheduler().Wait(watch.tick);
		if (Usage() == MemoryUsage::Download) {
			Scheduler().WaitPriorityOperations(watch.tick);
		}
		wait_bound = watch.upper_bound;
		++wait_cursor;
	}
	return true;
}

} // namespace Libs::Graphics
