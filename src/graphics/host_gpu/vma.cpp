#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/deviceFault.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <fmt/format.h>
#include <span>
#include <string>
#include <thread>

namespace Libs::Graphics {

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	// Destruction through the dispatcher, so that it keeps its place behind queued Vulkan
	// recording calls (vulkanRecording.h).
	functions.vkFreeMemory    = VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory;
	functions.vkDestroyBuffer = VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyBuffer;
	functions.vkDestroyImage  = VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyImage;

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.preferredLargeHeapBlockSize = MemoryBudget::AllocatorBlockSize;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}
	if (memory_priority_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_PRIORITY_BIT;
	}

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	DestroyRecycledImages();
	for (auto& pool: priority_pools) {
		if (pool != nullptr) {
			vmaDestroyPool(allocator, pool);
			pool = nullptr;
		}
	}
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

static void NoteHostImageFreed(bool host_placed, uint64_t bytes) {
	if (host_placed) {
		MemoryReclaim::Count().host_image_bytes.fetch_sub(bytes, std::memory_order_relaxed);
	}
}

void GraphicContext::DestroyRecycledImages() {
	std::scoped_lock lock(recycled_images_mutex);
	for (const auto& recycled: recycled_images) {
		NoteHostImageFreed(recycled.host_placed, recycled.bytes);
		UntrackAllocation(recycled.memory, recycled.memory_class);
		vmaDestroyImage(allocator, recycled.image, recycled.allocation);
	}
	recycled_images.clear();
	recycled_image_bytes = 0;
}

uint64_t GraphicContext::TrimRecycledImages(uint64_t bytes) {
	std::scoped_lock lock(recycled_images_mutex);
	uint64_t         freed = 0;
	size_t           count = 0;
	for (; count < recycled_images.size() && freed < bytes; count++) {
		const auto& recycled = recycled_images[count];
		NoteHostImageFreed(recycled.host_placed, recycled.bytes);
		UntrackAllocation(recycled.memory, recycled.memory_class);
		vmaDestroyImage(allocator, recycled.image, recycled.allocation);
		freed += recycled.bytes;
	}
	recycled_images.erase(recycled_images.begin(),
	                      recycled_images.begin() + static_cast<ptrdiff_t>(count));
	recycled_image_bytes -= freed;
	return freed;
}

void GraphicContext::PreparePriorityAllocation(VmaAllocationCreateInfo& info,
                                               MemoryPriority::Class    memory_class,
                                               uint32_t                 memory_type) {
	if (!memory_priority_enabled) {
		return;
	}
	// Only dedicated allocations use it; the others take the priority of their block.
	info.priority = MemoryPriority::Value(MemoryPriority::InUse(memory_class));
	if (memory_class == MemoryPriority::Class::Cache || memory_type >= VK_MAX_MEMORY_TYPES) {
		return;
	}
	std::scoped_lock lock(priority_pools_mutex);
	auto&            pool = priority_pools[memory_type];
	if (pool == nullptr) {
		VmaPoolCreateInfo pool_info {};
		pool_info.memoryTypeIndex = memory_type;
		pool_info.priority        = MemoryPriority::Value(MemoryPriority::Level::High);
		const auto result = static_cast<vk::Result>(vmaCreatePool(allocator, &pool_info, &pool));
		if (result != vk::Result::eSuccess) {
			LOGF("vmaCreatePool failed for memory type %u: %s\n", memory_type,
			     vk::to_string(result).c_str());
			pool = nullptr;
			return;
		}
	}
	info.pool = pool;
}

MemoryPriority::Object* GraphicContext::TrackAllocation(VmaAllocation         allocation,
                                                        MemoryPriority::Class memory_class,
                                                        bool                  pooled) {
	if (!pageable_memory_enabled || allocation == nullptr) {
		return nullptr;
	}
	VmaAllocationInfo2 info {};
	vmaGetAllocationInfo2(allocator, allocation, &info);
	const auto type = info.allocationInfo.memoryType;
	if (type >= physical_device_memory_properties.memoryTypeCount ||
	    !(physical_device_memory_properties.memoryTypes[type].propertyFlags &
	      vk::MemoryPropertyFlagBits::eDeviceLocal)) {
		return nullptr;
	}
	// The priority the memory object was created with: the pool's, the one passed for a
	// dedicated allocation, or the default pools' 0.5.
	const auto initial = pooled || info.dedicatedMemory != VK_FALSE
	                         ? MemoryPriority::InUse(memory_class)
	                         : MemoryPriority::Level::Normal;
	return memory_priority.Acquire(reinterpret_cast<uint64_t>(info.allocationInfo.deviceMemory),
	                               info.blockSize, memory_class, initial);
}

void GraphicContext::UntrackAllocation(MemoryPriority::Object* object,
                                       MemoryPriority::Class   memory_class) {
	memory_priority.Release(object, memory_class, [this](uint64_t memory, float priority) {
		SetMemoryPriority(memory, priority);
	});
}

void GraphicContext::SetMemoryPriority(uint64_t memory, float priority) const {
	device.setMemoryPriorityEXT(vk::DeviceMemory(reinterpret_cast<VkDeviceMemory>(memory)),
	                            priority);
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

// The device fault record (VK_EXT_device_fault) as log lines.
static void WriteDeviceFaultRecord(const GraphicContext& graphics) {
	if (!graphics.device_fault_enabled) {
		Log::WriteToConsoleAndLog("Device fault: no record (VK_EXT_device_fault unavailable)\n");
		return;
	}
	const auto&              device = graphics.device;
	vk::DeviceFaultCountsEXT counts {};
	auto                     query = device.getFaultInfoEXT(&counts, nullptr);
	if (query != vk::Result::eSuccess) {
		Log::WriteToConsoleAndLog("Device fault: no record (" + vk::to_string(query) + ")\n");
		return;
	}
	const uint32_t address_count = counts.addressInfoCount;
	const uint32_t vendor_count  = counts.vendorInfoCount;
	std::array<vk::DeviceFaultAddressInfoEXT, DeviceFault::MaxAddressInfos> addresses {};
	std::array<vk::DeviceFaultVendorInfoEXT, DeviceFault::MaxVendorInfos>   vendors {};
	counts.addressInfoCount = std::min(address_count, DeviceFault::MaxAddressInfos);
	counts.vendorInfoCount  = std::min(vendor_count, DeviceFault::MaxVendorInfos);
	counts.vendorBinarySize = 0;
	vk::DeviceFaultInfoEXT info {};
	info.pAddressInfos = addresses.data();
	info.pVendorInfos  = vendors.data();
	query              = device.getFaultInfoEXT(&counts, &info);
	if (query != vk::Result::eSuccess && query != vk::Result::eIncomplete) {
		Log::WriteToConsoleAndLog("Device fault: no record (" + vk::to_string(query) + ")\n");
		return;
	}
	std::array<DeviceFault::AddressInfo, DeviceFault::MaxAddressInfos> address_infos {};
	std::array<DeviceFault::VendorInfo, DeviceFault::MaxVendorInfos>   vendor_infos {};
	for (uint32_t i = 0; i < counts.addressInfoCount; i++) {
		address_infos[i] = {.type      = static_cast<uint32_t>(addresses[i].addressType),
		                    .address   = addresses[i].reportedAddress,
		                    .precision = addresses[i].addressPrecision};
	}
	for (uint32_t i = 0; i < counts.vendorInfoCount; i++) {
		vendor_infos[i] = {.description = {vendors[i].description.data(), VK_MAX_DESCRIPTION_SIZE},
		                   .code        = vendors[i].vendorFaultCode,
		                   .data        = vendors[i].vendorFaultData};
	}
	Log::WriteToConsoleAndLog(
	    DeviceFault::Format({.description   = {info.description.data(), VK_MAX_DESCRIPTION_SIZE},
	                         .address_count = address_count,
	                         .vendor_count  = vendor_count,
	                         .addresses = std::span(address_infos).first(counts.addressInfoCount),
	                         .vendors   = std::span(vendor_infos).first(counts.vendorInfoCount)}));
	// What our own buffers say about each invalid-access address (no lock taken).
	const auto objects = graphics.device_addresses.DescribeFaults(
	    std::span(address_infos).first(counts.addressInfoCount));
	if (!objects.empty()) {
		Log::WriteToConsoleAndLog(objects);
	}
}

void GraphicContext::RegisterLostWorkReport(LostWorkReport report, const void* object) const {
	std::scoped_lock lock(lost_work_mutex);
	for (auto& reporter: lost_work_reporters) {
		if (reporter.object == nullptr) {
			reporter = {report, object};
			return;
		}
	}
}

void GraphicContext::UnregisterLostWorkReport(const void* object) const {
	std::scoped_lock lock(lost_work_mutex);
	for (auto& reporter: lost_work_reporters) {
		if (reporter.object == object) {
			reporter = {};
		}
	}
}

void GraphicContext::ReportLostDevice(vk::Result result) const {
	if (result != vk::Result::eErrorDeviceLost || device == nullptr) {
		return;
	}
	// 0: not reported, 1: a thread is writing the report, 2: written.
	static std::atomic<int> state {0};
	int                     expected = 0;
	if (!state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
		// Another thread found the loss first: let it finish before this one exits.
		for (int i = 0; i < 200 && state.load(std::memory_order_acquire) != 2; i++) {
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
		}
		return;
	}
	WriteDeviceFaultRecord(*this);
	// The last checkpoint each pipeline stage passed on the queue (at most one per stage).
	constexpr uint32_t                                 MaxCheckpoints = 32;
	std::array<vk::CheckpointDataNV, MaxCheckpoints>   checkpoint_data {};
	std::array<std::string, MaxCheckpoints>            stage_names;
	std::array<CommandLog::Checkpoint, MaxCheckpoints> checkpoints {};
	uint32_t                                           checkpoint_count = 0;
	if (diagnostic_checkpoints_enabled && queue != nullptr) {
		checkpoint_count = MaxCheckpoints;
		queue.getCheckpointDataNV(&checkpoint_count, checkpoint_data.data());
		checkpoint_count = std::min(checkpoint_count, MaxCheckpoints);
		for (uint32_t i = 0; i < checkpoint_count; i++) {
			stage_names[i] = vk::to_string(checkpoint_data[i].stage);
			checkpoints[i] = {
			    .stage  = stage_names[i],
			    .marker = reinterpret_cast<uintptr_t>(checkpoint_data[i].pCheckpointMarker)};
		}
	}
	std::array<LostWorkReporter, LostWorkReporterLimit> reporters {};
	{
		std::scoped_lock lock(lost_work_mutex);
		reporters = lost_work_reporters;
	}
	for (const auto& reporter: reporters) {
		if (reporter.object != nullptr) {
			reporter.report(reporter.object, std::span(checkpoints).first(checkpoint_count));
		}
	}
	state.store(2, std::memory_order_release);
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += MemoryBudget::KnownUsage(budgets[heap].usage,
			                                  budgets[heap].statistics.blockBytes);
		}
	}
	return usage;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

GraphicContext::MemoryHeaps GraphicContext::SampleMemoryHeaps() const {
	MemoryHeaps heaps;
	const bool  discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	if (!CanReportMemoryUsage() || allocator == nullptr || !discrete) {
		return heaps;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		auto& state = device_local ? heaps.device : heaps.host;
		state.budget += budgets[heap].budget;
		state.usage += MemoryBudget::KnownUsage(budgets[heap].usage,
		                                        budgets[heap].statistics.blockBytes);
		state.blocks += budgets[heap].statistics.blockBytes;
		state.allocations += budgets[heap].statistics.allocationBytes;
	}
	return heaps;
}

void GraphicContext::MonitorMemoryBudget() {
	if (allocator == nullptr) {
		return;
	}
	if (pageable_memory_enabled) {
		memory_priority.Tick(
		    [this](uint64_t memory, float priority) { SetMemoryPriority(memory, priority); });
	}
	if (!CanReportMemoryUsage()) {
		return;
	}
	vmaSetCurrentFrameIndex(allocator, ++memory_budget_frame);
	const auto heaps = SampleMemoryHeaps();
	if (heaps.device.budget == 0) {
		return;
	}
	const auto now_ms =
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                              std::chrono::steady_clock::now().time_since_epoch())
	                              .count());
	const auto priorities = memory_priority.GetStats();
	const auto low        = priorities.bytes[static_cast<size_t>(MemoryPriority::Level::Low)];
	const auto report     = memory_budget_monitor.Sample(heaps.device, heaps.host, now_ms, low);
	if (report == MemoryBudget::Monitor::Report::None) {
		return;
	}
	using MemoryBudget::MiB;
	const auto& device = heaps.device;
	LOGF("%sGPU memory: device %" PRIu64 " of %" PRIu64 " MiB budget, driver %" PRIu64
	     " MiB, caches %" PRIu64 " MiB (limit %" PRIu64 ", unused in blocks %" PRIu64
	     " MiB); driver memory in the host heap %" PRIu64 " MiB\n",
	     report == MemoryBudget::Monitor::Report::OverBudget
	         ? "Warning: device memory over budget (the OS pages it over the bus; expect low frame "
	           "rates). "
	     : report == MemoryBudget::Monitor::Report::WithinBudget
	         ? "Device memory back within budget. "
	     : report == MemoryBudget::Monitor::Report::Demoted
	         ? "Warning: driver memory grew in the host heap (demoted from device memory?). "
	         : "",
	     device.usage / MiB, device.budget / MiB, MemoryBudget::DriverUsage(device) / MiB,
	     device.blocks / MiB, MemoryBudget::CacheLimit(device) / MiB,
	     MemoryBudget::UnusedInBlocks(device) / MiB, MemoryBudget::DriverUsage(heaps.host) / MiB);
	if (pageable_memory_enabled) {
		LOGF("GPU memory priorities: high %" PRIu64 " MiB, normal %" PRIu64 " MiB, low %" PRIu64
		     " MiB in %zu memory objects, %" PRIu64 " changes\n",
		     priorities.bytes[static_cast<size_t>(MemoryPriority::Level::High)] / MiB,
		     priorities.bytes[static_cast<size_t>(MemoryPriority::Level::Normal)] / MiB, low / MiB,
		     memory_priority.ObjectCount(), priorities.changes);
	}
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

MemoryBudget::LiveMarks GraphicContext::UpdateCacheMarks() {
	const auto budget = GetTotalMemoryBudget();
	const auto now_ms =
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                              std::chrono::steady_clock::now().time_since_epoch())
	                              .count());
	std::scoped_lock lock(cache_marks_mutex);
	// No budget before the allocator exists: the caches keep their initial marks.
	if (budget != 0) {
		(void)cache_marks.Update(budget, now_ms);
	}
	return cache_marks;
}

VmaAllocationCreateFlags GraphicContext::BudgetFlags(uint64_t size) const {
	if (size == 0) {
		return 0;
	}
	// Not VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT: VMA honours it only for allocations that ask
	// for dedicated memory. The others fall back to a dedicated one, whatever the budget says.
	const auto device = SampleMemoryHeaps().device;
	return MemoryReclaim::FitsBudget(size, device.usage, device.budget)
	           ? 0
	           : VMA_ALLOCATION_CREATE_NEVER_ALLOCATE_BIT;
}

void GraphicContext::LogImageAllocationFailure(const vk::ImageCreateInfo& image_info) const {
	vk::Image  probe;
	const auto created = device.createImage(&image_info, nullptr, &probe);
	auto       line    = fmt::format(
	    "Image without memory: {}x{}x{} {}, {} levels, {} layers, usage 0x{:x}, flags 0x{:x}: "
	    "vkCreateImage {}",
	    image_info.extent.width, image_info.extent.height, image_info.extent.depth,
	    vk::to_string(image_info.format), image_info.mipLevels, image_info.arrayLayers,
	    static_cast<vk::ImageUsageFlags::MaskType>(image_info.usage),
	    static_cast<vk::ImageCreateFlags::MaskType>(image_info.flags), vk::to_string(created));
	if (created != vk::Result::eSuccess) {
		LOGF("%s\n", line.c_str());
		return;
	}
	vk::ImageMemoryRequirementsInfo2 query {};
	query.image = probe;
	vk::MemoryDedicatedRequirements dedicated {};
	vk::MemoryRequirements2         requirements {};
	requirements.pNext = &dedicated;
	device.getImageMemoryRequirements2(&query, &requirements);
	const auto& memory = requirements.memoryRequirements;
	line += fmt::format(", {} KiB, memory type bits 0x{:x}, dedicated memory {}; vkAllocateMemory:",
	                    memory.size >> 10u, memory.memoryTypeBits,
	                    dedicated.requiresDedicatedAllocation  ? "required"
	                    : dedicated.prefersDedicatedAllocation ? "preferred"
	                                                           : "not needed");
	for (uint32_t type = 0; type < physical_device_memory_properties.memoryTypeCount; type++) {
		if ((memory.memoryTypeBits & (1u << type)) == 0) {
			continue;
		}
		vk::MemoryDedicatedAllocateInfo dedicated_info {};
		dedicated_info.image = probe;
		vk::MemoryAllocateInfo allocate {};
		allocate.pNext           = &dedicated_info;
		allocate.allocationSize  = memory.size;
		allocate.memoryTypeIndex = type;
		vk::DeviceMemory block;
		const auto       result = device.allocateMemory(&allocate, nullptr, &block);
		if (result == vk::Result::eSuccess) {
			device.freeMemory(block);
		}
		line += fmt::format(
		    " type {} (heap {}, {}) {}{}", type,
		    physical_device_memory_properties.memoryTypes[type].heapIndex,
		    vk::to_string(physical_device_memory_properties.memoryTypes[type].propertyFlags),
		    vk::to_string(result), type + 1 < 32 && (memory.memoryTypeBits >> (type + 1)) != 0
		                               ? ","
		                               : "");
	}
	device.destroyImage(probe);
	LOGF("%s\n", line.c_str());
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image,
                                 MemoryPriority::Class memory_class, MemoryReclaim::Rule rule) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	{
		std::scoped_lock lock(recycled_images_mutex);
		const auto       recycled = std::find_if(
		    recycled_images.begin(), recycled_images.end(), [&](const RecycledImage& candidate) {
			    return candidate.memory_class == memory_class && candidate.info == image_info;
		    });
		if (recycled != recycled_images.end()) {
			image.image      = recycled->image;
			image.allocation = recycled->allocation;
			image.memory     = recycled->memory;
			image.host_placed = recycled->host_placed;
			recycled_image_bytes -= recycled->bytes;
			recycled_images.erase(recycled);
		}
	}
	if (image.image == nullptr) {
		const auto native_info = static_cast<const vk::ImageCreateInfo::NativeType*>(image_info);
		// Refused past the budget instead of paged by the OS: the caller frees idle images first.
		VkDeviceSize budgeted_size = 0;
		if (rule == MemoryReclaim::Rule::DeviceOrNull &&
		    memory_reclaim == MemoryReclaim::Mode::Budget) {
			vk::DeviceImageMemoryRequirements query {};
			query.pCreateInfo = &image_info;
			vk::MemoryRequirements2 requirements {};
			device.getImageMemoryRequirements(&query, &requirements);
			budgeted_size = requirements.memoryRequirements.size;
		}
		const auto create = [&](VkMemoryPropertyFlags required, bool pooled) {
			VmaAllocationCreateInfo alloc_info {};
			alloc_info.flags          = BudgetFlags(budgeted_size);
			alloc_info.requiredFlags  = required;
			alloc_info.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
			uint32_t memory_type      = UINT32_MAX;
			if (pooled && memory_priority_enabled && memory_class != MemoryPriority::Class::Cache &&
			    vmaFindMemoryTypeIndexForImageInfo(allocator, native_info, &alloc_info,
			                                       &memory_type) != VK_SUCCESS) {
				memory_type = UINT32_MAX;
			}
			PreparePriorityAllocation(alloc_info, memory_class, pooled ? memory_type : UINT32_MAX);

			vk::Image::CType native_image = VK_NULL_HANDLE;
			const auto       result       = static_cast<vk::Result>(vmaCreateImage(
			    allocator, native_info, &alloc_info, &native_image, &image.allocation, nullptr));
			image.image                   = native_image;
			if (result != vk::Result::eSuccess) {
				return false;
			}
			image.memory =
			    TrackAllocation(image.allocation, memory_class, alloc_info.pool != nullptr);
			return true;
		};
		bool created = create(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
		if (!created) {
			// Device memory is exhausted. The recycled backings are the only memory freed
			// right away; next, any memory type the image supports (system memory over the bus)
			// keeps the title running while the caches release what they no longer use.
			DestroyRecycledImages();
			created = create(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
			if (!created && rule == MemoryReclaim::Rule::DeviceOrNull) {
				return false;
			}
			if (!created) {
				created          = create(0, false);
				const auto count = created ? ++image_fallback_count : uint64_t {0};
				if (created) {
					VmaAllocationInfo info {};
					vmaGetAllocationInfo(allocator, image.allocation, &info);
					VkMemoryPropertyFlags properties = 0;
					vmaGetAllocationMemoryProperties(allocator, image.allocation, &properties);
					image.host_placed = (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0;
					if (image.host_placed) {
						auto& totals = MemoryReclaim::Count();
						totals.host_images.fetch_add(1, std::memory_order_relaxed);
						totals.host_image_bytes.fetch_add(info.size, std::memory_order_relaxed);
					}
				}
				if (count % 256 == 1) {
					LOGF("Image placed outside device-local memory (%" PRIu64 " so far)\n", count);
					LogMemoryBudget();
				}
			}
		}
		if (!created) {
			LogMemoryBudget();
			LogImageAllocationFailure(image_info);
			return false;
		}
	}

	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.flags      = image_info.flags;
	image.create_info = image_info;
	image.memory_class = memory_class;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();

	return true;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	VmaAllocationInfo allocation_info {};
	vmaGetAllocationInfo(allocator, image.allocation, &allocation_info);
	const uint64_t bytes = allocation_info.size;
	// Only a chain-free create info can be compared by value.
	if (image.create_info.pNext == nullptr && bytes <= RecycledImageBytesLimit) {
		std::scoped_lock lock(recycled_images_mutex);
		while (!recycled_images.empty() && (recycled_images.size() >= RecycledImageLimit ||
		                                    recycled_image_bytes + bytes > RecycledImageBytesLimit)) {
			const auto& oldest = recycled_images.front();
			NoteHostImageFreed(oldest.host_placed, oldest.bytes);
			UntrackAllocation(oldest.memory, oldest.memory_class);
			vmaDestroyImage(allocator, oldest.image, oldest.allocation);
			recycled_image_bytes -= oldest.bytes;
			recycled_images.erase(recycled_images.begin());
		}
		recycled_images.push_back({.info         = image.create_info,
		                           .image        = image.image,
		                           .allocation   = image.allocation,
		                           .bytes        = bytes,
		                           .memory       = image.memory,
		                           .memory_class = image.memory_class,
		                           .host_placed  = image.host_placed});
		recycled_image_bytes += bytes;
	} else {
		NoteHostImageFreed(image.host_placed, bytes);
		UntrackAllocation(image.memory, image.memory_class);
		vmaDestroyImage(allocator, image.image, image.allocation);
	}
	image.image      = nullptr;
	image.allocation = nullptr;
	image.memory     = nullptr;
	image.host_placed = false;
}

} // namespace Libs::Graphics
