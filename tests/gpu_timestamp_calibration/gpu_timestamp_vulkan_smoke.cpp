// Optional real-device smoke test for the VulkanTimestampProfiler adapter.
// It exercises the full path on an actual Vulkan driver:
//   device capability discovery -> query pool creation/reuse -> timestamp
//   recording -> driver-overhead calibration -> per-frame settlement ->
//   cross-frame alignment.
// It exits 0 with [SKIP] when no Vulkan loader/device/timestamp support exists.

#include "gpu_timestamp_vulkan.h"

#include <cstdio>
#include <cstdint>
#include <vector>

using namespace vkb::gpu_timing;
using namespace vkb::gpu_timing::vulkan;

namespace
{

int g_smoke_failures = 0;

#define SMOKE_CHECK(condition)                                                                   \
	do                                                                                           \
	{                                                                                            \
		if (!(condition))                                                                        \
		{                                                                                        \
			++g_smoke_failures;                                                                  \
			std::printf("SMOKE CHECK failed: %s at %s:%d\n", #condition, __FILE__, __LINE__);   \
		}                                                                                        \
	} while (false)

void record_empty_pair(VulkanTimestampProfiler &profiler, VkCommandBuffer command_buffer,
                       uint64_t frame_id, std::vector<uint64_t> &ids)
{
	const uint64_t id = profiler.begin_region(command_buffer, frame_id);
	profiler.end_region(command_buffer, id);
	ids.push_back(id);
}

void record_barrier_region(VulkanTimestampProfiler &profiler, VkCommandBuffer command_buffer,
                           uint64_t frame_id, std::vector<uint64_t> &ids)
{
	const uint64_t id = profiler.begin_region(command_buffer, frame_id);
	vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 0, nullptr);
	profiler.end_region(command_buffer, id);
	ids.push_back(id);
}

int run_smoke(VkPhysicalDevice physical_device, const TimingCapabilities &capabilities)
{
	float queue_priority = 1.0f;
	VkDeviceQueueCreateInfo queue_create_info{};
	queue_create_info.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
	queue_create_info.queueFamilyIndex = capabilities.queue_family;
	queue_create_info.queueCount       = 1;
	queue_create_info.pQueuePriorities = &queue_priority;

	VkDeviceCreateInfo device_create_info{};
	device_create_info.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	device_create_info.queueCreateInfoCount    = 1;
	device_create_info.pQueueCreateInfos       = &queue_create_info;

	VkDevice device = VK_NULL_HANDLE;
	VkResult result = vkCreateDevice(physical_device, &device_create_info, nullptr, &device);
	if (result != VK_SUCCESS)
	{
		std::printf("[SKIP] vkCreateDevice failed with VkResult %d\n", static_cast<int>(result));
		return 0;
	}

	VkQueue queue = VK_NULL_HANDLE;
	vkGetDeviceQueue(device, capabilities.queue_family, 0, &queue);

	VkCommandPool command_pool = VK_NULL_HANDLE;
	VkCommandPoolCreateInfo pool_create_info{};
	pool_create_info.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	pool_create_info.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	pool_create_info.queueFamilyIndex = capabilities.queue_family;
	result = vkCreateCommandPool(device, &pool_create_info, nullptr, &command_pool);
	SMOKE_CHECK(result == VK_SUCCESS);

	VkCommandBuffer command_buffer_frame_one = VK_NULL_HANDLE;
	VkCommandBuffer command_buffer_frame_two = VK_NULL_HANDLE;
	VkCommandBufferAllocateInfo allocate_info{};
	allocate_info.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	allocate_info.commandPool        = command_pool;
	allocate_info.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	allocate_info.commandBufferCount = 1;
	SMOKE_CHECK(vkAllocateCommandBuffers(device, &allocate_info, &command_buffer_frame_one) == VK_SUCCESS);
	SMOKE_CHECK(vkAllocateCommandBuffers(device, &allocate_info, &command_buffer_frame_two) == VK_SUCCESS);

	int exit_code = 0;
	{
		CalibrationConfig config;
		config.primary_pool_slots  = 256;
		config.overflow_pool_slots = 256;
		VulkanTimestampProfiler profiler(device, capabilities, config);

		std::vector<uint64_t> frame_one_ids;
		std::vector<uint64_t> overhead_ids;
		std::vector<uint64_t> frame_two_ids;

		// Frame 1: four barrier-separated regions, submitted but not waited on, so
		// their results are still in flight when frame 2 settles (cross-frame).
		VkCommandBufferBeginInfo begin_info{};
		begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		SMOKE_CHECK(vkBeginCommandBuffer(command_buffer_frame_one, &begin_info) == VK_SUCCESS);
		for (uint32_t i = 0; i < 4; ++i)
		{
			record_barrier_region(profiler, command_buffer_frame_one, 1, frame_one_ids);
		}
		SMOKE_CHECK(vkEndCommandBuffer(command_buffer_frame_one) == VK_SUCCESS);

		VkSubmitInfo submit_info{};
		submit_info.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submit_info.commandBufferCount = 1;
		submit_info.pCommandBuffers    = &command_buffer_frame_one;
		SMOKE_CHECK(vkQueueSubmit(queue, 1, &submit_info, VK_NULL_HANDLE) == VK_SUCCESS);

		// Frame 2: sixteen empty pairs for driver-overhead calibration plus eight
		// barrier regions. Recorded and submitted after frame 1 without waiting.
		SMOKE_CHECK(vkBeginCommandBuffer(command_buffer_frame_two, &begin_info) == VK_SUCCESS);
		for (uint32_t i = 0; i < 16; ++i)
		{
			record_empty_pair(profiler, command_buffer_frame_two, 2, overhead_ids);
		}
		for (uint32_t i = 0; i < 8; ++i)
		{
			record_barrier_region(profiler, command_buffer_frame_two, 2, frame_two_ids);
		}
		SMOKE_CHECK(vkEndCommandBuffer(command_buffer_frame_two) == VK_SUCCESS);
		submit_info.pCommandBuffers = &command_buffer_frame_two;
		SMOKE_CHECK(vkQueueSubmit(queue, 1, &submit_info, VK_NULL_HANDLE) == VK_SUCCESS);
		SMOKE_CHECK(vkQueueWaitIdle(queue) == VK_SUCCESS);

		const OverheadCalibration overhead = profiler.calibrate_overhead_from_rows(overhead_ids);
		std::printf("[VULKAN] overhead calibration: samples=%llu median=%.3f ns min=%.3f "
		            "mean=%.3f sd=%.3f valid=%d\n",
		            static_cast<unsigned long long>(overhead.samples), overhead.median_ns,
		            overhead.minimum_ns, overhead.mean_ns, overhead.stddev_ns,
		            static_cast<int>(overhead.valid));
		SMOKE_CHECK(overhead.valid && overhead.samples == 16);
		SMOKE_CHECK(overhead.median_ns >= 0.0);

		// Single settlement at frame 2 resolves frame-1 and frame-2 rows together.
		const FrameSettlement settlement = profiler.settle_frame(2, true);
		std::printf("[VULKAN] settle frame 2: processed=%llu settled=%llu cross_frame=%llu "
		            "unavailable=%llu regressed=%llu wrapped=%llu overhead_deducted=%llu\n",
		            static_cast<unsigned long long>(settlement.processed),
		            static_cast<unsigned long long>(settlement.settled),
		            static_cast<unsigned long long>(settlement.cross_frame),
		            static_cast<unsigned long long>(settlement.unavailable),
		            static_cast<unsigned long long>(settlement.regressed),
		            static_cast<unsigned long long>(settlement.wrapped),
		            static_cast<unsigned long long>(settlement.overhead_deducted));

		// 4 frame-1 + 16 overhead + 8 frame-2 = 28 rows.
		SMOKE_CHECK(settlement.processed == 28);
		SMOKE_CHECK(settlement.settled == 28);
		SMOKE_CHECK(settlement.cross_frame == 4);
		SMOKE_CHECK(settlement.unavailable == 0);
		SMOKE_CHECK(settlement.regressed == 0);

		for (uint64_t id : frame_one_ids)
		{
			const TimestampTableRow *row = profiler.calibrator().find_row(id);
			SMOKE_CHECK(row != nullptr);
			SMOKE_CHECK(row->state == RowState::Settled);
			SMOKE_CHECK(row->frame_id == 1);
			SMOKE_CHECK(row->settled_frame_id == 2);
			SMOKE_CHECK(row->calibrated_value_ns >= 0.0);
		}
		for (uint64_t id : frame_two_ids)
		{
			const TimestampTableRow *row = profiler.calibrator().find_row(id);
			SMOKE_CHECK(row != nullptr);
			SMOKE_CHECK(row->state == RowState::Settled);
			SMOKE_CHECK(row->frame_id == 2);
			SMOKE_CHECK(row->settled_frame_id == 2);
		}

		std::printf("%s", profiler.calibrator().to_csv().c_str());
		if (g_smoke_failures != 0)
		{
			exit_code = 1;
		}
		else
		{
			std::printf("[  PASSED  ] Vulkan timestamp profiler smoke test\n");
		}
	}

	vkDestroyCommandPool(device, command_pool, nullptr);
	vkDestroyDevice(device, nullptr);
	return exit_code;
}

}        // namespace

int main()
{
	VkInstanceCreateInfo instance_create_info{};
	instance_create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;

	VkInstance instance = VK_NULL_HANDLE;
	VkResult result = vkCreateInstance(&instance_create_info, nullptr, &instance);
	if (result != VK_SUCCESS)
	{
		std::printf("[SKIP] Vulkan loader/instance unavailable (VkResult %d); core checks cover "
		            "the calibration logic\n",
		            static_cast<int>(result));
		return 0;
	}

	uint32_t physical_device_count = 0;
	vkEnumeratePhysicalDevices(instance, &physical_device_count, nullptr);
	if (physical_device_count == 0)
	{
		std::printf("[SKIP] no Vulkan physical device; core checks cover the calibration logic\n");
		vkDestroyInstance(instance, nullptr);
		return 0;
	}

	std::vector<VkPhysicalDevice> physical_devices(physical_device_count);
	vkEnumeratePhysicalDevices(instance, &physical_device_count, physical_devices.data());

	for (VkPhysicalDevice physical_device : physical_devices)
	{
		const TimingCapabilities capabilities = inspect_timing_capabilities(physical_device);
		VkPhysicalDeviceProperties properties{};
		vkGetPhysicalDeviceProperties(physical_device, &properties);
		std::printf("[VULKAN] device '%s': api=%u.%u.%u timestampPeriod=%.3f ns tickValidBits=%u "
		            "queueFamily=%u graphicsAndComputeTimestamps=%d\n",
		            properties.deviceName, VK_VERSION_MAJOR(properties.apiVersion),
		            VK_VERSION_MINOR(properties.apiVersion), VK_VERSION_PATCH(properties.apiVersion),
		            capabilities.timestamp_period_ns, capabilities.timestamp_valid_bits,
		            capabilities.queue_family, static_cast<int>(capabilities.timestamp_queries));

		if (capabilities.timestamp_valid_bits == 0)
		{
			std::printf("[SKIP] device exposes no timestamp queries; trying next device\n");
			continue;
		}

		const int exit_code = run_smoke(physical_device, capabilities);
		vkDestroyInstance(instance, nullptr);
		return exit_code;
	}

	std::printf("[SKIP] no device with timestamp support; core checks cover the calibration logic\n");
	vkDestroyInstance(instance, nullptr);
	return 0;
}
