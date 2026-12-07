#pragma once

#include "gpu_timestamp_calibrator.h"

#include <vulkan/vulkan.h>

#include <cassert>
#include <cstdint>
#include <vector>

namespace vkb::gpu_timing::vulkan
{

// Device timing capabilities relevant to GPU timestamp calibration.
struct TimingCapabilities
{
	bool timestamp_queries{false};
	double timestamp_period_ns{1.0};
	uint32_t timestamp_valid_bits{0};
	uint32_t queue_family{0};
};

// Reads VkPhysicalDeviceLimits::timestampPeriod and the queue family's
// VkQueueFamilyProperties::timestampValidBits. A zero valid-bits value means
// timestamp queries are unavailable on that queue.
inline TimingCapabilities inspect_timing_capabilities(VkPhysicalDevice physical_device)
{
	TimingCapabilities capabilities;

	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(physical_device, &properties);
	capabilities.timestamp_period_ns = static_cast<double>(properties.limits.timestampPeriod);

	uint32_t family_count = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, nullptr);
	std::vector<VkQueueFamilyProperties> families(family_count);
	vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &family_count, families.data());

	for (uint32_t family = 0; family < family_count; ++family)
	{
		if ((families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 &&
		    families[family].timestampValidBits > 0)
		{
			capabilities.queue_family        = family;
			capabilities.timestamp_valid_bits = families[family].timestampValidBits;
			capabilities.timestamp_queries =
			    properties.limits.timestampComputeAndGraphics == VK_TRUE;
			return capabilities;
		}
	}

	// Fall back to any queue family that exposes timestamp bits (e.g. compute-only).
	for (uint32_t family = 0; family < family_count; ++family)
	{
		if (families[family].timestampValidBits > 0)
		{
			capabilities.queue_family        = family;
			capabilities.timestamp_valid_bits = families[family].timestampValidBits;
			capabilities.timestamp_queries    = true;
			return capabilities;
		}
	}

	return capabilities;
}

// Thin Vulkan backend for GpuTimestampCalibrator. It owns one VkQueryPool per
// logical pool of the core allocator, records timestamp writes into a command
// buffer and reads results back into the device-free settlement table.
//
// Lifecycle per frame:
//   1. begin_region(cb, frame) / end_region(cb, id) record reset+write pairs.
//   2. submit the command buffer (frame alignment is the frame id passed in).
//   3. settle_frame(frame, wait) polls vkGetQueryPoolResults and settles the
//      table; VK_NOT_READY rows stay pending and resolve in a later frame.
class VulkanTimestampProfiler
{
  public:
	VulkanTimestampProfiler(VkDevice device, const TimingCapabilities &capabilities,
	                        const CalibrationConfig &config = {}) :
	    device_{device},
	    capabilities_{capabilities},
	    calibrator_{make_config(capabilities, config)}
	{
		calibrator_.set_timestamp_available(capabilities.timestamp_valid_bits > 0 &&
		                                    capabilities.timestamp_period_ns > 0.0);
	}

	~VulkanTimestampProfiler()
	{
		for (Pool &pool : pools_)
		{
			if (pool.handle != VK_NULL_HANDLE)
			{
				vkDestroyQueryPool(device_, pool.handle, nullptr);
			}
		}
	}

	VulkanTimestampProfiler(const VulkanTimestampProfiler &) = delete;
	VulkanTimestampProfiler &operator=(const VulkanTimestampProfiler &) = delete;

	GpuTimestampCalibrator &calibrator()
	{
		return calibrator_;
	}

	const GpuTimestampCalibrator &calibrator() const
	{
		return calibrator_;
	}

	// Registers a table row, resets its start slot and writes the start timestamp.
	uint64_t begin_region(VkCommandBuffer command_buffer, uint64_t frame_id,
	                      VkPipelineStageFlagBits stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)
	{
		const uint64_t query_id = calibrator_.begin_query(frame_id);
		const TimestampTableRow *row = calibrator_.find_row(query_id);
		if (row == nullptr || row->state == RowState::Exhausted || row->start_slot == kInvalidSlot)
		{
			return query_id;
		}
		const VkQueryPool start_pool = ensure_pool(row->pool_index);
		vkCmdResetQueryPool(command_buffer, start_pool, row->start_slot, 1);
		vkCmdWriteTimestamp(command_buffer, stage, start_pool, row->start_slot);
		return query_id;
	}

	// Resets the end slot and writes the end timestamp for a previously begun row.
	void end_region(VkCommandBuffer command_buffer, uint64_t query_id,
	                VkPipelineStageFlagBits stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)
	{
		const TimestampTableRow *row = calibrator_.find_row(query_id);
		if (row == nullptr || row->state == RowState::Exhausted || row->end_slot == kInvalidSlot ||
		    row->end_pool == kInvalidSlot)
		{
			return;
		}
		const VkQueryPool end_pool = ensure_pool(row->end_pool);
		vkCmdResetQueryPool(command_buffer, end_pool, row->end_slot, 1);
		vkCmdWriteTimestamp(command_buffer, stage, end_pool, row->end_slot);
	}

	// Reads every pending row and runs the per-frame settlement. When wait is
	// false, VK_NOT_READY results are retained as cross-frame pending rows.
	FrameSettlement settle_frame(uint64_t settled_frame, bool wait = false)
	{
		std::vector<RawTimestampQuery> batch;
		for (const TimestampTableRow &row : calibrator_.table())
		{
			if (row.state != RowState::Pending || row.start_slot == kInvalidSlot)
			{
				continue;
			}

			RawTimestampQuery item;
			item.query_id = row.query_id;
			item.frame_id = row.frame_id;

			const VkResult start_result = read_slot(row.pool_index, row.start_slot, &item.start_tick, wait);
			if (start_result == VK_NOT_READY)
			{
				item.results_ready = false;
				batch.push_back(item);
				continue;
			}
			if (start_result != VK_SUCCESS)
			{
				item.timestamps_valid = false;
				batch.push_back(item);
				continue;
			}

			const VkResult end_result = read_slot(row.end_pool, row.end_slot, &item.end_tick, wait);
			if (end_result == VK_NOT_READY)
			{
				item.results_ready = false;
			}
			else if (end_result != VK_SUCCESS)
			{
				item.timestamps_valid = false;
			}
			batch.push_back(item);
		}
		return calibrator_.settle_frame(settled_frame, batch);
	}

	// Reads completed empty-pair rows and feeds their ticks to the overhead
	// calibrator. Call after the command buffer containing the pairs completed.
	OverheadCalibration calibrate_overhead_from_rows(const std::vector<uint64_t> &overhead_query_ids)
	{
		for (uint64_t query_id : overhead_query_ids)
		{
			const TimestampTableRow *row = calibrator_.find_row(query_id);
			if (row == nullptr || row->state != RowState::Pending)
			{
				continue;
			}
			uint64_t start_tick = 0;
			uint64_t end_tick    = 0;
			if (read_slot(row->pool_index, row->start_slot, &start_tick, true) == VK_SUCCESS &&
			    read_slot(row->end_pool, row->end_slot, &end_tick, true) == VK_SUCCESS)
			{
				calibrator_.add_overhead_sample(start_tick, end_tick);
			}
		}
		return calibrator_.calibrate_driver_overhead();
	}

  private:
	struct Pool
	{
		VkQueryPool handle{VK_NULL_HANDLE};
		uint32_t capacity{0};
	};

	static CalibrationConfig make_config(const TimingCapabilities &capabilities,
	                                     const CalibrationConfig &config)
	{
		CalibrationConfig result = config;
		if (capabilities.timestamp_period_ns > 0.0)
		{
			result.timestamp_period_ns = capabilities.timestamp_period_ns;
		}
		if (capabilities.timestamp_valid_bits > 0)
		{
			result.timestamp_valid_bits = capabilities.timestamp_valid_bits;
		}
		return result;
	}

	VkQueryPool ensure_pool(uint32_t pool_index)
	{
		if (pool_index >= pools_.size())
		{
			pools_.resize(pool_index + 1);
		}
		Pool &pool = pools_[pool_index];
		if (pool.handle == VK_NULL_HANDLE)
		{
			pool.capacity = calibrator_.allocator().pool_capacity(pool_index);
			VkQueryPoolCreateInfo create_info{};
			create_info.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
			create_info.queryType  = VK_QUERY_TYPE_TIMESTAMP;
			create_info.queryCount = pool.capacity;
			const VkResult result  = vkCreateQueryPool(device_, &create_info, nullptr, &pool.handle);
			assert(result == VK_SUCCESS && "vkCreateQueryPool failed for timestamp calibration pool");
			(void)result;
		}
		return pool.handle;
	}

	VkResult read_slot(uint32_t pool_index, uint32_t slot, uint64_t *value, bool wait)
	{
		if (pool_index >= pools_.size() || pools_[pool_index].handle == VK_NULL_HANDLE)
		{
			return VK_ERROR_UNKNOWN;
		}
		const VkQueryPool pool   = pools_[pool_index].handle;
		VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT;
		if (wait)
		{
			flags |= VK_QUERY_RESULT_WAIT_BIT;
		}
		return vkGetQueryPoolResults(device_, pool, slot, 1, sizeof(uint64_t), value, sizeof(uint64_t),
		                             flags);
	}

	VkDevice device_;
	TimingCapabilities capabilities_;
	GpuTimestampCalibrator calibrator_;
	std::vector<Pool> pools_;
};

}        // namespace vkb::gpu_timing::vulkan
