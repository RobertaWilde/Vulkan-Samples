#include "barrier_planner.h"

#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace vkb::barrier;

namespace
{

int g_check_failures = 0;

#define CHECK(condition)                                                                \
	do                                                                                  \
	{                                                                                   \
		if (!(condition))                                                               \
		{                                                                               \
			++g_check_failures;                                                         \
			std::printf("CHECK failed: %s at %s:%d\n", #condition, __FILE__, __LINE__); \
			return false;                                                               \
		}                                                                               \
	} while (false)

#define CHECK_EQ(actual, expected)                                                            \
	do                                                                                        \
	{                                                                                         \
		const auto actual_value   = (actual);                                                 \
		const auto expected_value = (expected);                                               \
		if (!(actual_value == expected_value))                                                \
		{                                                                                     \
			++g_check_failures;                                                               \
			std::printf("CHECK_EQ failed: %s (%llu) != %s (%llu) at %s:%d\n", #actual,        \
			            static_cast<unsigned long long>(actual_value), #expected,             \
			            static_cast<unsigned long long>(expected_value), __FILE__, __LINE__); \
			return false;                                                                     \
		}                                                                                     \
	} while (false)

constexpr VkPipelineStageFlags2 kComputeStage        = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags2 kFragmentStage       = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
constexpr VkPipelineStageFlags2 kColorOutputStage    = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
constexpr VkPipelineStageFlags2 kVertexStage         = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
constexpr VkPipelineStageFlags2 kTransferStage       = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
constexpr VkAccessFlags2        kShaderReadAccess    = 1ULL << 33;
constexpr VkAccessFlags2        kShaderWriteAccess   = 1ULL << 34;
constexpr VkAccessFlags2        kColorWriteAccess    = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
constexpr VkAccessFlags2        kInputReadAccess     = VK_ACCESS_2_SHADER_READ_BIT;
constexpr VkAccessFlags2        kTransferWriteAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT;

ResourceSpec buffer_resource(uint64_t id, uint32_t queue_family = 0)
{
	ResourceSpec resource{};
	resource.id           = id;
	resource.kind         = ResourceKind::Buffer;
	resource.queue_family = queue_family;
	return resource;
}

OperationSpec operation(uint32_t id, uint32_t queue, uint32_t queue_family)
{
	return OperationSpec{id, queue, queue_family};
}

ResourceUse use(uint64_t resource, uint32_t operation_id, AccessType access, VkPipelineStageFlags2 stage,
                VkAccessFlags2 access_mask, VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED,
                VkImageLayout layout_after = VK_IMAGE_LAYOUT_UNDEFINED)
{
	ResourceUse result{};
	result.resource     = resource;
	result.operation    = operation_id;
	result.access       = access;
	result.stages       = stage;
	result.access_mask  = access_mask;
	result.layout       = layout;
	result.layout_after = layout_after;
	return result;
}

bool has_issue_code(const ValidationReport &report, IssueCode code)
{
	return std::any_of(report.issues.begin(), report.issues.end(),
	                   [code](const PlanIssue &issue) { return issue.code == code; });
}

bool has_plan_issue_code(const BarrierPlan &plan, IssueCode code)
{
	return std::any_of(plan.issues.begin(), plan.issues.end(),
	                   [code](const PlanIssue &issue) { return issue.code == code; });
}

struct RecordedCall
{
	VkCommandBuffer       command_buffer{VK_NULL_HANDLE};
	uint32_t              image_barrier_count{0};
	uint32_t              buffer_barrier_count{0};
	VkImageMemoryBarrier2 first_image_barrier{};
};

std::vector<RecordedCall> recorded_calls;

void fake_pipeline_barrier2(VkCommandBuffer command_buffer, const VkDependencyInfo *dependency)
{
	RecordedCall record{};
	record.command_buffer       = command_buffer;
	record.image_barrier_count  = dependency->imageMemoryBarrierCount;
	record.buffer_barrier_count = dependency->bufferMemoryBarrierCount;
	if (dependency->imageMemoryBarrierCount != 0)
	{
		record.first_image_barrier = dependency->pImageMemoryBarriers[0];
	}
	recorded_calls.push_back(record);
}

bool test_same_resource_hazard_matrix()
{
	struct MatrixCase
	{
		const char *name;
		AccessType  first_access;
		AccessType  second_access;
		HazardKind  expected_hazard;
		bool        expects_barrier;
	};

	const MatrixCase cases[] = {
	    {"read-read", AccessType::Read, AccessType::Read, HazardKind::ReadRead, false},
	    {"write-read", AccessType::Write, AccessType::Read, HazardKind::ReadAfterWrite, true},
	    {"read-write", AccessType::Read, AccessType::Write, HazardKind::WriteAfterRead, true},
	    {"write-write", AccessType::Write, AccessType::Write, HazardKind::WriteAfterWrite, true},
	    {"read-write-overlap", AccessType::ReadWrite, AccessType::Read, HazardKind::ReadWriteOverlap, true},
	};

	for (const MatrixCase &test_case : cases)
	{
		FrameDescription frame;
		frame.resources.push_back(buffer_resource(1));
		frame.operations.push_back(operation(10, 0, 0));
		frame.operations.push_back(operation(11, 0, 0));

		const VkAccessFlags2 first_mask  = test_case.first_access == AccessType::Read ? kShaderReadAccess : test_case.first_access == AccessType::Write ? kShaderWriteAccess :
		                                                                                                                                                  kShaderReadAccess | kShaderWriteAccess;
		const VkAccessFlags2 second_mask = test_case.second_access == AccessType::Read ? kShaderReadAccess : kShaderWriteAccess;
		frame.uses.push_back(use(1, 10, test_case.first_access, kComputeStage, first_mask));
		frame.uses.push_back(use(1, 11, test_case.second_access, kComputeStage, second_mask));

		DeriveOutcome outcome = derive_frame(frame);
		CHECK(outcome.accepted);
		CHECK_EQ(outcome.plan.table.size(), 2u);
		CHECK_EQ(outcome.plan.table[1].hazard, test_case.expected_hazard);

		ValidationReport report = validate_frame(frame, outcome.plan);
		CHECK(report.ok());

		if (!test_case.expects_barrier)
		{
			CHECK(outcome.plan.barriers.empty());
			CHECK_EQ(outcome.plan.table[1].barrier_id, kInvalidId);
			CHECK_EQ(outcome.plan.metrics.read_read_skipped, 1u);
			continue;
		}

		CHECK_EQ(outcome.plan.barriers.size(), 1u);
		const BarrierRequirement &barrier = outcome.plan.barriers.front();
		CHECK_EQ(barrier.role, BarrierRole::Local);
		CHECK_EQ(barrier.src_stage, kComputeStage);
		CHECK_EQ(barrier.src_access, first_mask);
		CHECK_EQ(barrier.dst_stage, kComputeStage);
		CHECK_EQ(barrier.dst_access, second_mask);
		CHECK_EQ(outcome.plan.table[1].barrier_id, barrier.id);
	}

	return true;
}

bool test_cross_queue_same_family_with_sync()
{
	FrameDescription frame;
	frame.resources.push_back(buffer_resource(1, 0));
	frame.operations.push_back(operation(10, 0, 0));
	frame.operations.push_back(operation(11, 1, 0));
	frame.uses.push_back(use(1, 10, AccessType::Write, kComputeStage, kShaderWriteAccess));
	frame.uses.push_back(use(1, 11, AccessType::Read, kComputeStage, kShaderReadAccess));
	frame.dependencies.push_back(Dependency{10, 11, 77});

	DeriveOutcome outcome = derive_frame(frame);
	CHECK(outcome.accepted);
	CHECK_EQ(outcome.plan.barriers.size(), 2u);
	CHECK_EQ(outcome.plan.calls.size(), 2u);

	const BarrierRequirement &release = outcome.plan.barriers[0];
	const BarrierRequirement &acquire = outcome.plan.barriers[1];
	CHECK_EQ(release.role, BarrierRole::Release);
	CHECK_EQ(acquire.role, BarrierRole::Acquire);
	CHECK_EQ(release.src_stage, kComputeStage);
	CHECK_EQ(release.src_access, kShaderWriteAccess);
	CHECK_EQ(release.dst_stage, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
	CHECK_EQ(release.dst_access, 0ULL);
	CHECK_EQ(release.src_queue_family, VK_QUEUE_FAMILY_IGNORED);
	CHECK_EQ(release.dst_queue_family, VK_QUEUE_FAMILY_IGNORED);
	CHECK_EQ(acquire.src_access, 0ULL);
	CHECK_EQ(acquire.dst_stage, kComputeStage);
	CHECK_EQ(acquire.dst_access, kShaderReadAccess);
	CHECK_EQ(acquire.src_queue_family, VK_QUEUE_FAMILY_IGNORED);
	CHECK_EQ(acquire.dst_queue_family, VK_QUEUE_FAMILY_IGNORED);

	CHECK_EQ(outcome.plan.calls[0].placement, Placement::AfterOperation);
	CHECK_EQ(outcome.plan.calls[0].queue, 0u);
	CHECK_EQ(outcome.plan.calls[1].placement, Placement::BeforeOperation);
	CHECK_EQ(outcome.plan.calls[1].queue, 1u);
	CHECK_EQ(outcome.plan.table[0].release_barrier_id, release.id);
	CHECK_EQ(outcome.plan.table[1].barrier_id, acquire.id);

	ValidationReport report = validate_frame(frame, outcome.plan);
	CHECK(report.ok());

	FrameDescription unsynchronized = frame;
	unsynchronized.dependencies.clear();
	DeriveOutcome bad_outcome = derive_frame(unsynchronized);
	CHECK(bad_outcome.accepted);
	ValidationReport bad_report = validate_frame(unsynchronized, bad_outcome.plan);
	CHECK(!bad_report.ok());
	CHECK(has_issue_code(bad_report, IssueCode::MissingCrossQueueSync));

	return true;
}

FrameDescription make_cross_family_image_frame(bool concurrent_families)
{
	FrameDescription frame;
	ResourceSpec     image{};
	image.id           = 2;
	image.kind         = ResourceKind::Image;
	image.queue_family = 0;
	image.image        = reinterpret_cast<VkImage>(0x1234);
	image.subresource_range =
	    VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
	if (concurrent_families)
	{
		image.concurrent_queue_families = {0, 1};
	}
	frame.resources.push_back(image);
	frame.operations.push_back(operation(20, 0, 0));
	frame.operations.push_back(operation(21, 1, 1));
	frame.uses.push_back(use(2, 20, AccessType::Write, kColorOutputStage, kColorWriteAccess,
	                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL));
	frame.uses.push_back(use(2, 21, AccessType::Read, kFragmentStage, kInputReadAccess,
	                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
	frame.dependencies.push_back(Dependency{20, 21, 88});
	return frame;
}

bool test_cross_family_image_transfer_pair()
{
	FrameDescription frame   = make_cross_family_image_frame(false);
	DeriveOutcome    outcome = derive_frame(frame);
	CHECK(outcome.accepted);
	CHECK(validate_frame(frame, outcome.plan).ok());
	CHECK_EQ(outcome.plan.barriers.size(), 3u);

	const BarrierRequirement &initial = outcome.plan.barriers[0];
	const BarrierRequirement &release = outcome.plan.barriers[1];
	const BarrierRequirement &acquire = outcome.plan.barriers[2];
	CHECK_EQ(initial.hazard, HazardKind::LayoutTransition);
	CHECK_EQ(initial.new_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	CHECK_EQ(release.role, BarrierRole::Release);
	CHECK_EQ(acquire.role, BarrierRole::Acquire);
	CHECK_EQ(release.src_queue_family, 0u);
	CHECK_EQ(release.dst_queue_family, 1u);
	CHECK_EQ(acquire.src_queue_family, 0u);
	CHECK_EQ(acquire.dst_queue_family, 1u);
	CHECK_EQ(release.old_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	CHECK_EQ(release.new_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	CHECK_EQ(acquire.dst_stage, kFragmentStage);
	CHECK_EQ(acquire.dst_access, kInputReadAccess);

	VulkanDependencyRecord acquire_record = build_vulkan_dependency(frame, outcome.plan.calls[2], outcome.plan);
	CHECK_EQ(acquire_record.image_barriers.size(), 1u);
	const VkImageMemoryBarrier2 &vk_acquire = acquire_record.image_barriers.front();
	CHECK_EQ(vk_acquire.sType, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
	CHECK(vk_acquire.image == reinterpret_cast<VkImage>(0x1234));
	CHECK_EQ(vk_acquire.srcQueueFamilyIndex, 0u);
	CHECK_EQ(vk_acquire.dstQueueFamilyIndex, 1u);
	CHECK_EQ(vk_acquire.subresourceRange.aspectMask, VK_IMAGE_ASPECT_COLOR_BIT);
	CHECK_EQ(acquire_record.dependency.imageMemoryBarrierCount, 1u);
	CHECK(acquire_record.dependency.pImageMemoryBarriers == acquire_record.image_barriers.data());

	recorded_calls.clear();
	record_plan_vulkan(reinterpret_cast<VkCommandBuffer>(0xABCD), frame, outcome.plan, &fake_pipeline_barrier2);
	CHECK_EQ(recorded_calls.size(), outcome.plan.calls.size());
	for (const RecordedCall &recorded : recorded_calls)
	{
		CHECK(recorded.command_buffer == reinterpret_cast<VkCommandBuffer>(0xABCD));
		CHECK_EQ(recorded.image_barrier_count, 1u);
	}

	FrameDescription concurrent         = make_cross_family_image_frame(true);
	DeriveOutcome    concurrent_outcome = derive_frame(concurrent);
	CHECK(concurrent_outcome.accepted);
	CHECK(validate_frame(concurrent, concurrent_outcome.plan).ok());
	const BarrierRequirement &concurrent_release = concurrent_outcome.plan.barriers[1];
	const BarrierRequirement &concurrent_acquire = concurrent_outcome.plan.barriers[2];
	CHECK_EQ(concurrent_release.src_queue_family, VK_QUEUE_FAMILY_IGNORED);
	CHECK_EQ(concurrent_release.dst_queue_family, VK_QUEUE_FAMILY_IGNORED);
	CHECK_EQ(concurrent_acquire.src_queue_family, VK_QUEUE_FAMILY_IGNORED);
	CHECK_EQ(concurrent_acquire.dst_queue_family, VK_QUEUE_FAMILY_IGNORED);

	VulkanDependencyRecord concurrent_record =
	    build_vulkan_dependency(concurrent, concurrent_outcome.plan.calls[2], concurrent_outcome.plan);
	CHECK_EQ(concurrent_record.image_barriers[0].srcQueueFamilyIndex, VK_QUEUE_FAMILY_IGNORED);
	CHECK_EQ(concurrent_record.image_barriers[0].dstQueueFamilyIndex, VK_QUEUE_FAMILY_IGNORED);

	FrameDescription unsynchronized = concurrent;
	unsynchronized.dependencies.clear();
	DeriveOutcome    bad_outcome = derive_frame(unsynchronized);
	ValidationReport bad_report  = validate_frame(unsynchronized, bad_outcome.plan);
	CHECK(!bad_report.ok());
	CHECK(has_issue_code(bad_report, IssueCode::MissingCrossQueueSync));

	return true;
}

bool test_multi_stage_dependency_chain()
{
	FrameDescription frame;
	frame.resources.push_back(buffer_resource(3));
	frame.operations.push_back(operation(30, 0, 0));
	frame.operations.push_back(operation(31, 0, 0));
	frame.operations.push_back(operation(32, 0, 0));
	frame.uses.push_back(use(3, 30, AccessType::Write, kTransferStage, kTransferWriteAccess));
	frame.uses.push_back(use(3, 31, AccessType::Read, kVertexStage, VK_ACCESS_2_SHADER_READ_BIT));
	frame.uses.push_back(use(3, 32, AccessType::Write, kFragmentStage, kShaderWriteAccess));
	frame.dependencies.push_back(Dependency{30, 31, 100});
	frame.dependencies.push_back(Dependency{31, 32, 101});

	DeriveOutcome outcome = derive_frame(frame);
	CHECK(outcome.accepted);
	CHECK(validate_frame(frame, outcome.plan).ok());
	CHECK_EQ(outcome.plan.barriers.size(), 2u);

	const BarrierRequirement &transfer_to_vertex = outcome.plan.barriers[0];
	const BarrierRequirement &vertex_to_fragment = outcome.plan.barriers[1];
	CHECK_EQ(transfer_to_vertex.src_stage, kTransferStage);
	CHECK_EQ(transfer_to_vertex.src_access, kTransferWriteAccess);
	CHECK_EQ(transfer_to_vertex.dst_stage, kVertexStage);
	CHECK_EQ(transfer_to_vertex.dst_access, VK_ACCESS_2_SHADER_READ_BIT);
	CHECK_EQ(vertex_to_fragment.src_stage, kVertexStage);
	CHECK_EQ(vertex_to_fragment.src_access, VK_ACCESS_2_SHADER_READ_BIT);
	CHECK_EQ(vertex_to_fragment.dst_stage, kFragmentStage);
	CHECK_EQ(vertex_to_fragment.dst_access, kShaderWriteAccess);
	return true;
}

bool test_dependency_cycle_is_rejected()
{
	FrameDescription frame;
	for (uint32_t id = 40; id < 44; ++id)
	{
		frame.operations.push_back(operation(id, 0, 0));
	}
	frame.dependencies.push_back(Dependency{40, 41, 0});
	frame.dependencies.push_back(Dependency{41, 42, 0});
	frame.dependencies.push_back(Dependency{42, 43, 0});
	frame.dependencies.push_back(Dependency{43, 40, 0});

	DeriveOutcome outcome = derive_frame(frame);
	CHECK(!outcome.accepted);
	CHECK(outcome.plan.has_cycle);
	CHECK(outcome.plan.cycle.size() >= 4u);
	CHECK(outcome.plan.table.empty());
	CHECK(has_plan_issue_code(outcome.plan, IssueCode::DependencyCycle));

	ValidationReport report = validate_frame(frame, outcome.plan);
	CHECK(!report.ok());
	CHECK(has_issue_code(report, IssueCode::DependencyCycle));
	return true;
}

bool test_validator_reports_missing_and_weak_barriers()
{
	FrameDescription frame;
	frame.resources.push_back(buffer_resource(7));
	frame.operations.push_back(operation(70, 0, 0));
	frame.operations.push_back(operation(71, 0, 0));
	frame.uses.push_back(use(7, 70, AccessType::Write, kComputeStage, kShaderWriteAccess));
	frame.uses.push_back(use(7, 71, AccessType::Read, kComputeStage, kShaderReadAccess));

	DeriveOutcome good = derive_frame(frame);
	CHECK(good.accepted);
	CHECK(validate_frame(frame, good.plan).ok());

	BarrierPlan weak_mask_plan                 = good.plan;
	weak_mask_plan.barriers.front().dst_access = 0;
	ValidationReport weak_report               = validate_frame(frame, weak_mask_plan);
	CHECK(!weak_report.ok());
	CHECK(has_issue_code(weak_report, IssueCode::InsufficientStageAccess));

	BarrierPlan missing_plan = good.plan;
	missing_plan.barriers.clear();
	missing_plan.calls.clear();
	missing_plan.table[1].barrier_id       = kInvalidId;
	missing_plan.table[1].required_barrier = BarrierClass::None;
	ValidationReport missing_report        = validate_frame(frame, missing_plan);
	CHECK(!missing_report.ok());
	CHECK(has_issue_code(missing_report, IssueCode::MissingBarrier));

	BarrierPlan dangling_table_plan         = good.plan;
	dangling_table_plan.table[1].barrier_id = 999;
	ValidationReport dangling_report        = validate_frame(frame, dangling_table_plan);
	CHECK(!dangling_report.ok());
	CHECK(has_issue_code(dangling_report, IssueCode::MissingBarrier));
	return true;
}

bool test_vulkan_2_recording_adapter()
{
	FrameDescription frame;
	frame.resources.push_back(buffer_resource(9));
	frame.operations.push_back(operation(90, 0, 0));
	frame.operations.push_back(operation(91, 0, 0));
	frame.uses.push_back(use(9, 90, AccessType::Write, kComputeStage, kShaderWriteAccess));
	frame.uses.push_back(use(9, 91, AccessType::Read, kComputeStage, kShaderReadAccess));

	DeriveOutcome outcome = derive_frame(frame);
	CHECK(outcome.accepted);
	recorded_calls.clear();
	record_plan_vulkan(reinterpret_cast<VkCommandBuffer>(0xCAFE), frame, outcome.plan, &fake_pipeline_barrier2);
	CHECK_EQ(recorded_calls.size(), outcome.plan.calls.size());
	CHECK_EQ(recorded_calls.front().buffer_barrier_count, 1u);
	CHECK_EQ(recorded_calls.front().image_barrier_count, 0u);

	VulkanDependencyRecord record = build_vulkan_dependency(frame, outcome.plan.calls.front(), outcome.plan);
	CHECK_EQ(record.buffer_barriers.size(), 1u);
	CHECK_EQ(record.dependency.bufferMemoryBarrierCount, 1u);
	CHECK(record.dependency.pBufferMemoryBarriers == record.buffer_barriers.data());
	CHECK(record.buffer_barriers.front().buffer == reinterpret_cast<VkBuffer>(10));
	return true;
}

bool test_recording_barrier_frame()
{
	RecordingBarrierFrame recorder;
	CHECK_EQ(recorder.add_resource(buffer_resource(12)), 0u);
	CHECK_EQ(recorder.add_operation(operation(120, 0, 0)), 0u);
	CHECK_EQ(recorder.add_operation(operation(121, 0, 0)), 1u);
	CHECK_EQ(recorder.record_use(use(12, 120, AccessType::Write, kComputeStage, kShaderWriteAccess)), 0u);
	CHECK_EQ(recorder.record_use(use(12, 121, AccessType::Read, kComputeStage, kShaderReadAccess)), 1u);
	recorder.add_dependency(Dependency{120, 121, 9});

	DeriveOutcome outcome = recorder.derive();
	CHECK(outcome.accepted);
	CHECK_EQ(outcome.plan.table.size(), 2u);
	CHECK_EQ(outcome.plan.barriers.size(), 1u);
	CHECK(validate_frame(recorder.description(), outcome.plan).ok());

	recorded_calls.clear();
	record_plan_vulkan(reinterpret_cast<VkCommandBuffer>(0x1234), recorder.description(), outcome.plan,
	                   &fake_pipeline_barrier2);
	CHECK_EQ(recorded_calls.size(), 1u);
	CHECK_EQ(recorded_calls.front().buffer_barrier_count, 1u);
	return true;
}

bool run_10000_resource_benchmark()
{
	constexpr uint32_t resource_count = 10000;
	FrameDescription   frame;
	frame.resources.reserve(resource_count);
	frame.uses.reserve(resource_count * 2);

	for (uint32_t resource_id = 0; resource_id < resource_count; ++resource_id)
	{
		const uint32_t producer_operation = 100000 + resource_id * 2;
		const uint32_t consumer_operation = producer_operation + 1;
		frame.resources.push_back(buffer_resource(resource_id));
		frame.uses.push_back(use(resource_id, producer_operation, AccessType::Write, kComputeStage,
		                         kShaderWriteAccess));
		frame.uses.push_back(use(resource_id, consumer_operation, AccessType::Read, kComputeStage,
		                         kShaderReadAccess));
	}

	constexpr int       sample_count = 21;
	std::vector<double> samples_ms;
	samples_ms.reserve(sample_count);
	uint64_t sink = 0;

	for (int sample = 0; sample < sample_count; ++sample)
	{
		double elapsed_ms = 0.0;
		{
			const auto    start   = std::chrono::steady_clock::now();
			DeriveOutcome outcome = derive_frame(frame);
			const auto    end     = std::chrono::steady_clock::now();
			elapsed_ms            = std::chrono::duration<double, std::milli>(end - start).count();
			for (const BarrierRequirement &barrier : outcome.plan.barriers)
			{
				sink += barrier.id + barrier.resource_id + barrier.src_stage + barrier.dst_stage +
				        barrier.src_access + barrier.dst_access;
			}
			if (sample == 0)
			{
				CHECK_EQ(outcome.plan.table.size(), resource_count * 2);
				CHECK_EQ(outcome.plan.barriers.size(), resource_count);
				CHECK(outcome.accepted);
			}
		}
		samples_ms.push_back(elapsed_ms);
	}

	std::sort(samples_ms.begin(), samples_ms.end());
	const double best_ms   = samples_ms.front();
	const double median_ms = samples_ms[sample_count / 2];
	const double p95_ms    = samples_ms[static_cast<size_t>((sample_count * 95 + 99) / 100) - 1];
	std::printf("[ BENCHMARK ] %u resources / %u uses: best=%.6f ms median=%.6f ms p95=%.6f ms barriers=%u sink=%llu\n",
	            resource_count, resource_count * 2, best_ms, median_ms, p95_ms, resource_count,
	            static_cast<unsigned long long>(sink));
	CHECK(best_ms < 1.0);
	return true;
}

}        // namespace

int main()
{
	struct TestCase
	{
		const char *name;
		bool (*function)();
	};

	const TestCase tests[] = {
	    {"same-resource read/write hazard matrix", test_same_resource_hazard_matrix},
	    {"cross-queue same family with sync", test_cross_queue_same_family_with_sync},
	    {"cross-family image transfer pair", test_cross_family_image_transfer_pair},
	    {"multi-stage dependency chain", test_multi_stage_dependency_chain},
	    {"dependency cycle rejection", test_dependency_cycle_is_rejected},
	    {"validator missing/weak barrier reports", test_validator_reports_missing_and_weak_barriers},
	    {"Vulkan 2 recording adapter", test_vulkan_2_recording_adapter},
	    {"recording-frame derivation API", test_recording_barrier_frame},
	    {"10000 resource derivation performance gate", run_10000_resource_benchmark},
	};

	for (const TestCase &test : tests)
	{
		std::printf("[ RUN      ] %s\n", test.name);
		const bool passed = test.function();
		if (passed)
		{
			std::printf("[       OK ] %s\n", test.name);
		}
		else
		{
			std::printf("[  FAILED  ] %s\n", test.name);
		}
	}

	if (g_check_failures != 0)
	{
		std::printf("[  FAILED  ] %d check(s)\n", g_check_failures);
		return 1;
	}
	std::printf("[  PASSED  ] all barrier planner checks and performance gate\n");
	return 0;
}
