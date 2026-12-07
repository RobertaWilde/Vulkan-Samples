#pragma once

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vkb::barrier
{

inline constexpr uint32_t kInvalidId = 0xFFFFFFFFu;

enum class ResourceKind : uint8_t
{
	Buffer,
	Image
};

enum class AccessType : uint8_t
{
	Read,
	Write,
	ReadWrite
};

enum class Placement : uint8_t
{
	BeforeOperation,
	AfterOperation
};

enum class BarrierClass : uint8_t
{
	None,
	BufferMemory,
	ImageMemory
};

enum class BarrierRole : uint8_t
{
	Local,
	Release,
	Acquire
};

enum class HazardKind : uint8_t
{
	None,
	ReadRead,
	ReadAfterWrite,
	WriteAfterRead,
	WriteAfterWrite,
	ReadWriteOverlap,
	LayoutTransition,
	QueueFamilyTransfer,
	CrossQueueSynchronization
};

enum class IssueCode : uint16_t
{
	None,
	DependencyCycle,
	UnknownResource,
	UnknownOperation,
	MissingCrossQueueSync,
	MissingDependencyPath,
	MissingBarrier,
	InsufficientStageAccess,
	BarrierWithoutCall,
	CallWithoutBarrier,
	TableMismatch,
	UnnecessaryReadReadBarrier
};

enum class Severity : uint8_t
{
	Info,
	Warning,
	Error
};

enum class PlannerError : uint8_t
{
	None,
	UnknownResource,
	UnknownOperation,
	DuplicateResource,
	InvalidStageMask,
	InvalidAccessMask,
	InvalidDependency,
	DependencyCycle
};

struct ResourceSpec
{
	uint64_t                id{0};
	ResourceKind            kind{ResourceKind::Buffer};
	uint32_t                queue_family{VK_QUEUE_FAMILY_IGNORED};
	std::vector<uint32_t>   concurrent_queue_families;
	VkImageLayout           initial_layout{VK_IMAGE_LAYOUT_UNDEFINED};
	VkBuffer                buffer{VK_NULL_HANDLE};
	VkImage                 image{VK_NULL_HANDLE};
	VkImageSubresourceRange subresource_range{
	    VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
};

struct ResourceUse
{
	uint64_t              resource{0};
	uint32_t              operation{0};
	AccessType            access{AccessType::Read};
	VkPipelineStageFlags2 stages{0};
	VkAccessFlags2        access_mask{0};
	VkImageLayout         layout{VK_IMAGE_LAYOUT_UNDEFINED};
	VkImageLayout         layout_after{VK_IMAGE_LAYOUT_UNDEFINED};
};

struct OperationSpec
{
	uint32_t id{0};
	uint32_t queue{0};
	uint32_t queue_family{0};
};

struct Dependency
{
	uint32_t before{0};
	uint32_t after{0};
	uint64_t sync_point{0};
};

struct FrameDescription
{
	std::vector<ResourceSpec>  resources;
	std::vector<OperationSpec> operations;
	std::vector<ResourceUse>   uses;
	std::vector<Dependency>    dependencies;
};

struct BarrierRequirement
{
	uint32_t              id{0};
	uint32_t              call_id{0};
	uint64_t              resource_id{0};
	ResourceKind          resource_kind{ResourceKind::Buffer};
	BarrierClass          barrier_class{BarrierClass::None};
	BarrierRole           role{BarrierRole::Local};
	Placement             placement{Placement::BeforeOperation};
	uint32_t              anchor_operation{0};
	uint32_t              source_use_index{0};
	uint32_t              destination_use_index{0};
	uint64_t              sync_point{0};
	HazardKind            hazard{HazardKind::None};
	VkPipelineStageFlags2 src_stage{0};
	VkAccessFlags2        src_access{0};
	VkPipelineStageFlags2 dst_stage{0};
	VkAccessFlags2        dst_access{0};
	uint32_t              src_queue_family{VK_QUEUE_FAMILY_IGNORED};
	uint32_t              dst_queue_family{VK_QUEUE_FAMILY_IGNORED};
	VkImageLayout         old_layout{VK_IMAGE_LAYOUT_UNDEFINED};
	VkImageLayout         new_layout{VK_IMAGE_LAYOUT_UNDEFINED};
};

struct BarrierTableRow
{
	uint64_t              resource_id{0};
	uint32_t              use_index{0};
	uint32_t              operation{0};
	uint32_t              queue{0};
	uint32_t              queue_family{0};
	VkPipelineStageFlags2 stage_mask{0};
	VkAccessFlags2        access_mask{0};
	AccessType            access_type{AccessType::Read};
	BarrierClass          required_barrier{BarrierClass::None};
	uint32_t              barrier_id{0};
	uint32_t              release_barrier_id{0};
	HazardKind            hazard{HazardKind::None};
	uint64_t              sync_point{0};
};

struct BarrierCall
{
	uint32_t              id{0};
	uint32_t              anchor_operation{0};
	Placement             placement{Placement::BeforeOperation};
	uint32_t              queue{0};
	uint32_t              queue_family{0};
	uint32_t              order_key{0};
	std::vector<uint32_t> barrier_ids;
};

struct PlanIssue
{
	IssueCode   code{IssueCode::None};
	Severity    severity{Severity::Error};
	uint64_t    resource_id{0};
	uint32_t    use_index{0};
	uint32_t    operation{0};
	const char *message{""};
};

struct PlanMetrics
{
	uint32_t resource_count{0};
	uint32_t use_count{0};
	uint32_t operation_count{0};
	uint32_t dependency_count{0};
	uint32_t hazard_boundaries{0};
	uint32_t read_read_skipped{0};
	uint32_t barrier_count{0};
	uint32_t barrier_call_count{0};
};

struct BarrierPlan
{
	std::vector<BarrierTableRow>    table;
	std::vector<BarrierRequirement> barriers;
	std::vector<BarrierCall>        calls;
	std::vector<PlanIssue>          issues;
	PlanMetrics                     metrics;
	bool                            has_cycle{false};
	std::vector<uint32_t>           cycle;
};

struct DeriveOutcome
{
	bool         accepted{false};
	PlannerError error{PlannerError::None};
	BarrierPlan  plan;
};

struct ValidationReport
{
	std::vector<PlanIssue> issues;

	bool     ok() const;
	uint32_t error_count() const;
};

struct VulkanDependencyRecord
{
	std::vector<VkBufferMemoryBarrier2> buffer_barriers;
	std::vector<VkImageMemoryBarrier2>  image_barriers;
	VkDependencyInfo                    dependency{};
};

DeriveOutcome derive_frame(const FrameDescription &frame);

ValidationReport validate_frame(const FrameDescription &frame, const BarrierPlan &plan);

VulkanDependencyRecord
    build_vulkan_dependency(const FrameDescription &frame, const BarrierCall &call, const BarrierPlan &plan);

void record_plan_vulkan(VkCommandBuffer         command_buffer,
                        const FrameDescription &frame,
                        const BarrierPlan      &plan,
                        void (*record_barriers)(VkCommandBuffer, const VkDependencyInfo *));

class RecordingBarrierFrame
{
  public:
	uint32_t      add_resource(ResourceSpec resource);
	uint32_t      add_operation(OperationSpec operation);
	void          add_dependency(Dependency dependency);
	uint32_t      record_use(ResourceUse use);
	DeriveOutcome derive() const;

	const FrameDescription &description() const
	{
		return frame_;
	}

  private:
	FrameDescription frame_;
};

std::string barrier_class_name(BarrierClass barrier_class);
std::string barrier_role_name(BarrierRole role);
std::string hazard_name(HazardKind hazard);

}        // namespace vkb::barrier
