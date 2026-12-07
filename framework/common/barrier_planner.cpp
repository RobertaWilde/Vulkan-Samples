#include "barrier_planner.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace vkb::barrier
{
namespace
{

constexpr uint32_t INVALID_USE_INDEX  = std::numeric_limits<uint32_t>::max();
constexpr uint32_t INVALID_BARRIER_ID = kInvalidId;

bool is_write_access(AccessType access_type)
{
	return access_type == AccessType::Write || access_type == AccessType::ReadWrite;
}

bool masks_cover(VkPipelineStageFlags2 required, VkPipelineStageFlags2 provided)
{
	return (required & provided) == required;
}

bool access_covers(VkAccessFlags2 required, VkAccessFlags2 provided)
{
	return (required & provided) == required;
}

const ResourceSpec *find_resource(const FrameDescription &frame, uint64_t resource_id)
{
	for (const ResourceSpec &resource : frame.resources)
	{
		if (resource.id == resource_id)
		{
			return &resource;
		}
	}
	return nullptr;
}

const OperationSpec *find_operation(const FrameDescription &frame, uint32_t operation_id)
{
	for (const OperationSpec &operation : frame.operations)
	{
		if (operation.id == operation_id)
		{
			return &operation;
		}
	}
	return nullptr;
}

uint32_t operation_queue_family(const FrameDescription &frame, const ResourceUse &use, const ResourceSpec *resource)
{
	if (const OperationSpec *operation = find_operation(frame, use.operation))
	{
		return operation->queue_family;
	}
	return resource ? resource->queue_family : VK_QUEUE_FAMILY_IGNORED;
}

std::vector<uint32_t> find_cycle_indices(const FrameDescription &frame)
{
	if (frame.dependencies.empty())
	{
		return {};
	}

	std::unordered_map<uint32_t, std::vector<uint32_t>> graph;
	for (const OperationSpec &operation : frame.operations)
	{
		graph.emplace(operation.id, std::vector<uint32_t>{});
	}
	for (const ResourceUse &use : frame.uses)
	{
		graph.emplace(use.operation, std::vector<uint32_t>{});
	}
	for (const Dependency &dependency : frame.dependencies)
	{
		graph.emplace(dependency.before, std::vector<uint32_t>{});
		graph.emplace(dependency.after, std::vector<uint32_t>{});
		graph[dependency.before].push_back(dependency.after);
	}

	std::unordered_map<uint32_t, uint8_t> color;
	std::vector<uint32_t>                 path;
	std::vector<uint32_t>                 cycle;

	std::function<bool(uint32_t)> visit = [&](uint32_t node) -> bool {
		color[node] = 1;
		path.push_back(node);

		for (uint32_t next : graph[node])
		{
			const uint8_t next_color = color[next];
			if (next_color == 0)
			{
				if (visit(next))
				{
					return true;
				}
			}
			else if (next_color == 1)
			{
				auto begin = std::find(path.begin(), path.end(), next);
				cycle.assign(begin, path.end());
				cycle.push_back(next);
				return true;
			}
		}

		path.pop_back();
		color[node] = 2;
		return false;
	};

	for (const auto &[node, edges] : graph)
	{
		(void) edges;
		if (color[node] == 0 && visit(node))
		{
			return cycle;
		}
	}
	return {};
}

bool has_dependency_path(const FrameDescription &frame, uint32_t before, uint32_t after, bool require_sync_point)
{
	std::unordered_map<uint32_t, std::vector<Dependency>> graph;
	for (const Dependency &dependency : frame.dependencies)
	{
		graph[dependency.before].push_back(dependency);
	}

	std::unordered_set<uint32_t> visited;
	std::vector<uint32_t>        pending{before};
	while (!pending.empty())
	{
		const uint32_t node = pending.back();
		pending.pop_back();
		if (node == after)
		{
			return true;
		}
		if (!visited.insert(node).second)
		{
			continue;
		}
		for (const Dependency &dependency : graph[node])
		{
			if (!require_sync_point || dependency.sync_point != 0)
			{
				pending.push_back(dependency.after);
			}
		}
	}
	return false;
}

uint64_t dependency_sync_point(const FrameDescription &frame, uint32_t before, uint32_t after)
{
	for (const Dependency &dependency : frame.dependencies)
	{
		if (dependency.before == before && dependency.after == after && dependency.sync_point != 0)
		{
			return dependency.sync_point;
		}
	}
	return 0;
}

BarrierClass barrier_class_for(const ResourceSpec &resource)
{
	return resource.kind == ResourceKind::Image ? BarrierClass::ImageMemory : BarrierClass::BufferMemory;
}

HazardKind hazard_between(const ResourceUse &previous, const ResourceUse &current)
{
	const bool previous_write = is_write_access(previous.access);
	const bool current_write  = is_write_access(current.access);

	if (previous.access == AccessType::ReadWrite || current.access == AccessType::ReadWrite)
	{
		return HazardKind::ReadWriteOverlap;
	}
	if (previous_write && current_write)
	{
		return HazardKind::WriteAfterWrite;
	}
	if (previous_write && !current_write)
	{
		return HazardKind::ReadAfterWrite;
	}
	if (!previous_write && current_write)
	{
		return HazardKind::WriteAfterRead;
	}
	return HazardKind::ReadRead;
}

VkImageLayout transition_old_layout(const ResourceUse &previous)
{
	if (previous.layout_after != VK_IMAGE_LAYOUT_UNDEFINED)
	{
		return previous.layout_after;
	}
	return previous.layout;
}

VkImageLayout transition_new_layout(const ResourceUse &current)
{
	if (current.layout != VK_IMAGE_LAYOUT_UNDEFINED)
	{
		return current.layout;
	}
	return current.layout_after;
}

struct ResourceState
{
	bool                  has_pending{false};
	uint32_t              last_use_index{INVALID_USE_INDEX};
	uint32_t              last_operation{0};
	uint32_t              queue{0};
	uint32_t              queue_family{VK_QUEUE_FAMILY_IGNORED};
	AccessType            access_type{AccessType::Read};
	VkPipelineStageFlags2 stages{0};
	VkAccessFlags2        access_mask{0};
	VkImageLayout         layout{VK_IMAGE_LAYOUT_UNDEFINED};
	VkImageLayout         layout_after{VK_IMAGE_LAYOUT_UNDEFINED};

	void set(const ResourceUse &use, uint32_t use_index, uint32_t queue_value, uint32_t family)
	{
		has_pending    = true;
		last_use_index = use_index;
		last_operation = use.operation;
		queue          = queue_value;
		queue_family   = family;
		access_type    = use.access;
		stages         = use.stages;
		access_mask    = use.access_mask;
		layout         = use.layout;
		layout_after   = use.layout_after;
	}

	void merge_read(const ResourceUse &use, uint32_t use_index, uint32_t queue_value, uint32_t family)
	{
		stages |= use.stages;
		access_mask |= use.access_mask;
		if (use.access == AccessType::ReadWrite)
		{
			access_type = AccessType::ReadWrite;
		}
		last_use_index = use_index;
		last_operation = use.operation;
		queue          = queue_value;
		queue_family   = family;
		if (use.layout != VK_IMAGE_LAYOUT_UNDEFINED)
		{
			layout = use.layout;
		}
		if (use.layout_after != VK_IMAGE_LAYOUT_UNDEFINED)
		{
			layout_after = use.layout_after;
		}
	}
};

void add_issue(BarrierPlan &plan,
               IssueCode    code,
               Severity     severity,
               uint64_t     resource_id,
               uint32_t     use_index,
               uint32_t     operation,
               const char  *message)
{
	plan.issues.push_back(PlanIssue{code, severity, resource_id, use_index, operation, message});
}

void add_validation_issue(ValidationReport &report,
                          IssueCode         code,
                          Severity          severity,
                          uint64_t          resource_id,
                          uint32_t          use_index,
                          uint32_t          operation,
                          const char       *message)
{
	report.issues.push_back(PlanIssue{code, severity, resource_id, use_index, operation, message});
}

const char *issue_message(IssueCode code)
{
	switch (code)
	{
		case IssueCode::DependencyCycle:
			return "operation dependency graph contains a cycle";
		case IssueCode::UnknownResource:
			return "resource use references an unknown resource";
		case IssueCode::UnknownOperation:
			return "resource use references an unknown operation";
		case IssueCode::MissingCrossQueueSync:
			return "cross-queue resource access has no synchronization dependency";
		case IssueCode::MissingDependencyPath:
			return "operation dependency path is missing";
		case IssueCode::MissingBarrier:
			return "conflicting resource access is not covered by a barrier";
		case IssueCode::InsufficientStageAccess:
			return "barrier stage/access mask does not cover a resource use";
		case IssueCode::BarrierWithoutCall:
			return "barrier is not referenced by a call";
		case IssueCode::CallWithoutBarrier:
			return "call references a missing barrier";
		case IssueCode::TableMismatch:
			return "barrier table row does not match resource use";
		case IssueCode::UnnecessaryReadReadBarrier:
			return "read-only resource accesses do not require a barrier";
		case IssueCode::None:
			break;
	}
	return "barrier plan validation failed";
}

}        // namespace

bool ValidationReport::ok() const
{
	return std::none_of(
	    issues.begin(), issues.end(), [](const PlanIssue &issue) { return issue.severity == Severity::Error; });
}

uint32_t ValidationReport::error_count() const
{
	return static_cast<uint32_t>(std::count_if(
	    issues.begin(), issues.end(), [](const PlanIssue &issue) { return issue.severity == Severity::Error; }));
}

DeriveOutcome derive_frame(const FrameDescription &frame)
{
	DeriveOutcome outcome;
	BarrierPlan  &plan            = outcome.plan;
	plan.metrics.resource_count   = static_cast<uint32_t>(frame.resources.size());
	plan.metrics.use_count        = static_cast<uint32_t>(frame.uses.size());
	plan.metrics.operation_count  = static_cast<uint32_t>(frame.operations.size());
	plan.metrics.dependency_count = static_cast<uint32_t>(frame.dependencies.size());
	plan.table.reserve(frame.uses.size());
	plan.barriers.reserve(frame.uses.size() * 2);
	plan.calls.reserve(frame.uses.size() * 2);

	plan.cycle = find_cycle_indices(frame);
	if (!plan.cycle.empty())
	{
		plan.has_cycle   = true;
		outcome.accepted = false;
		outcome.error    = PlannerError::DependencyCycle;
		add_issue(plan,
		          IssueCode::DependencyCycle,
		          Severity::Error,
		          0,
		          INVALID_USE_INDEX,
		          0,
		          issue_message(IssueCode::DependencyCycle));
		return outcome;
	}

	std::unordered_map<uint64_t, const ResourceSpec *> resources_by_id;
	resources_by_id.reserve(frame.resources.size() * 2 + 1);
	for (const ResourceSpec &resource : frame.resources)
	{
		resources_by_id.emplace(resource.id, &resource);
	}
	std::unordered_map<uint32_t, const OperationSpec *> operations_by_id;
	operations_by_id.reserve(frame.operations.size() * 2 + 1);
	for (const OperationSpec &operation : frame.operations)
	{
		operations_by_id.emplace(operation.id, &operation);
	}
	auto get_resource = [&](uint64_t resource_id) -> const ResourceSpec * {
		auto found = resources_by_id.find(resource_id);
		return found == resources_by_id.end() ? nullptr : found->second;
	};
	auto get_operation = [&](uint32_t operation_id) -> const OperationSpec * {
		auto found = operations_by_id.find(operation_id);
		return found == operations_by_id.end() ? nullptr : found->second;
	};

	std::unordered_map<uint64_t, ResourceState> states;
	states.reserve(frame.resources.size() * 2 + 1);

	auto append_call = [&](BarrierRequirement &barrier) -> uint32_t {
		BarrierCall call{};
		call.id               = static_cast<uint32_t>(plan.calls.size());
		call.anchor_operation = barrier.anchor_operation;
		call.placement        = barrier.placement;
		call.queue            = 0;
		call.queue_family =
		    barrier.src_queue_family == barrier.dst_queue_family ? barrier.src_queue_family : barrier.dst_queue_family;
		call.order_key = barrier.destination_use_index;
		call.barrier_ids.push_back(barrier.id);
		plan.calls.push_back(call);
		barrier.call_id = call.id;
		return call.id;
	};

	auto emit_barrier = [&](const ResourceSpec   &resource,
	                        const ResourceUse    &source_use,
	                        uint32_t              source_index,
	                        const ResourceUse    &destination_use,
	                        uint32_t              destination_index,
	                        const ResourceState  &source_state,
	                        HazardKind            hazard,
	                        BarrierRole           role,
	                        Placement             placement,
	                        uint32_t              anchor_operation,
	                        VkPipelineStageFlags2 src_stage,
	                        VkAccessFlags2        src_access,
	                        VkPipelineStageFlags2 dst_stage,
	                        VkAccessFlags2        dst_access,
	                        uint32_t              src_family,
	                        uint32_t              dst_family,
	                        VkImageLayout         old_layout,
	                        VkImageLayout         new_layout,
	                        uint64_t              sync_point) -> BarrierRequirement              *{
		BarrierRequirement barrier{};
		barrier.id                    = static_cast<uint32_t>(plan.barriers.size());
		barrier.resource_id           = resource.id;
		barrier.resource_kind         = resource.kind;
		barrier.barrier_class         = barrier_class_for(resource);
		barrier.role                  = role;
		barrier.placement             = placement;
		barrier.anchor_operation      = anchor_operation;
		barrier.source_use_index      = source_index;
		barrier.destination_use_index = destination_index;
		barrier.sync_point            = sync_point;
		barrier.hazard                = hazard;
		barrier.src_stage             = src_stage;
		barrier.src_access            = src_access;
		barrier.dst_stage             = dst_stage;
		barrier.dst_access            = dst_access;
		barrier.src_queue_family      = src_family;
		barrier.dst_queue_family      = dst_family;
		barrier.old_layout            = old_layout;
		barrier.new_layout            = new_layout;
		plan.barriers.push_back(barrier);
		BarrierRequirement *stored = &plan.barriers.back();
		append_call(*stored);
		(void) source_use;
		(void) destination_use;
		(void) source_state;
		return stored;
	};

	for (uint32_t use_index = 0; use_index < frame.uses.size(); ++use_index)
	{
		const ResourceUse  &use      = frame.uses[use_index];
		const ResourceSpec *resource = get_resource(use.resource);
		if (resource == nullptr)
		{
			add_issue(plan,
			          IssueCode::UnknownResource,
			          Severity::Error,
			          use.resource,
			          use_index,
			          use.operation,
			          issue_message(IssueCode::UnknownResource));
		}
		const OperationSpec *operation = get_operation(use.operation);
		if (operation == nullptr && !frame.operations.empty())
		{
			add_issue(plan,
			          IssueCode::UnknownOperation,
			          Severity::Warning,
			          use.resource,
			          use_index,
			          use.operation,
			          issue_message(IssueCode::UnknownOperation));
		}

		const uint32_t queue_value =
		    operation != nullptr ? operation->queue : (resource != nullptr ? resource->queue_family : 0);
		const uint32_t  queue_family = operation != nullptr ?
		                                   operation->queue_family :
		                                   (resource != nullptr ? resource->queue_family : VK_QUEUE_FAMILY_IGNORED);
		BarrierTableRow row{};
		row.resource_id        = use.resource;
		row.use_index          = use_index;
		row.operation          = use.operation;
		row.queue              = queue_value;
		row.queue_family       = queue_family;
		row.stage_mask         = use.stages;
		row.access_mask        = use.access_mask;
		row.access_type        = use.access;
		row.hazard             = HazardKind::None;
		row.barrier_id         = INVALID_BARRIER_ID;
		row.release_barrier_id = INVALID_BARRIER_ID;
		plan.table.push_back(row);
		BarrierTableRow &table_row = plan.table.back();

		if (resource == nullptr)
		{
			continue;
		}

		ResourceState &state = states[use.resource];
		if (!state.has_pending)
		{
			if (resource->kind == ResourceKind::Image)
			{
				const VkImageLayout target_layout = transition_new_layout(use);
				if (target_layout != VK_IMAGE_LAYOUT_UNDEFINED && target_layout != resource->initial_layout)
				{
					BarrierRequirement *barrier               = emit_barrier(*resource,
					                                                         use,
					                                                         use_index,
					                                                         use,
					                                                         use_index,
					                                                         state,
					                                                         HazardKind::LayoutTransition,
					                                                         BarrierRole::Local,
					                                                         Placement::BeforeOperation,
					                                                         use.operation,
					                                                         VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
					                                                         0,
					                                                         use.stages,
					                                                         use.access_mask,
					                                                         VK_QUEUE_FAMILY_IGNORED,
					                                                         VK_QUEUE_FAMILY_IGNORED,
					                                                         resource->initial_layout,
					                                                         target_layout,
					                                                         0);
					table_row.barrier_id                      = barrier->id;
					table_row.required_barrier                = barrier->barrier_class;
					table_row.hazard                          = HazardKind::LayoutTransition;
					plan.calls[barrier->call_id].queue        = queue_value;
					plan.calls[barrier->call_id].queue_family = queue_family;
					plan.metrics.hazard_boundaries++;
				}
			}
			state.set(use, use_index, queue_value, queue_family);
			continue;
		}

		const ResourceUse previous_use     = frame.uses[state.last_use_index];
		const HazardKind  hazard           = hazard_between(previous_use, use);
		const bool        previous_write   = is_write_access(state.access_type);
		const bool        current_write    = is_write_access(use.access);
		const bool        different_queue  = state.queue != queue_value || state.queue_family != queue_family;
		const bool        different_family = state.queue_family != queue_family;
		const bool concurrent_families = !resource->concurrent_queue_families.empty() &&
		                                 std::find(resource->concurrent_queue_families.begin(),
		                                           resource->concurrent_queue_families.end(),
		                                           state.queue_family) != resource->concurrent_queue_families.end() &&
		                                 std::find(resource->concurrent_queue_families.begin(),
		                                           resource->concurrent_queue_families.end(),
		                                           queue_family) != resource->concurrent_queue_families.end();
		const uint64_t sync_point      = dependency_sync_point(frame, state.last_operation, use.operation);

		if (hazard == HazardKind::ReadRead && !previous_write && !current_write)
		{
			table_row.hazard = HazardKind::ReadRead;
			plan.metrics.read_read_skipped++;
			state.merge_read(use, use_index, queue_value, queue_family);
			continue;
		}

		plan.metrics.hazard_boundaries++;
		table_row.hazard = hazard;
		const VkImageLayout old_layout =
		    resource->kind == ResourceKind::Image ? transition_old_layout(previous_use) : VK_IMAGE_LAYOUT_UNDEFINED;
		const VkImageLayout new_layout =
		    resource->kind == ResourceKind::Image ? transition_new_layout(use) : VK_IMAGE_LAYOUT_UNDEFINED;

		if (different_family && !concurrent_families)
		{
			table_row.hazard            = HazardKind::QueueFamilyTransfer;
			table_row.sync_point        = sync_point;
			BarrierRequirement *release = emit_barrier(*resource,
			                                           previous_use,
			                                           state.last_use_index,
			                                           use,
			                                           use_index,
			                                           state,
			                                           HazardKind::QueueFamilyTransfer,
			                                           BarrierRole::Release,
			                                           Placement::AfterOperation,
			                                           state.last_operation,
			                                           state.stages,
			                                           state.access_mask,
			                                           VK_PIPELINE_STAGE_2_NONE,
			                                           0,
			                                           state.queue_family,
			                                           queue_family,
			                                           old_layout,
			                                           new_layout,
			                                           sync_point);
			BarrierRequirement *acquire = emit_barrier(*resource,
			                                           previous_use,
			                                           state.last_use_index,
			                                           use,
			                                           use_index,
			                                           state,
			                                           HazardKind::QueueFamilyTransfer,
			                                           BarrierRole::Acquire,
			                                           Placement::BeforeOperation,
			                                           use.operation,
			                                           VK_PIPELINE_STAGE_2_NONE,
			                                           0,
			                                           use.stages,
			                                           use.access_mask,
			                                           state.queue_family,
			                                           queue_family,
			                                           old_layout,
			                                           new_layout,
			                                           sync_point);

			const uint32_t     release_id      = release->id;
			const uint32_t     release_call_id = release->call_id;
			const uint32_t     acquire_id      = acquire->id;
			const uint32_t     acquire_call_id = acquire->call_id;
			const BarrierClass barrier_class   = acquire->barrier_class;

			table_row.barrier_id                                = acquire_id;
			table_row.release_barrier_id                        = release_id;
			table_row.required_barrier                          = barrier_class;
			plan.table[state.last_use_index].release_barrier_id = release_id;
			plan.table[state.last_use_index].required_barrier   = barrier_class;
			plan.calls[release_call_id].queue                   = state.queue;
			plan.calls[release_call_id].queue_family            = state.queue_family;
			plan.calls[acquire_call_id].queue                   = queue_value;
			plan.calls[acquire_call_id].queue_family            = queue_family;
			if (sync_point == 0 && !has_dependency_path(frame, state.last_operation, use.operation, false))
			{
				add_issue(plan,
				          IssueCode::MissingDependencyPath,
				          Severity::Warning,
				          use.resource,
				          use_index,
				          use.operation,
				          issue_message(IssueCode::MissingDependencyPath));
			}
			state.set(use, use_index, queue_value, queue_family);
			continue;
		}

		if (different_queue)
		{
			table_row.hazard            = HazardKind::CrossQueueSynchronization;
			table_row.sync_point        = sync_point;
			BarrierRequirement *release = emit_barrier(*resource,
			                                           previous_use,
			                                           state.last_use_index,
			                                           use,
			                                           use_index,
			                                           state,
			                                           HazardKind::CrossQueueSynchronization,
			                                           BarrierRole::Release,
			                                           Placement::AfterOperation,
			                                           state.last_operation,
			                                           state.stages,
			                                           state.access_mask,
			                                           VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
			                                           0,
			                                           VK_QUEUE_FAMILY_IGNORED,
			                                           VK_QUEUE_FAMILY_IGNORED,
			                                           old_layout,
			                                           new_layout,
			                                           sync_point);
			BarrierRequirement *acquire = emit_barrier(*resource,
			                                           previous_use,
			                                           state.last_use_index,
			                                           use,
			                                           use_index,
			                                           state,
			                                           HazardKind::CrossQueueSynchronization,
			                                           BarrierRole::Acquire,
			                                           Placement::BeforeOperation,
			                                           use.operation,
			                                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
			                                           0,
			                                           use.stages,
			                                           use.access_mask,
			                                           VK_QUEUE_FAMILY_IGNORED,
			                                           VK_QUEUE_FAMILY_IGNORED,
			                                           old_layout,
			                                           new_layout,
			                                           sync_point);

			const uint32_t     release_id      = release->id;
			const uint32_t     release_call_id = release->call_id;
			const uint32_t     acquire_id      = acquire->id;
			const uint32_t     acquire_call_id = acquire->call_id;
			const BarrierClass barrier_class   = acquire->barrier_class;

			table_row.barrier_id                                = acquire_id;
			table_row.release_barrier_id                        = release_id;
			table_row.required_barrier                          = barrier_class;
			plan.table[state.last_use_index].release_barrier_id = release_id;
			plan.table[state.last_use_index].required_barrier   = barrier_class;
			plan.calls[release_call_id].queue                   = state.queue;
			plan.calls[release_call_id].queue_family            = state.queue_family;
			plan.calls[acquire_call_id].queue                   = queue_value;
			plan.calls[acquire_call_id].queue_family            = queue_family;
			state.set(use, use_index, queue_value, queue_family);
			continue;
		}

		BarrierRequirement *barrier               = emit_barrier(*resource,
		                                                         previous_use,
		                                                         state.last_use_index,
		                                                         use,
		                                                         use_index,
		                                                         state,
		                                                         hazard,
		                                                         BarrierRole::Local,
		                                                         Placement::BeforeOperation,
		                                                         use.operation,
		                                                         state.stages,
		                                                         state.access_mask,
		                                                         use.stages,
		                                                         use.access_mask,
		                                                         VK_QUEUE_FAMILY_IGNORED,
		                                                         VK_QUEUE_FAMILY_IGNORED,
		                                                         old_layout,
		                                                         new_layout,
		                                                         sync_point);
		table_row.barrier_id                      = barrier->id;
		table_row.required_barrier                = barrier->barrier_class;
		table_row.sync_point                      = sync_point;
		plan.calls[barrier->call_id].queue        = queue_value;
		plan.calls[barrier->call_id].queue_family = queue_family;
		state.set(use, use_index, queue_value, queue_family);
	}

	plan.metrics.barrier_count      = static_cast<uint32_t>(plan.barriers.size());
	plan.metrics.barrier_call_count = static_cast<uint32_t>(plan.calls.size());
	outcome.accepted =
	    plan.issues.empty() || std::none_of(plan.issues.begin(), plan.issues.end(), [](const PlanIssue &issue) {
		    return issue.severity == Severity::Error;
	    });
	outcome.error = outcome.accepted ? PlannerError::None : PlannerError::DependencyCycle;
	if (!outcome.accepted)
	{
		outcome.error = PlannerError::InvalidDependency;
	}
	return outcome;
}

ValidationReport validate_frame(const FrameDescription &frame, const BarrierPlan &plan)
{
	ValidationReport report;
	auto issue = [&](IssueCode code, Severity severity, uint64_t resource_id, uint32_t use_index, uint32_t operation) {
		add_validation_issue(report, code, severity, resource_id, use_index, operation, issue_message(code));
	};

	const std::vector<uint32_t> cycle = find_cycle_indices(frame);
	if (!cycle.empty() || plan.has_cycle)
	{
		issue(IssueCode::DependencyCycle, Severity::Error, 0, INVALID_USE_INDEX, 0);
	}

	if (plan.table.size() != frame.uses.size())
	{
		issue(IssueCode::TableMismatch, Severity::Error, 0, INVALID_USE_INDEX, 0);
	}

	std::unordered_map<uint32_t, const BarrierRequirement *> barrier_by_id;
	barrier_by_id.reserve(plan.barriers.size() * 2 + 1);
	for (const BarrierRequirement &barrier : plan.barriers)
	{
		if (barrier_by_id.emplace(barrier.id, &barrier).second == false)
		{
			issue(IssueCode::TableMismatch,
			      Severity::Error,
			      barrier.resource_id,
			      barrier.destination_use_index,
			      barrier.anchor_operation);
		}
		const ResourceSpec *resource = find_resource(frame, barrier.resource_id);
		if (resource == nullptr)
		{
			issue(IssueCode::UnknownResource,
			      Severity::Error,
			      barrier.resource_id,
			      barrier.destination_use_index,
			      barrier.anchor_operation);
			continue;
		}
		if (barrier.barrier_class != barrier_class_for(*resource))
		{
			issue(IssueCode::TableMismatch,
			      Severity::Error,
			      barrier.resource_id,
			      barrier.destination_use_index,
			      barrier.anchor_operation);
		}
		if (barrier.call_id >= plan.calls.size())
		{
			issue(IssueCode::BarrierWithoutCall,
			      Severity::Error,
			      barrier.resource_id,
			      barrier.destination_use_index,
			      barrier.anchor_operation);
		}
		else
		{
			const BarrierCall &call = plan.calls[barrier.call_id];
			const bool         referenced =
			    std::find(call.barrier_ids.begin(), call.barrier_ids.end(), barrier.id) != call.barrier_ids.end();
			if (!referenced)
			{
				issue(IssueCode::BarrierWithoutCall,
				      Severity::Error,
				      barrier.resource_id,
				      barrier.destination_use_index,
				      barrier.anchor_operation);
			}
		}
		if (barrier.source_use_index >= frame.uses.size() || barrier.destination_use_index >= frame.uses.size())
		{
			issue(IssueCode::TableMismatch,
			      Severity::Error,
			      barrier.resource_id,
			      barrier.destination_use_index,
			      barrier.anchor_operation);
			continue;
		}
		const ResourceUse &source      = frame.uses[barrier.source_use_index];
		const ResourceUse &destination = frame.uses[barrier.destination_use_index];
		const bool         source_covers =
		    masks_cover(source.stages, barrier.src_stage) && access_covers(source.access_mask, barrier.src_access);
		const bool destination_covers = masks_cover(destination.stages, barrier.dst_stage) &&
		                                access_covers(destination.access_mask, barrier.dst_access);
		if (barrier.role == BarrierRole::Local && (!source_covers || !destination_covers))
		{
			const bool source_is_prior_use = barrier.source_use_index != barrier.destination_use_index;
			const bool source_valid        = !source_is_prior_use || source_covers;
			if (!source_valid || !destination_covers)
			{
				issue(IssueCode::InsufficientStageAccess,
				      Severity::Error,
				      barrier.resource_id,
				      barrier.source_use_index,
				      source.operation);
			}
		}
		if (barrier.role == BarrierRole::Release && !source_covers)
		{
			issue(IssueCode::InsufficientStageAccess,
			      Severity::Error,
			      barrier.resource_id,
			      barrier.source_use_index,
			      source.operation);
		}
		if (barrier.role == BarrierRole::Acquire && !destination_covers)
		{
			issue(IssueCode::InsufficientStageAccess,
			      Severity::Error,
			      barrier.resource_id,
			      barrier.destination_use_index,
			      destination.operation);
		}
	}

	for (const BarrierCall &call : plan.calls)
	{
		for (uint32_t barrier_id : call.barrier_ids)
		{
			auto found = barrier_by_id.find(barrier_id);
			if (found == barrier_by_id.end())
			{
				issue(IssueCode::CallWithoutBarrier, Severity::Error, 0, INVALID_USE_INDEX, call.anchor_operation);
			}
			else if (found->second->call_id != call.id)
			{
				issue(IssueCode::BarrierWithoutCall,
				      Severity::Error,
				      found->second->resource_id,
				      found->second->destination_use_index,
				      call.anchor_operation);
			}
		}
	}

	for (uint32_t row_index = 0; row_index < plan.table.size() && row_index < frame.uses.size(); ++row_index)
	{
		const BarrierTableRow &row = plan.table[row_index];
		const ResourceUse     &use = frame.uses[row_index];
		if (row.use_index != row_index || row.resource_id != use.resource || row.operation != use.operation ||
		    row.stage_mask != use.stages || row.access_mask != use.access_mask || row.access_type != use.access)
		{
			issue(IssueCode::TableMismatch, Severity::Error, use.resource, row_index, use.operation);
		}
		if (row.barrier_id != INVALID_BARRIER_ID)
		{
			auto found = barrier_by_id.find(row.barrier_id);
			if (found == barrier_by_id.end())
			{
				issue(IssueCode::MissingBarrier, Severity::Error, row.resource_id, row_index, row.operation);
			}
			else if (row.required_barrier != found->second->barrier_class)
			{
				issue(IssueCode::TableMismatch, Severity::Error, row.resource_id, row_index, row.operation);
			}
		}
		if (row.release_barrier_id != INVALID_BARRIER_ID)
		{
			auto found = barrier_by_id.find(row.release_barrier_id);
			if (found == barrier_by_id.end() || found->second->role != BarrierRole::Release)
			{
				issue(IssueCode::MissingBarrier, Severity::Error, row.resource_id, row_index, row.operation);
			}
		}
	}

	std::unordered_map<uint64_t, uint32_t> last_use_by_resource;
	last_use_by_resource.reserve(frame.uses.size() * 2 + 1);
	for (uint32_t use_index = 0; use_index < frame.uses.size(); ++use_index)
	{
		const ResourceUse &current     = frame.uses[use_index];
		auto               previous_it = last_use_by_resource.find(current.resource);
		if (previous_it == last_use_by_resource.end())
		{
			last_use_by_resource.emplace(current.resource, use_index);
			continue;
		}
		const uint32_t     previous_index      = previous_it->second;
		const ResourceUse &previous            = frame.uses[previous_index];
		last_use_by_resource[current.resource] = use_index;

		const HazardKind hazard = hazard_between(previous, current);
		if (hazard == HazardKind::ReadRead)
		{
			continue;
		}

		const ResourceSpec  *resource           = find_resource(frame, current.resource);
		const uint32_t       previous_family    = operation_queue_family(frame, previous, resource);
		const uint32_t       current_family     = operation_queue_family(frame, current, resource);
		const OperationSpec *previous_operation = find_operation(frame, previous.operation);
		const OperationSpec *current_operation  = find_operation(frame, current.operation);
		const uint32_t previous_queue  = previous_operation != nullptr ? previous_operation->queue : previous_family;
		const uint32_t current_queue   = current_operation != nullptr ? current_operation->queue : current_family;
		bool           covered         = false;
		bool           release_covered = false;
		bool           acquire_covered = false;
		for (const BarrierRequirement &barrier : plan.barriers)
		{
			if (barrier.resource_id != current.resource)
			{
				continue;
			}
			const bool pair_matches =
			    (barrier.source_use_index == previous_index && barrier.destination_use_index == use_index);
			if (!pair_matches)
			{
				continue;
			}
			const bool masks_ok = masks_cover(previous.stages, barrier.src_stage) &&
			                      access_covers(previous.access_mask, barrier.src_access) &&
			                      masks_cover(current.stages, barrier.dst_stage) &&
			                      access_covers(current.access_mask, barrier.dst_access);
			if (masks_ok)
			{
				covered = true;
			}
			if (barrier.role == BarrierRole::Release && masks_cover(previous.stages, barrier.src_stage) &&
			    access_covers(previous.access_mask, barrier.src_access))
			{
				release_covered = true;
			}
			if (barrier.role == BarrierRole::Acquire && masks_cover(current.stages, barrier.dst_stage) &&
			    access_covers(current.access_mask, barrier.dst_access))
			{
				acquire_covered = true;
			}
		}

		if (previous_family != current_family)
		{
			if (!release_covered || !acquire_covered)
			{
				issue(
				    IssueCode::MissingCrossQueueSync, Severity::Error, current.resource, use_index, current.operation);
			}
			const bool external_sync = dependency_sync_point(frame, previous.operation, current.operation) != 0 ||
			                           has_dependency_path(frame, previous.operation, current.operation, true);
			if (!external_sync)
			{
				issue(
				    IssueCode::MissingCrossQueueSync, Severity::Error, current.resource, use_index, current.operation);
			}
		}
		else if (previous_queue != current_queue)
		{
			const bool external_sync = dependency_sync_point(frame, previous.operation, current.operation) != 0 ||
			                           has_dependency_path(frame, previous.operation, current.operation, true);
			if (!external_sync && !covered)
			{
				issue(
				    IssueCode::MissingCrossQueueSync, Severity::Error, current.resource, use_index, current.operation);
			}
		}
		else if (!covered)
		{
			issue(IssueCode::MissingBarrier, Severity::Error, current.resource, use_index, current.operation);
		}
	}

	return report;
}

VulkanDependencyRecord
    build_vulkan_dependency(const FrameDescription &frame, const BarrierCall &call, const BarrierPlan &plan)
{
	VulkanDependencyRecord record;
	for (uint32_t barrier_id : call.barrier_ids)
	{
		const BarrierRequirement *barrier = nullptr;
		for (const BarrierRequirement &candidate : plan.barriers)
		{
			if (candidate.id == barrier_id)
			{
				barrier = &candidate;
				break;
			}
		}
		if (barrier == nullptr)
		{
			continue;
		}
		const ResourceSpec *resource = find_resource(frame, barrier->resource_id);
		if (barrier->barrier_class == BarrierClass::BufferMemory)
		{
			VkBufferMemoryBarrier2 out{};
			out.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
			out.pNext               = nullptr;
			out.srcStageMask        = barrier->src_stage;
			out.dstStageMask        = barrier->dst_stage;
			out.srcAccessMask       = barrier->src_access;
			out.dstAccessMask       = barrier->dst_access;
			out.srcQueueFamilyIndex = barrier->src_queue_family;
			out.dstQueueFamilyIndex = barrier->dst_queue_family;
			out.buffer              = resource != nullptr && resource->buffer != VK_NULL_HANDLE ?
			                              resource->buffer :
			                              reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(barrier->resource_id) + 1);
			out.offset              = 0;
			out.size                = VK_WHOLE_SIZE;
			record.buffer_barriers.push_back(out);
		}
		else if (barrier->barrier_class == BarrierClass::ImageMemory)
		{
			VkImageMemoryBarrier2   out{};
			VkImageSubresourceRange subresource_range =
			    resource != nullptr ?
			        resource->subresource_range :
			        VkImageSubresourceRange{
			            VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
			if (subresource_range.aspectMask == 0)
			{
				subresource_range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			}
			if (subresource_range.levelCount == 0)
			{
				subresource_range.levelCount = VK_REMAINING_MIP_LEVELS;
			}
			if (subresource_range.layerCount == 0)
			{
				subresource_range.layerCount = VK_REMAINING_ARRAY_LAYERS;
			}
			out.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			out.pNext               = nullptr;
			out.srcStageMask        = barrier->src_stage;
			out.dstStageMask        = barrier->dst_stage;
			out.srcAccessMask       = barrier->src_access;
			out.dstAccessMask       = barrier->dst_access;
			out.oldLayout           = barrier->old_layout;
			out.newLayout           = barrier->new_layout;
			out.srcQueueFamilyIndex = barrier->src_queue_family;
			out.dstQueueFamilyIndex = barrier->dst_queue_family;
			out.image               = resource != nullptr && resource->image != VK_NULL_HANDLE ?
			                              resource->image :
			                              reinterpret_cast<VkImage>(static_cast<uintptr_t>(barrier->resource_id) + 1);
			out.subresourceRange    = subresource_range;
			record.image_barriers.push_back(out);
		}
	}

	record.dependency.sType                    = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
	record.dependency.pNext                    = nullptr;
	record.dependency.dependencyFlags          = 0;
	record.dependency.memoryBarrierCount       = 0;
	record.dependency.pMemoryBarriers          = nullptr;
	record.dependency.bufferMemoryBarrierCount = static_cast<uint32_t>(record.buffer_barriers.size());
	record.dependency.pBufferMemoryBarriers    = record.buffer_barriers.data();
	record.dependency.imageMemoryBarrierCount  = static_cast<uint32_t>(record.image_barriers.size());
	record.dependency.pImageMemoryBarriers     = record.image_barriers.data();
	return record;
}

void record_plan_vulkan(VkCommandBuffer         command_buffer,
                        const FrameDescription &frame,
                        const BarrierPlan      &plan,
                        void (*record_barriers)(VkCommandBuffer, const VkDependencyInfo *))
{
	if (record_barriers == nullptr)
	{
		return;
	}
	for (const BarrierCall &call : plan.calls)
	{
		VulkanDependencyRecord record = build_vulkan_dependency(frame, call, plan);
		record_barriers(command_buffer, &record.dependency);
	}
}

uint32_t RecordingBarrierFrame::add_resource(ResourceSpec resource)
{
	frame_.resources.push_back(std::move(resource));
	return static_cast<uint32_t>(frame_.resources.size() - 1);
}

uint32_t RecordingBarrierFrame::add_operation(OperationSpec operation)
{
	frame_.operations.push_back(operation);
	return static_cast<uint32_t>(frame_.operations.size() - 1);
}

void RecordingBarrierFrame::add_dependency(Dependency dependency)
{
	frame_.dependencies.push_back(dependency);
}

uint32_t RecordingBarrierFrame::record_use(ResourceUse use)
{
	frame_.uses.push_back(use);
	return static_cast<uint32_t>(frame_.uses.size() - 1);
}

DeriveOutcome RecordingBarrierFrame::derive() const
{
	return derive_frame(frame_);
}

std::string barrier_class_name(BarrierClass barrier_class)
{
	switch (barrier_class)
	{
		case BarrierClass::None:
			return "None";
		case BarrierClass::BufferMemory:
			return "BufferMemory";
		case BarrierClass::ImageMemory:
			return "ImageMemory";
	}
	return "Unknown";
}

std::string barrier_role_name(BarrierRole role)
{
	switch (role)
	{
		case BarrierRole::Local:
			return "Local";
		case BarrierRole::Release:
			return "Release";
		case BarrierRole::Acquire:
			return "Acquire";
	}
	return "Unknown";
}

std::string hazard_name(HazardKind hazard)
{
	switch (hazard)
	{
		case HazardKind::None:
			return "None";
		case HazardKind::ReadRead:
			return "ReadRead";
		case HazardKind::ReadAfterWrite:
			return "ReadAfterWrite";
		case HazardKind::WriteAfterRead:
			return "WriteAfterRead";
		case HazardKind::WriteAfterWrite:
			return "WriteAfterWrite";
		case HazardKind::ReadWriteOverlap:
			return "ReadWriteOverlap";
		case HazardKind::LayoutTransition:
			return "LayoutTransition";
		case HazardKind::QueueFamilyTransfer:
			return "QueueFamilyTransfer";
		case HazardKind::CrossQueueSynchronization:
			return "CrossQueueSynchronization";
	}
	return "Unknown";
}

}        // namespace vkb::barrier
