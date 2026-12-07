/* Copyright (c) 2026, Arm Limited and Contributors
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 the "License";
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// This module implements pipeline layout compatibility grouping for Vulkan-Samples.
//
// A pipeline layout is described by a `PipelineLayoutSignature`: the coverage of
// descriptor sets/bindings (set index, binding index, descriptor type, stage
// flags, descriptor count and binding flags) together with the push constant
// ranges. Two pipelines whose layouts share the same signature (including push
// constant ranges) are assigned to the same `CompatibilityGroup`; descriptor sets
// bound against the canonical layout of that group stay valid for every pipeline
// in the group, so switching between them does not require rebinding resources.
//
// The `PipelineLayoutCompatibilityTable` is the "pipeline - layout signature -
// compatibility group" table: one row per pipeline created through the framework,
// recording its layout instance, its signature digest and the group it was assigned
// to at creation time. It also produces reuse suggestions (reuse the canonical
// layout of a compatible group, reuse a shared layout instance, or split an
// oversized group).
//
// The core logic intentionally depends only on the C++ standard library so that
// it can be unit tested and benchmarked without a Vulkan device or headers. When
// <vulkan/vulkan.h> is reachable the small conversion helpers at the bottom of this
// header are enabled.

#if defined(__has_include)
#	if __has_include(<vulkan/vulkan.h>)
#		define VKB_PLC_VULKAN_AVAILABLE 1
#		include <vulkan/vulkan.h>
#	endif
#endif

namespace vkb
{
/**
 * @brief Signature of a single descriptor binding.
 *
 * `descriptor_type`, `stage_flags` and `binding_flags` store the raw Vulkan enum
 * values (`VkDescriptorType`, `VkShaderStageFlags`, `VkDescriptorBindingFlags`) so
 * that the core module does not need to include the Vulkan headers.
 */
struct LayoutBindingSignature
{
	uint32_t binding          = 0;
	uint32_t descriptor_type  = 0;
	uint32_t stage_flags      = 0;
	uint32_t descriptor_count = 1;
	uint32_t binding_flags    = 0;

	bool operator==(const LayoutBindingSignature &other) const;
	bool operator!=(const LayoutBindingSignature &other) const;
};

/**
 * @brief Signature of one descriptor set: its set index and the bindings it covers.
 */
struct LayoutSetSignature
{
	uint32_t                            set_index = 0;
	std::vector<LayoutBindingSignature> bindings;

	bool operator==(const LayoutSetSignature &other) const;
};

/**
 * @brief Signature of one push constant range.
 */
struct PushConstantRangeSignature
{
	uint32_t stage_flags = 0;
	uint32_t offset      = 0;
	uint32_t size        = 0;

	bool operator==(const PushConstantRangeSignature &other) const;
	bool operator<(const PushConstantRangeSignature &other) const;
};

/**
 * @brief Canonical fingerprint of a `VkPipelineLayout`: set/binding coverage plus
 *        push constant ranges.
 */
struct PipelineLayoutSignature
{
	std::vector<LayoutSetSignature>         sets;
	std::vector<PushConstantRangeSignature> push_constant_ranges;

	/// Sort sets, bindings and push constant ranges into canonical order.
	void normalize();

	/// True for a layout with no descriptor sets and no push constant ranges.
	bool empty() const;

	/// Deterministic binary encoding used as the grouping key.
	std::string canonical_key() const;

	/// FNV-1a 64-bit digest of `canonical_key()`.
	uint64_t digest() const;

	/// Compact human readable description used by the printed table.
	std::string describe() const;
};

/**
 * @brief Direction of the set/binding coverage relationship between two signatures.
 */
enum class LayoutCoverage
{
	Equal,           ///< Identical set/binding coverage with matching descriptors.
	ACoversB,        ///< The first signature covers every set/binding of the second (it may have extras).
	BCoversA,        ///< The second signature covers every set/binding of the first.
	Different        ///< Sets/bindings are missing or the same binding is described differently.
};

/**
 * @brief Kind of difference found while comparing two layout signatures.
 */
enum class LayoutDifferenceKind
{
	MissingSet,
	ExtraSet,
	MissingBinding,
	ExtraBinding,
	BindingDescriptorMismatch,
	PushConstantRangeMismatch
};

struct LayoutDifference
{
	LayoutDifferenceKind kind      = LayoutDifferenceKind::MissingSet;
	uint32_t             set_index = 0;
	uint32_t             binding   = 0;
	std::string          message;
};

/**
 * @brief Result of a compatibility analysis between two layout signatures.
 */
struct LayoutCompatibilityReport
{
	/// True when the signatures are canonically identical, push constants included;
	/// this is the condition used to assign the same compatibility group.
	bool group_compatible = false;

	/// True when set/binding coverage (without push constants) is exactly equal.
	bool set_binding_coverage_equal = false;

	/// True when the push constant ranges are identical.
	bool push_constants_match = false;

	LayoutCoverage coverage = LayoutCoverage::Different;

	std::vector<LayoutDifference> differences;

	std::string describe() const;
};

/**
 * @brief Compare two layout signatures by set/binding coverage and push constants.
 */
LayoutCompatibilityReport analyze_layout_compatibility(const PipelineLayoutSignature &first,
                                                       const PipelineLayoutSignature &second);

/// Strict group compatibility: canonical equality of the whole signature.
bool are_layouts_compatible(const PipelineLayoutSignature &first, const PipelineLayoutSignature &second);

/// True when `covering` contains every set/binding of `covered` with matching descriptors.
bool signature_covers(const PipelineLayoutSignature &covering, const PipelineLayoutSignature &covered);

/**
 * @brief Action recommended by the compatibility table for a pipeline creation.
 */
enum class ReuseAction
{
	CreateGroupAndLayout,               ///< No compatible group exists; a new group and layout are needed.
	ReuseCompatibleLayout,              ///< Join an existing group and reuse its canonical layout.
	ReuseSharedLayoutInstance,          ///< The exact layout instance is already shared by other pipelines.
	ReviewCoverageConsolidation,        ///< Coverage overlap with another group suggests a consolidation review.
	SplitOversizedGroup                 ///< A group crossed the configured size guard.
};

struct ReuseSuggestion
{
	ReuseAction action               = ReuseAction::CreateGroupAndLayout;
	uint32_t    group_id             = 0;
	uint64_t    pipeline_id          = 0;
	uint64_t    layout_id            = 0;
	uint32_t    group_pipeline_count = 0;
	uint32_t    max_group_pipelines  = 0;
	std::string message;
};

/**
 * @brief Tunables for grouping and boundary guards.
 */
struct CompatibilityGroupPolicy
{
	/// Warn (and emit a split suggestion) once a group holds more than this many
	/// pipelines. 0 disables the oversized-group guard.
	uint32_t max_group_pipelines = 64;
};

/**
 * @brief One row of the "pipeline - layout signature - compatibility group" table.
 */
struct PipelineLayoutTableRow
{
	uint64_t                pipeline_id = 0;        ///< `VkPipeline` handle value or caller supplied unique id.
	std::string             pipeline_name;
	uint64_t                layout_id = 0;        ///< `VkPipelineLayout` handle value or layout registry id.
	std::string             layout_name;
	PipelineLayoutSignature signature;
	uint64_t                signature_digest = 0;
	uint32_t                group_id         = 0;
	uint64_t                sequence         = 0;
};

/**
 * @brief A compatibility group: all pipelines whose layout signatures are equal.
 */
struct CompatibilityGroup
{
	uint32_t                id               = 0;
	uint64_t                signature_digest = 0;
	PipelineLayoutSignature signature;
	uint64_t                canonical_layout_id = 0;        ///< First/recommended reusable layout instance.
	std::string             canonical_layout_name;
	std::vector<uint64_t>   pipeline_ids;
	std::vector<uint64_t>   layout_ids;
	bool                    oversized = false;
};

/**
 * @brief Input record for grouping a pipeline at creation time.
 */
struct PipelineCreationRecord
{
	uint64_t                pipeline_id = 0;
	std::string             pipeline_name;
	uint64_t                layout_id = 0;
	std::string             layout_name;
	PipelineLayoutSignature signature;
};

/**
 * @brief Outcome of registering one pipeline.
 */
struct PipelineGroupingResult
{
	PipelineLayoutTableRow       row;
	uint32_t                     group_id               = 0;
	bool                         created_group          = false;
	bool                         reused_layout_instance = false;
	ReuseSuggestion              suggestion;
	std::vector<ReuseSuggestion> notices;
};

struct GroupingBatchReport
{
	size_t                pipelines         = 0;
	size_t                new_groups        = 0;
	size_t                joined_groups     = 0;
	size_t                reuse_suggestions = 0;
	size_t                oversized_groups  = 0;
	std::vector<uint32_t> group_ids;
};

struct CompatibilityTableStats
{
	size_t pipeline_rows            = 0;
	size_t distinct_layouts         = 0;
	size_t compatibility_groups     = 0;
	size_t reused_layout_references = 0;
	size_t oversized_groups         = 0;
};

/**
 * @brief The pipeline/layout-signature/compatibility-group table.
 *
 * Usage at pipeline creation:
 * @code
 * PipelineLayoutCompatibilityTable table;
 * PipelineCreationRecord record{...};
 * auto result = table.register_pipeline(record);
 * if (result.suggestion.action == ReuseAction::ReuseCompatibleLayout) { ... }
 * @endcode
 *
 * Group assignment is expected O(total signature size) per pipeline thanks to the
 * canonical key hash map; 1000 pipelines group in a few milliseconds.
 */
class PipelineLayoutCompatibilityTable
{
  public:
	explicit PipelineLayoutCompatibilityTable(CompatibilityGroupPolicy policy = {});

	/// Group a single pipeline at creation time. Idempotent per `pipeline_id`.
	PipelineGroupingResult register_pipeline(const PipelineCreationRecord &record);

	/// Group a batch of pipelines (used by tooling, replay and the performance check).
	GroupingBatchReport register_pipelines(const std::vector<PipelineCreationRecord> &records);

	/// Record a layout instance when the `VkPipelineLayout` is created. Idempotent
	/// per `layout_id`; ensures a group exists for the signature.
	uint32_t register_layout_instance(uint64_t                       layout_id,
	                                  const PipelineLayoutSignature &signature,
	                                  const std::string             &layout_name = {});

	const std::vector<PipelineLayoutTableRow> &rows() const
	{
		return rows_;
	}
	const std::vector<CompatibilityGroup> &groups() const
	{
		return groups_view_;
	}
	const std::vector<ReuseSuggestion> &suggestions() const
	{
		return suggestions_;
	}

	const CompatibilityGroup     *find_group(uint32_t group_id) const;
	const PipelineLayoutTableRow *find_row(uint64_t pipeline_id) const;

	/// Compatibility report between two registered pipelines.
	LayoutCompatibilityReport check_pipelines(uint64_t first_pipeline, uint64_t second_pipeline) const;

	/// Compatibility report between two registered layout instances.
	LayoutCompatibilityReport check_layouts(uint64_t first_layout, uint64_t second_layout) const;

	/// Pairwise coverage scan over all groups; returns consolidation advice for
	/// signatures that overlap by set/binding coverage without being identical.
	std::vector<ReuseSuggestion> build_coverage_suggestions() const;

	/// Returns a list of structural integrity problems (empty when the table is consistent).
	std::vector<std::string> check_integrity() const;

	CompatibilityTableStats stats() const;

	/// Render the "pipeline - signature - group" table as plain text.
	std::string format_table() const;

	/// Render the compatibility groups with their members as plain text.
	std::string format_groups() const;

	const CompatibilityGroupPolicy &policy() const
	{
		return policy_;
	}
	void set_policy(const CompatibilityGroupPolicy &policy);

	/// Remove all rows, groups and suggestions.
	void clear();

  private:
	struct GroupState
	{
		CompatibilityGroup           info;
		std::string                  canonical_key;
		std::unordered_set<uint64_t> pipeline_id_set;
		std::unordered_set<uint64_t> layout_id_set;
		bool                         oversize_notice_emitted = false;
	};

	GroupState     &ensure_group(const PipelineLayoutSignature &signature, const std::string &key, uint64_t digest);
	void            evaluate_oversize(GroupState &group, PipelineGroupingResult &result);
	void            append_suggestion(const ReuseSuggestion &suggestion);
	ReuseSuggestion make_suggestion(ReuseAction       action,
	                                uint32_t          group_id,
	                                uint64_t          pipeline_id,
	                                uint64_t          layout_id,
	                                const GroupState &group,
	                                std::string       message) const;
	void            refresh_groups_view();

	CompatibilityGroupPolicy                  policy_;
	std::vector<PipelineLayoutTableRow>       rows_;
	std::vector<GroupState>                   group_states_;
	mutable std::vector<CompatibilityGroup>   groups_view_;
	std::unordered_map<std::string, uint32_t> key_to_group_id_;
	std::unordered_map<uint32_t, size_t>      group_id_index_;
	std::unordered_map<uint64_t, size_t>      pipeline_row_index_;
	std::unordered_map<uint64_t, uint32_t>    layout_group_id_;
	std::unordered_set<uint64_t>              known_layout_ids_;
	std::unordered_map<uint64_t, size_t>      layout_pipeline_counts_;
	std::vector<ReuseSuggestion>              suggestions_;
	uint64_t                                  sequence_      = 0;
	uint32_t                                  next_group_id_ = 1;
	mutable std::mutex                        mutex_;
};

#if defined(VKB_PLC_VULKAN_AVAILABLE)
/**
 * @brief Convert a `VkDescriptorSetLayoutBinding` into a signature binding.
 */
inline LayoutBindingSignature make_layout_binding_signature(const VkDescriptorSetLayoutBinding &binding,
                                                            VkDescriptorBindingFlags            binding_flags = 0)
{
	LayoutBindingSignature signature;
	signature.binding          = binding.binding;
	signature.descriptor_type  = static_cast<uint32_t>(binding.descriptorType);
	signature.stage_flags      = static_cast<uint32_t>(binding.stageFlags);
	signature.descriptor_count = binding.descriptorCount;
	signature.binding_flags    = static_cast<uint32_t>(binding_flags);
	return signature;
}

/**
 * @brief Convert a `VkPushConstantRange` into a signature range.
 */
inline PushConstantRangeSignature make_push_constant_range_signature(const VkPushConstantRange &range)
{
	return PushConstantRangeSignature{static_cast<uint32_t>(range.stageFlags), range.offset, range.size};
}
#endif
}        // namespace vkb
