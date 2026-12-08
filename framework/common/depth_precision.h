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

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace vkb::depth
{
// The acceptance ratio is far distance / near distance.  The terrain mesh is
// 128 units across, so 0.1 keeps the close geometry usable while a ratio of
// 100000 keeps distant terrain inside the frustum at extreme free-camera
// positions.  Reversed-Z maps the dense end of the floating point depth
// distribution onto the near plane, so widening the far plane this much does
// not measurably change precision over the visible terrain.
inline constexpr float kRequiredNearFarRatio = 100000.0f;
inline constexpr float kTerrainNearClip       = 0.1f;
inline constexpr float kTerrainFarClip        = kTerrainNearClip * kRequiredNearFarRatio;

// Models the reversed-Z convention used by the Vulkan samples:
// Camera::set_perspective(fov, aspect, far_distance, near_distance) is called
// with the distances swapped, GLM is configured for Vulkan's 0..1 depth range,
// and the pipeline compares with VK_COMPARE_OP_GREATER against a clear of 0.
class ReversedDepthRange
{
  public:
	constexpr ReversedDepthRange(float near_distance, float far_distance) :
	    near_distance_(near_distance),
	    far_distance_(far_distance)
	{
	}

	constexpr float near_distance() const
	{
		return near_distance_;
	}

	constexpr float far_distance() const
	{
		return far_distance_;
	}

	constexpr float ratio() const
	{
		return far_distance_ / near_distance_;
	}

	// Depth stored in a D32_SFLOAT or normalized depth attachment.  Near maps
	// to 1 and far maps to 0.
	float buffer_depth(float view_distance) const
	{
		const float distance = std::clamp(view_distance, near_distance_, far_distance_);
		const float scale    = far_distance_ / (far_distance_ - near_distance_);
		return scale * (near_distance_ / distance - near_distance_ / far_distance_);
	}

	// Inverse of buffer_depth for a finite reversed perspective range.
	float view_distance(float buffer_depth_value) const
	{
		const float depth = std::clamp(buffer_depth_value, 0.0f, 1.0f);
		return near_distance_ * far_distance_ /
		       (near_distance_ + depth * (far_distance_ - near_distance_));
	}

  private:
	float near_distance_;
	float far_distance_;
};

// Conservative quantization model for an unsigned normalized depth format.
class NormalizedDepthPrecision
{
  public:
	explicit constexpr NormalizedDepthPrecision(uint32_t bits) :
	    bits_(bits),
	    max_code_((uint32_t{1} << bits) - 1)
	{
	}

	uint32_t quantize(float depth) const
	{
		const float clamped = std::clamp(depth, 0.0f, 1.0f);
		return static_cast<uint32_t>(std::lround(clamped * static_cast<float>(max_code_)));
	}

	bool distinguishable(float first_distance, float second_distance,
	                     const ReversedDepthRange &range) const
	{
		return quantize(range.buffer_depth(first_distance)) !=
		       quantize(range.buffer_depth(second_distance));
	}

  private:
	uint32_t bits_;
	uint32_t max_code_;
};

// IEEE-754 float depth storage has a 23-bit explicit mantissa.  This is the
// spacing between adjacent float values at the supplied depth.
inline float float_depth_spacing(float depth)
{
	if (!std::isfinite(depth) || depth <= 0.0f)
	{
		return 0.0f;
	}

	int exponent = 0;
	std::frexp(depth, &exponent);
	return std::ldexp(1.0f, exponent - 24);
}

inline bool float_depth_distinguishable(float first_distance, float second_distance,
                                         const ReversedDepthRange &range)
{
	const float first_depth  = range.buffer_depth(first_distance);
	const float second_depth = range.buffer_depth(second_distance);
	if (first_depth == second_depth)
	{
		return false;
	}

	const float spacing = std::max(float_depth_spacing(first_depth),
	                              float_depth_spacing(second_depth));
	return std::abs(first_depth - second_depth) > spacing;
}
}        // namespace vkb::depth
