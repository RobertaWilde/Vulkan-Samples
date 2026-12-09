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
#include <cstdint>

// Pure helpers that define the extent/bookkeeping contract every resolution
// switch must satisfy.  When the extent a frame is rendered with and the
// extent it is consumed with (present, or the tightly packed readback used by
// vkb::screenshot()) disagree, each row of the image is shifted against the
// previous one and the picture shows diagonal misaligned bands.  The helpers
// below keep the two extents in agreement for any resolution and make sure
// repeated switches leave no stale state behind, so nothing accumulates.
namespace vkb::resolution
{
// VkSurfaceCapabilitiesKHR::currentExtent uses this sentinel when the surface
// delegates the extent to the application (headless surfaces, some Wayland
// compositors).
inline constexpr uint32_t kUndefinedExtent = 0xFFFFFFFFu;

struct Extent2D
{
	uint32_t width  = 0;
	uint32_t height = 0;
};

constexpr bool operator==(const Extent2D &lhs, const Extent2D &rhs)
{
	return lhs.width == rhs.width && lhs.height == rhs.height;
}

constexpr bool operator!=(const Extent2D &lhs, const Extent2D &rhs)
{
	return !(lhs == rhs);
}

// The extent a swapchain must be created with.  When the surface reports the
// undefined extent the application chooses, but the choice still has to stay
// inside [min_extent, max_extent]; creating a swapchain outside that range
// desynchronizes the swapchain images from what the surface can present.
constexpr Extent2D choose_surface_extent(Extent2D request, Extent2D min_extent, Extent2D max_extent, Extent2D current)
{
	if (current.width == kUndefinedExtent || current.height == kUndefinedExtent)
	{
		return {std::clamp(request.width, min_extent.width, max_extent.width),
		        std::clamp(request.height, min_extent.height, max_extent.height)};
	}

	if (request.width < 1 || request.height < 1)
	{
		return current;
	}

	return {std::clamp(request.width, min_extent.width, max_extent.width),
	        std::clamp(request.height, min_extent.height, max_extent.height)};
}

// The extent the render loop should track for a surface.  Surfaces reporting
// the undefined extent never signal a resize through their capabilities, so
// the window extent is the only source of truth; falling back to it keeps the
// swapchain and the window from drifting apart on resize.
constexpr Extent2D resolve_surface_extent(Extent2D current, Extent2D window_extent)
{
	if (current.width == kUndefinedExtent || current.height == kUndefinedExtent)
	{
		return window_extent;
	}
	return current;
}

struct FrameReconciliation
{
	uint32_t target_count     = 0;
	uint32_t frames_to_trim   = 0;
	uint32_t frames_to_create = 0;
};

// After a swapchain recreation every RenderFrame must map to a live swapchain
// image.  Frames beyond the image count keep destroyed images and stale
// extents; keeping them around is what lets misalignment accumulate over
// repeated resolution switches.
constexpr FrameReconciliation reconcile_frames(uint32_t frame_count, uint32_t image_count)
{
	return {image_count,
	        frame_count > image_count ? frame_count - image_count : 0u,
	        image_count > frame_count ? image_count - frame_count : 0u};
}

// The active frame index must stay inside the reconciled frame range.
constexpr uint32_t reconcile_active_frame_index(uint32_t active_frame_index, uint32_t frame_count)
{
	return active_frame_index < frame_count ? active_frame_index : 0u;
}

// Tightly packed readback layout used when copying a frame to the host
// (vkb::screenshot()): rows are contiguous, so the pitch is width * bpp.
constexpr uint64_t packed_row_pitch_bytes(uint32_t width, uint32_t bytes_per_pixel)
{
	return static_cast<uint64_t>(width) * bytes_per_pixel;
}

constexpr uint64_t packed_pixel_offset(uint32_t x, uint32_t y, uint32_t width, uint32_t bytes_per_pixel)
{
	return (static_cast<uint64_t>(y) * width + x) * bytes_per_pixel;
}

// Diagonal shear, in pixels, accumulated when an image rendered
// `rendered_width` pixels wide is consumed as if its rows were
// `consumed_width` pixels wide.  Every row shifts the next one by the width
// difference, which is exactly the diagonal band pattern a stale extent
// produces.  Zero means the frame is consumed with the extent it was
// rendered with, i.e. no misalignment.
constexpr int64_t diagonal_shear_pixels(uint32_t rendered_width, uint32_t consumed_width, uint32_t height)
{
	const int64_t row_drift = static_cast<int64_t>(consumed_width) - static_cast<int64_t>(rendered_width);
	return row_drift * (height > 0 ? static_cast<int64_t>(height) - 1 : 0);
}
}        // namespace vkb::resolution
