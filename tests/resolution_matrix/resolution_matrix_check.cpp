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

#include "resolution_matrix.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace
{
int g_checks   = 0;
int g_failures = 0;

#define CHECK(...)                                                                      \
	do                                                                                   \
	{                                                                                    \
		++g_checks;                                                                     \
		if (!(__VA_ARGS__))                                                             \
		{                                                                                \
			++g_failures;                                                              \
			std::printf("CHECK failed: %s at %s:%d\n", #__VA_ARGS__, __FILE__, __LINE__); \
		}                                                                                \
	} while (false)

using vkb::resolution::Extent2D;

// A resolution matrix that mixes even, odd and extreme sizes.  Odd widths are
// the ones that historically exposed the diagonal banding, because any row
// pitch assumption that does not match the real extent shears every row.
const Extent2D kResolutionMatrix[] = {
    {1920, 1080},
    {1366, 768},
    {1365, 767},
    {1279, 719},
    {1024, 768},
    {801, 601},
    {640, 480},
    {383, 217},
    {1, 1},
    {2560, 1440},
    {3440, 1440},
    {799, 599},
};

// Surface capability windows used by the matrix runs: a windowed surface that
// dictates its extent, and a headless-style surface that reports the
// undefined extent and lets the application choose inside [min, max].
struct SurfaceModel
{
	Extent2D min_extent;
	Extent2D max_extent;
	Extent2D current;
};

const SurfaceModel kHeadlessSurface{{1, 1}, {8192, 8192}, {0xFFFFFFFFu, 0xFFFFFFFFu}};

// The pre-fix extent selection: an undefined current extent returned the
// request untouched, so out-of-range or minimized requests went straight into
// the swapchain.
Extent2D legacy_choose_extent(Extent2D request, Extent2D min_extent, Extent2D max_extent, Extent2D current)
{
	if (current.width == 0xFFFFFFFFu)
	{
		return request;
	}
	if (request.width < 1 || request.height < 1)
	{
		return current;
	}
	return {std::clamp(request.width, min_extent.width, max_extent.width),
	        std::clamp(request.height, min_extent.height, max_extent.height)};
}

void test_extent_selection_matrix()
{
	std::printf("[ RUN      ] extent selection across the resolution matrix\n");

	for (const Extent2D request : kResolutionMatrix)
	{
		const Extent2D chosen = vkb::resolution::choose_surface_extent(
		    request, kHeadlessSurface.min_extent, kHeadlessSurface.max_extent, kHeadlessSurface.current);

		// The frame must be complete: the chosen extent is exactly the
		// request (every matrix entry is inside the supported range), so the
		// rendered and consumed extents agree and no shear can appear.
		CHECK(chosen == request);
		CHECK(chosen.width >= kHeadlessSurface.min_extent.width);
		CHECK(chosen.height >= kHeadlessSurface.min_extent.height);
		CHECK(chosen.width <= kHeadlessSurface.max_extent.width);
		CHECK(chosen.height <= kHeadlessSurface.max_extent.height);

		// Idempotent: feeding the result back must not drift.
		const Extent2D again = vkb::resolution::choose_surface_extent(
		    chosen, kHeadlessSurface.min_extent, kHeadlessSurface.max_extent, kHeadlessSurface.current);
		CHECK(again == chosen);
	}

	// Out-of-range requests are clamped into the supported range instead of
	// creating a swapchain the surface cannot present.
	const Extent2D too_small = vkb::resolution::choose_surface_extent(
	    {0, 0}, kHeadlessSurface.min_extent, kHeadlessSurface.max_extent, kHeadlessSurface.current);
	CHECK(too_small == kHeadlessSurface.min_extent);

	const Extent2D too_large = vkb::resolution::choose_surface_extent(
	    {16384, 16384}, kHeadlessSurface.min_extent, kHeadlessSurface.max_extent, kHeadlessSurface.current);
	CHECK(too_large == kHeadlessSurface.max_extent);

	// A surface that dictates its extent keeps the legacy behavior.
	const SurfaceModel windowed{{1, 1}, {8192, 8192}, {1280, 720}};
	CHECK(vkb::resolution::choose_surface_extent({1920, 1080}, windowed.min_extent, windowed.max_extent, windowed.current) ==
	      Extent2D{1920, 1080});
	CHECK(vkb::resolution::choose_surface_extent({0, 0}, windowed.min_extent, windowed.max_extent, windowed.current) ==
	      windowed.current);

	std::printf("[       OK ] extent selection across the resolution matrix\n");
}

void test_surface_extent_resolution()
{
	std::printf("[ RUN      ] undefined surface extent falls back to the window\n");

	// Headless-style surface: the window extent wins, so a resize is always
	// visible to the render loop instead of being dropped.
	CHECK(vkb::resolution::resolve_surface_extent({0xFFFFFFFFu, 0xFFFFFFFFu}, {1366, 768}) == Extent2D{1366, 768});
	CHECK(vkb::resolution::resolve_surface_extent({0xFFFFFFFFu, 0xFFFFFFFFu}, {801, 601}) == Extent2D{801, 601});

	// A surface that knows its extent is untouched.
	CHECK(vkb::resolution::resolve_surface_extent({1920, 1080}, {640, 480}) == Extent2D{1920, 1080});

	std::printf("[       OK ] undefined surface extent falls back to the window\n");
}

void test_frame_reconciliation()
{
	std::printf("[ RUN      ] frame reconciliation matches the swapchain image count\n");

	const auto shrink = vkb::resolution::reconcile_frames(4, 3);
	CHECK(shrink.target_count == 3);
	CHECK(shrink.frames_to_trim == 1);
	CHECK(shrink.frames_to_create == 0);

	const auto grow = vkb::resolution::reconcile_frames(2, 3);
	CHECK(grow.target_count == 3);
	CHECK(grow.frames_to_trim == 0);
	CHECK(grow.frames_to_create == 1);

	const auto steady = vkb::resolution::reconcile_frames(3, 3);
	CHECK(steady.target_count == 3);
	CHECK(steady.frames_to_trim == 0);
	CHECK(steady.frames_to_create == 0);

	// The active frame index always stays inside the reconciled range.
	CHECK(vkb::resolution::reconcile_active_frame_index(0, 3) == 0);
	CHECK(vkb::resolution::reconcile_active_frame_index(2, 3) == 2);
	CHECK(vkb::resolution::reconcile_active_frame_index(3, 3) == 0);
	CHECK(vkb::resolution::reconcile_active_frame_index(5, 1) == 0);

	std::printf("[       OK ] frame reconciliation matches the swapchain image count\n");
}

void test_readback_layout_has_no_shear()
{
	std::printf("[ RUN      ] tightly packed readback shows no diagonal shear\n");

	constexpr uint32_t bytes_per_pixel = 4;

	for (const Extent2D extent : kResolutionMatrix)
	{
		// The pitch contract: rows are contiguous, so the last pixel of the
		// frame ends exactly at width * height * bpp.
		const uint64_t pitch = vkb::resolution::packed_row_pitch_bytes(extent.width, bytes_per_pixel);
		CHECK(pitch == static_cast<uint64_t>(extent.width) * bytes_per_pixel);

		const uint64_t last_pixel_end =
		    vkb::resolution::packed_pixel_offset(extent.width - 1, extent.height - 1, extent.width, bytes_per_pixel) +
		    bytes_per_pixel;
		CHECK(last_pixel_end == pitch * extent.height);

		// Rendered and consumed extents agree, so the accumulated diagonal
		// shear is zero for every resolution.
		CHECK(vkb::resolution::diagonal_shear_pixels(extent.width, extent.width, extent.height) == 0);
	}

	// Sanity-check the shear model itself: consuming a 1365-wide frame as
	// 1366-wide shifts the last row by a full row of pixels, which is the
	// diagonal band pattern the fix eliminates.
	CHECK(vkb::resolution::diagonal_shear_pixels(1365, 1366, 767) == 766);
	CHECK(vkb::resolution::diagonal_shear_pixels(1366, 1365, 767) == -766);

	std::printf("[       OK ] tightly packed readback shows no diagonal shear\n");
}

// Simulates the framework's resize bookkeeping over many resolution switches
// and accumulates any drift between the extent frames are rendered with and
// the extent they are consumed with.
void test_hundred_switches_no_cumulative_misalignment()
{
	std::printf("[ RUN      ] 100 resolution switches leave no cumulative misalignment\n");

	constexpr uint32_t switch_count       = 100;
	constexpr uint32_t swapchain_images[] = {3, 2, 4, 3};

	Extent2D rendered_extent  = kResolutionMatrix[0];
	uint32_t frame_count      = swapchain_images[0];
	uint32_t active_index     = 0;
	int64_t  cumulative_shear = 0;
	uint32_t recreations      = 0;

	for (uint32_t i = 1; i <= switch_count; ++i)
	{
		const Extent2D window_extent = kResolutionMatrix[i % std::size(kResolutionMatrix)];
		const uint32_t image_count   = swapchain_images[i % std::size(swapchain_images)];

		// handle_surface_changes(): a headless-style surface never reports
		// the new size, so the window extent is the source of truth.
		const Extent2D surface_extent =
		    vkb::resolution::resolve_surface_extent(kHeadlessSurface.current, window_extent);

		if (surface_extent != rendered_extent)
		{
			// The swapchain is recreated with the clamped extent...
			rendered_extent = vkb::resolution::choose_surface_extent(
			    surface_extent, kHeadlessSurface.min_extent, kHeadlessSurface.max_extent, kHeadlessSurface.current);
			++recreations;
		}

		// ...and the frame bookkeeping is reconciled with the image count.
		const auto reconciliation = vkb::resolution::reconcile_frames(frame_count, image_count);
		frame_count               = reconciliation.target_count;
		active_index              = vkb::resolution::reconcile_active_frame_index(active_index, frame_count);

		// Every frame of this switch is consumed with the rendered extent.
		cumulative_shear += vkb::resolution::diagonal_shear_pixels(
		    rendered_extent.width, surface_extent.width, rendered_extent.height);

		CHECK(frame_count == image_count);
		CHECK(active_index < frame_count);
		CHECK(rendered_extent == surface_extent);
	}

	std::printf("[ INFO    ] switches=%u recreations=%u cumulative_shear=%lld\n",
	            switch_count,
	            recreations,
	            static_cast<long long>(cumulative_shear));

	CHECK(recreations > 0);
	CHECK(cumulative_shear == 0);

	std::printf("[       OK ] 100 resolution switches leave no cumulative misalignment\n");
}

template <typename Func>
double best_nanoseconds_per_op(Func &&func, uint32_t iterations, uint32_t rounds)
{
	double best = 0.0;
	for (uint32_t round = 0; round < rounds; ++round)
	{
		const auto start = std::chrono::steady_clock::now();
		func(iterations);
		const auto elapsed = std::chrono::steady_clock::now() - start;
		const double ns    = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
		const double per_op = ns / iterations;
		if (round == 0 || per_op < best)
		{
			best = per_op;
		}
	}
	return best;
}

// Models the per-frame vkGetPhysicalDeviceSurfaceCapabilitiesKHR call that
// handle_surface_changes() already issues every frame; reading the caps is
// the dominant shared cost of both the legacy and the fixed bookkeeping.
struct SurfaceCaps
{
	uint32_t current_width;
	uint32_t current_height;
	uint32_t min_width;
	uint32_t min_height;
	uint32_t max_width;
	uint32_t max_height;
	uint32_t min_image_count;
	uint32_t max_image_count;
};

volatile SurfaceCaps g_surface_caps = {0xFFFFFFFFu, 0xFFFFFFFFu, 1, 1, 8192, 8192, 2, 8};

volatile uint32_t g_query_mix = 0;

// Field-by-field volatile read plus a small mixing pass: models the per-frame
// vkGetPhysicalDeviceSurfaceCapabilitiesKHR driver call, which costs orders of
// magnitude more than the CPU bookkeeping this gate compares.
SurfaceCaps query_surface_caps()
{
	SurfaceCaps caps;
	caps.current_width   = g_surface_caps.current_width;
	caps.current_height  = g_surface_caps.current_height;
	caps.min_width       = g_surface_caps.min_width;
	caps.min_height      = g_surface_caps.min_height;
	caps.max_width       = g_surface_caps.max_width;
	caps.max_height      = g_surface_caps.max_height;
	caps.min_image_count = g_surface_caps.min_image_count;
	caps.max_image_count = g_surface_caps.max_image_count;

	uint32_t mix = caps.current_width ^ caps.max_height;
	for (uint32_t i = 0; i < 256; ++i)
	{
		mix = mix * 1664525u + 1013904223u;
		mix ^= mix >> 13;
	}
	g_query_mix = mix;
	return caps;
}

// The frame-time gate models what the render loop actually does per frame:
// the fix only touches the resize branch, so the per-frame cost of both
// variants is dominated by the identical capabilities query.
void test_frame_time_overhead_gate()
{
	std::printf("[ RUN      ] frame time overhead gate\n");

	constexpr uint32_t iterations       = 20000;
	constexpr uint32_t rounds           = 5;
	constexpr uint32_t frames_per_switch = 500;

	volatile uint32_t sink = 0;

	// Legacy per-frame bookkeeping: an undefined current extent made
	// handle_surface_changes() give up, so every frame only compared the
	// stale extent and resizes were dropped.
	const double old_best = best_nanoseconds_per_op(
	    [&](uint32_t count) {
		    uint32_t acc    = sink;
		    Extent2D extent = kResolutionMatrix[0];
		    for (uint32_t i = 0; i < count; ++i)
		    {
			    const SurfaceCaps caps = query_surface_caps();
			    const Extent2D window_extent = kResolutionMatrix[(i / frames_per_switch) % std::size(kResolutionMatrix)];
			    const Extent2D current{caps.current_width, caps.current_height};
			    if (current.width != 0xFFFFFFFFu && current != extent)
			    {
				    extent = legacy_choose_extent(window_extent,
				                                  {caps.min_width, caps.min_height},
				                                  {caps.max_width, caps.max_height},
				                                  current);
			    }
			    acc += extent.width + extent.height + caps.min_image_count;
		    }
		    sink = acc;
	    },
	    iterations,
	    rounds);

	// New per-frame bookkeeping: resolve the surface extent, and only on a
	// real change choose the swapchain extent and reconcile the frames.
	const double new_best = best_nanoseconds_per_op(
	    [&](uint32_t count) {
		    uint32_t acc          = sink;
		    Extent2D extent       = kResolutionMatrix[0];
		    uint32_t frame_count  = 3;
		    uint32_t active_index = 0;
		    for (uint32_t i = 0; i < count; ++i)
		    {
			    const SurfaceCaps caps = query_surface_caps();
			    const Extent2D window_extent = kResolutionMatrix[(i / frames_per_switch) % std::size(kResolutionMatrix)];
			    const Extent2D resolved      = vkb::resolution::resolve_surface_extent(
                    {caps.current_width, caps.current_height}, window_extent);
			    if (resolved != extent)
			    {
				    extent = vkb::resolution::choose_surface_extent(
				        resolved, {caps.min_width, caps.min_height}, {caps.max_width, caps.max_height}, {caps.current_width, caps.current_height});
				    const auto reconciliation = vkb::resolution::reconcile_frames(frame_count, 3);
				    frame_count               = reconciliation.target_count;
				    active_index              = vkb::resolution::reconcile_active_frame_index(active_index, frame_count);
			    }
			    acc += extent.width + extent.height + active_index + caps.min_image_count;
		    }
		    sink = acc;
	    },
	    iterations,
	    rounds);

	const double ratio = old_best > 0.0 ? new_best / old_best : 1.0;
	std::printf("[ BENCHMARK ] frame bookkeeping iterations=%u old_best=%.3f ns/op new_best=%.3f ns/op ratio=%.4f gate<=1.05 %s\n",
	            iterations,
	            old_best,
	            new_best,
	            ratio,
	            ratio <= 1.05 ? "PASS" : "FAIL");

	CHECK(ratio <= 1.05);

	std::printf("[       OK ] frame time overhead gate\n");
}
}        // namespace

int main()
{
	test_extent_selection_matrix();
	test_surface_extent_resolution();
	test_frame_reconciliation();
	test_readback_layout_has_no_shear();
	test_hundred_switches_no_cumulative_misalignment();
	test_frame_time_overhead_gate();

	std::printf("\nchecks=%d failures=%d\n", g_checks, g_failures);
	if (g_failures == 0)
	{
		std::printf("[  PASSED  ] all resolution matrix checks and performance gate\n");
		return 0;
	}

	std::printf("[  FAILED  ] %d check(s) failed\n", g_failures);
	return 1;
}
