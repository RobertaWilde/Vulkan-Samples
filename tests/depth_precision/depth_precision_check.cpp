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

#include "depth_precision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace
{
int g_checks   = 0;
int g_failures = 0;

#define CHECK(condition)                                                                \
	do                                                                                   \
	{                                                                                    \
		++g_checks;                                                                     \
		if (!(condition))                                                               \
		{                                                                                \
			++g_failures;                                                              \
			std::printf("CHECK failed: %s at %s:%d\n", #condition, __FILE__, __LINE__); \
		}                                                                                \
	} while (false)

bool nearly_equal(float actual, float expected, float tolerance)
{
	return std::abs(actual - expected) <= tolerance;
}

void test_camera_range_and_reversed_mapping()
{
	std::printf("[ RUN      ] camera range and reversed depth mapping\n");

	CHECK(vkb::depth::kRequiredNearFarRatio == 100000.0f);
	CHECK(vkb::depth::kTerrainNearClip == 0.1f);
	CHECK(nearly_equal(vkb::depth::kTerrainFarClip, 10000.0f, 0.001f));

	const vkb::depth::ReversedDepthRange range(vkb::depth::kTerrainNearClip,
	                                           vkb::depth::kTerrainFarClip);
	CHECK(nearly_equal(range.ratio(), 100000.0f, 1.0e-3f));
	CHECK(nearly_equal(range.buffer_depth(range.near_distance()), 1.0f, 1.0e-6f));
	CHECK(nearly_equal(range.buffer_depth(range.far_distance()), 0.0f, 0.0f));

	bool monotonic_decreasing = true;
	float previous_depth      = 2.0f;
	for (uint32_t index = 0; index <= 10000; ++index)
	{
		const float t        = static_cast<float>(index) / 10000.0f;
		const float distance = range.near_distance() * std::pow(range.ratio(), t);
		const float depth    = range.buffer_depth(distance);
		if (depth > previous_depth + 1.0e-7f)
		{
			monotonic_decreasing = false;
		}
		previous_depth = depth;

		const float reconstructed = range.view_distance(depth);
		CHECK(nearly_equal(reconstructed, distance, distance * 1.0e-5f + 1.0e-4f));
	}
	CHECK(monotonic_decreasing);

	std::printf("[       OK ] camera range and reversed depth mapping\n");
}

// The terrain mesh is 128 units across and tessellation never produces edges
// shorter than a fraction of a unit.  These separations model real adjacent
// surface samples rather than an unrealistically tight fixed offset.
constexpr float kVisibleTerrainFar = 256.0f;
constexpr float kTestSeparations[] = {0.1f, 2.0f, 8.0f};

void test_float_depth_no_conflicts()
{
	std::printf("[ RUN      ] D32-style float depth over real terrain separations\n");

	const vkb::depth::ReversedDepthRange range(vkb::depth::kTerrainNearClip,
	                                           vkb::depth::kTerrainFarClip);

	for (float separation : kTestSeparations)
	{
		uint32_t pairs            = 0;
		uint32_t depth_conflicts  = 0;
		float    minimum_ulp_gap  = std::numeric_limits<float>::infinity();

		for (float distance = range.near_distance();
		     distance + separation <= kVisibleTerrainFar;
		     distance += 0.05f)
		{
			const float other = distance + separation;
			++pairs;

			const float first_depth  = range.buffer_depth(distance);
			const float second_depth = range.buffer_depth(other);
			const float spacing      = std::max(vkb::depth::float_depth_spacing(first_depth),
		                                     vkb::depth::float_depth_spacing(second_depth));
			minimum_ulp_gap = std::min(minimum_ulp_gap,
			                           std::abs(first_depth - second_depth) / std::max(spacing, 1.0e-30f));

			if (!vkb::depth::float_depth_distinguishable(distance, other, range))
			{
				++depth_conflicts;
			}
		}

		std::printf("[ INFO    ] separation=%.2f pairs=%u conflicts=%u minimum_ulp_gap=%.2f\n",
		            separation, pairs, depth_conflicts, minimum_ulp_gap);
		CHECK(pairs > 1000);
		CHECK(depth_conflicts == 0);
		CHECK(minimum_ulp_gap > 1.0f);
	}

	std::printf("[       OK ] D32-style float depth over real terrain separations\n");
}

void test_normalized_depth_no_conflicts()
{
	std::printf("[ RUN      ] D24_UNORM fallback over real terrain separations\n");

	const vkb::depth::ReversedDepthRange range(vkb::depth::kTerrainNearClip,
	                                           vkb::depth::kTerrainFarClip);
	const vkb::depth::NormalizedDepthPrecision depth_24_bit(24);

	for (float separation : kTestSeparations)
	{
		uint32_t pairs           = 0;
		uint32_t depth_conflicts = 0;

		for (float distance = range.near_distance();
		     distance + separation <= kVisibleTerrainFar;
		     distance += 0.05f)
		{
			++pairs;
			if (!depth_24_bit.distinguishable(distance, distance + separation, range))
			{
				++depth_conflicts;
			}
		}

		std::printf("[ INFO    ] separation=%.2f pairs=%u conflicts=%u\n",
		            separation, pairs, depth_conflicts);
		CHECK(pairs > 1000);
		CHECK(depth_conflicts == 0);
	}

	std::printf("[       OK ] D24_UNORM fallback over real terrain separations\n");
}

void test_extreme_distances_stay_finite()
{
	std::printf("[ RUN      ] extreme camera distances stay inside the depth range\n");

	const vkb::depth::ReversedDepthRange range(vkb::depth::kTerrainNearClip,
	                                           vkb::depth::kTerrainFarClip);

	// Logarithmic sweep up to the far plane; every depth value must stay
	// finite and within [0, 1], and adjacent samples must remain ordered so the
	// comparison result cannot flip frame to frame (no whole-screen flicker).
	uint32_t samples      = 0;
	uint32_t non_finite   = 0;
	uint32_t out_of_range = 0;
	uint32_t reordering   = 0;
	float    previous     = 2.0f;        // reversed-Z depth decreases with distance

	for (uint32_t index = 0; index <= 100000; ++index)
	{
		const float t        = static_cast<float>(index) / 100000.0f;
		const float distance = range.near_distance() * std::pow(range.ratio(), t);
		const float depth    = range.buffer_depth(distance);
		++samples;

		if (!std::isfinite(depth))
		{
			++non_finite;
		}
		if (depth < 0.0f || depth > 1.0f)
		{
			++out_of_range;
		}
		if (depth > previous + 1.0e-7f)
		{
			++reordering;
		}
		previous = depth;
	}

	std::printf("[ INFO    ] samples=%u non_finite=%u out_of_range=%u reordering=%u\n",
	            samples, non_finite, out_of_range, reordering);
	CHECK(samples == 100001);
	CHECK(non_finite == 0);
	CHECK(out_of_range == 0);
	CHECK(reordering == 0);

	std::printf("[       OK ] extreme camera distances stay inside the depth range\n");
}

double benchmark_depth_evaluation(const vkb::depth::ReversedDepthRange &range, uint32_t iterations)
{
	const std::vector<float> distances = []() {
		std::vector<float> values;
		for (uint32_t index = 0; index < 1024; ++index)
		{
			const float t = static_cast<float>(index) / 1023.0f;
			values.push_back(0.1f * std::pow(100000.0f, t));
		}
		return values;
	}();

	float sink       = 0.0f;
	const auto start = std::chrono::steady_clock::now();
	for (uint32_t iteration = 0; iteration < iterations; ++iteration)
	{
		sink += range.buffer_depth(distances[iteration % distances.size()]);
	}
	const auto end = std::chrono::steady_clock::now();
	if (sink == 12345.678f)
	{
		std::printf("sink=%f\n", sink);
	}

	return std::chrono::duration<double, std::nano>(end - start).count() /
	       static_cast<double>(iterations);
}

void test_projection_overhead_gate()
{
	std::printf("[ RUN      ] projection depth evaluation overhead gate\n");

	constexpr uint32_t iterations = 200000;
	const vkb::depth::ReversedDepthRange old_range(0.1f, 512.0f);
	const vkb::depth::ReversedDepthRange new_range(vkb::depth::kTerrainNearClip,
	                                              vkb::depth::kTerrainFarClip);

	double old_best = std::numeric_limits<double>::infinity();
	double new_best = std::numeric_limits<double>::infinity();
	for (uint32_t round = 0; round < 5; ++round)
	{
		old_best = std::min(old_best, benchmark_depth_evaluation(old_range, iterations));
		new_best = std::min(new_best, benchmark_depth_evaluation(new_range, iterations));
	}

	const double ratio = new_best / old_best;
	std::printf("[ BENCHMARK ] depth evaluation iterations=%u old_best=%.3f ns/op "
	            "new_best=%.3f ns/op ratio=%.4f gate<=1.05 %s\n",
	            iterations, old_best, new_best, ratio, ratio <= 1.05 ? "PASS" : "FAIL");
	CHECK(ratio <= 1.05);

	std::printf("[       OK ] projection depth evaluation overhead gate\n");
}
}        // namespace

int main()
{
	test_camera_range_and_reversed_mapping();
	test_float_depth_no_conflicts();
	test_normalized_depth_no_conflicts();
	test_extreme_distances_stay_finite();
	test_projection_overhead_gate();

	std::printf("\nchecks=%d failures=%d\n", g_checks, g_failures);
	if (g_failures == 0)
	{
		std::printf("[  PASSED  ] all terrain depth precision checks and performance gate\n");
		return 0;
	}

	std::printf("[  FAILED  ] terrain depth precision checks\n");
	return 1;
}
