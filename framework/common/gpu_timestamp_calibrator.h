#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace vkb::gpu_timing
{

// Values mirror the Vulkan API contract used by timestamp queries:
//   VkQueryType::VK_QUERY_TYPE_TIMESTAMP == 2
//   VkPhysicalDeviceLimits::timestampPeriod  -> nanoseconds per raw tick
//   VkQueueFamilyProperties::timestampValidBits -> valid counter bits (0 = unsupported)
inline constexpr uint32_t kTimestampQueryType = 2u;
inline constexpr uint32_t kMaxTimestampValidBits = 64u;
inline constexpr uint64_t kInvalidQueryId = std::numeric_limits<uint64_t>::max();
inline constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;

enum class RowState : uint8_t
{
	Pending = 0,
	Settled,
	Unavailable,
	Exhausted,
	Regressed
};

const char *row_state_name(RowState state);

enum class ExhaustionPolicy : uint8_t
{
	GrowOverflowPool = 0,
	FailRow
};

enum class TimestampVerdict : uint8_t
{
	Forward = 0,
	Wrapped,
	Regressed,
	Invalid
};

// Bit flags recorded on a table row (see TimestampTableRow::flags).
enum RowFlag : uint16_t
{
	kRowFlagNone             = 0,
	kRowFlagWrapAround       = 1u << 0,
	kRowFlagCrossFrame       = 1u << 1,
	kRowFlagOverheadDeducted = 1u << 2,
	kRowFlagClampedToZero    = 1u << 3,
	kRowFlagRegression       = 1u << 4,
	kRowFlagUnavailable      = 1u << 5,
	kRowFlagExhausted        = 1u << 6
};

inline bool row_has_flag(uint16_t flags, RowFlag flag)
{
	return (flags & static_cast<uint16_t>(flag)) != 0;
}

struct CalibrationConfig
{
	// VkPhysicalDeviceLimits::timestampPeriod: nanoseconds per raw tick.
	double timestamp_period_ns{1.0};
	// VkQueueFamilyProperties::timestampValidBits (1..64; 0 means no timestamp support).
	uint32_t timestamp_valid_bits{kMaxTimestampValidBits};
	// Fixed driver/measurement overhead in ns. 0 means the overhead is estimated
	// from DriverOverheadCalibrator samples captured with empty timestamp pairs.
	double driver_overhead_ns{0.0};
	// Subtract the calibrated driver overhead from every settled region.
	bool deduct_driver_overhead{true};
	// What to do when every query-pool slot is in use.
	ExhaustionPolicy exhaustion_policy{ExhaustionPolicy::GrowOverflowPool};
	// Slot count of the primary query pool (one timed row consumes two slots).
	uint32_t primary_pool_slots{128};
	// Slot count of each overflow pool created on exhaustion (GrowOverflowPool).
	uint32_t overflow_pool_slots{128};
	// Durations above this are treated as implausible and used to separate a
	// counter wrap from a genuine timestamp regression.
	double max_plausible_region_ns{2'000'000'000.0};
	// Relative bias at which the deviation evaluator flags a scale error
	// (the "measured half of the real time" failure is a ~-50% scale bias).
	double deviation_warn_relative{0.05};
};

// The required ledger row: one timed GPU query, aligned to its frame, with the
// raw start/end timestamp moments and the calibrated value.
struct TimestampTableRow
{
	uint64_t query_id{kInvalidQueryId};        // 查询: stable query id
	uint64_t frame_id{0};                      // 帧: frame the GPU work was submitted/aligned to
	uint64_t start_timestamp{0};               // 起止时刻 (start): raw GPU timestamp tick
	uint64_t end_timestamp{0};                 // 起止时刻 (end): raw GPU timestamp tick
	double calibrated_value_ns{0.0};            // 校准值: period-converted, overhead-deducted ns

	// Audit / calibration columns.
	double raw_duration_ns{0.0};               // Wrap-aware, period-converted raw duration in ns
	double overhead_deducted_ns{0.0};          // Driver/measurement overhead removed in ns
	uint64_t settled_frame_id{0};              // Frame in which the results were resolved
	uint32_t pool_index{0};                    // Logical query-pool index holding the start slot
	uint32_t end_pool{kInvalidSlot};           // Logical query-pool index holding the end slot
	uint32_t start_slot{kInvalidSlot};         // Query slot holding the start timestamp
	uint32_t end_slot{kInvalidSlot};           // Query slot holding the end timestamp
	RowState state{RowState::Pending};
	uint16_t flags{0};
};

// One batch entry mirrors the data returned by vkGetQueryPoolResults for a row.
struct RawTimestampQuery
{
	uint64_t query_id{kInvalidQueryId};
	uint64_t frame_id{0};                      // Used only when the row was not pre-registered
	uint64_t start_tick{0};
	uint64_t end_tick{0};
	// false emulates VK_NOT_READY: the GPU has not produced the result yet.
	bool results_ready{true};
	// false emulates a missing/unsupported timestamp result (zeroed/error data).
	bool timestamps_valid{true};
	// Optional known-good duration in ns used for bias / deviation evaluation.
	double reference_ns{-1.0};
};

struct FrameSettlement
{
	uint64_t frame_id{0};
	uint64_t processed{0};
	uint64_t settled{0};
	uint64_t still_pending{0};
	uint64_t unavailable{0};
	uint64_t exhausted{0};
	uint64_t regressed{0};
	uint64_t wrapped{0};
	uint64_t cross_frame{0};
	uint64_t overhead_deducted{0};
};

struct SettlementCounters
{
	uint64_t total_rows{0};
	uint64_t settled{0};
	uint64_t pending{0};
	uint64_t unavailable{0};
	uint64_t exhausted{0};
	uint64_t regressed{0};
	uint64_t wrapped{0};
	uint64_t cross_frame{0};
	uint64_t overhead_deducted{0};
	uint64_t query_slots_acquired{0};
	uint64_t pool_exhaustion_events{0};
	uint64_t overflow_pools_created{0};
};

struct OverheadCalibration
{
	uint64_t samples{0};
	double median_ns{0.0};
	double minimum_ns{0.0};
	double mean_ns{0.0};
	double stddev_ns{0.0};
	bool valid{false};
};

struct DeviationReport
{
	uint64_t compared{0};
	double mean_calibrated_ns{0.0};
	double mean_reference_ns{0.0};
	double bias_ns{0.0};
	double relative_bias{0.0};
	double max_abs_error_ns{0.0};
	double rmse_ns{0.0};
	bool scale_error{false};
};

// Wrap-aware tick arithmetic and timestamp sanity classification.
uint64_t timestamp_wrap_mask(uint32_t valid_bits);
uint64_t elapsed_timestamp_ticks(uint64_t start_tick, uint64_t end_tick, uint32_t valid_bits);
double timestamp_ticks_to_ns(uint64_t ticks, double period_ns);
TimestampVerdict classify_timestamp_pair(uint64_t start_tick, uint64_t end_tick, uint32_t valid_bits,
                                         double period_ns, double max_plausible_region_ns,
                                         uint64_t *delta_ticks_out = nullptr);

// Monotonic timeline guard: observes raw ticks in issue order and detects a
// backwards jump that is not explained by the valid-bit counter wrap.
class TimestampMonotonicGuard
{
  public:
	TimestampMonotonicGuard() = default;
	TimestampMonotonicGuard(uint32_t valid_bits, double period_ns, double max_plausible_region_ns);

	TimestampVerdict observe(uint64_t tick);
	void reset();
	uint64_t regression_count() const;

  private:
	uint32_t valid_bits_{kMaxTimestampValidBits};
	double period_ns_{1.0};
	double max_plausible_region_ns_{2'000'000'000.0};
	uint64_t last_tick_{0};
	bool has_last_{false};
	uint64_t regressions_{0};
};

// Robust estimate of the fixed cost of emitting a start/end timestamp pair
// with no GPU work between them (the driver/measurement overhead to deduct).
class DriverOverheadCalibrator
{
  public:
	DriverOverheadCalibrator() = default;
	DriverOverheadCalibrator(double period_ns, uint32_t valid_bits);

	void configure(double period_ns, uint32_t valid_bits);
	void add_tick_pair(uint64_t start_tick, uint64_t end_tick);
	void add_duration_ns(double duration_ns);
	OverheadCalibration result() const;
	void clear();

  private:
	double period_ns_{1.0};
	uint32_t valid_bits_{kMaxTimestampValidBits};
	std::vector<double> samples_ns_;
};

// Online bias/error evaluation against known-good reference durations.
class DeviationEvaluator
{
  public:
	void add(double calibrated_ns, double reference_ns);
	DeviationReport report(double warn_relative) const;
	void reset();

  private:
	uint64_t count_{0};
	double sum_calibrated_{0.0};
	double sum_reference_{0.0};
	double sum_squared_error_{0.0};
	double max_abs_error_{0.0};
};

struct QuerySlot
{
	uint32_t pool{kInvalidSlot};
	uint32_t slot{kInvalidSlot};

	bool valid() const
	{
		return pool != kInvalidSlot && slot != kInvalidSlot;
	}
};

struct QuerySlotPair
{
	QuerySlot start;
	QuerySlot end;

	bool valid() const
	{
		return start.valid() && end.valid();
	}
};

// Reuses query-pool slots across frames. Slots are recycled only after their
// results have been settled, so a slot is never reset while GPU work may use it.
class QueryPoolReuseAllocator
{
  public:
	QueryPoolReuseAllocator(uint32_t primary_capacity, uint32_t overflow_capacity, ExhaustionPolicy policy);

	QuerySlot acquire_slot();
	QuerySlotPair acquire_pair();
	void recycle(QuerySlot slot);
	void recycle_pair(const QuerySlotPair &pair);
	void recycle_pool(uint32_t pool_index);

	uint32_t pool_count() const;
	uint32_t pool_capacity(uint32_t pool_index) const;
	uint32_t free_slot_count() const;
	uint64_t acquired_slot_count() const;
	uint64_t exhaustion_event_count() const;
	uint64_t overflow_pool_count() const;
	ExhaustionPolicy policy() const;

  private:
	struct Pool
	{
		uint32_t capacity{0};
		std::vector<uint8_t> in_use;
		std::vector<uint32_t> free_slots;
	};

	QuerySlot acquire_from_pool(uint32_t pool_index);
	Pool &add_overflow_pool();

	std::vector<Pool> pools_;
	uint32_t overflow_capacity_;
	ExhaustionPolicy policy_;
	uint64_t acquired_slots_{0};
	uint64_t exhaustion_events_{0};
	uint64_t overflow_pools_created_{0};
};

// Facade owning the 「查询-帧-起止时刻-校准值」 table, query-pool reuse,
// per-frame settlement, driver-overhead calibration and deviation evaluation.
class GpuTimestampCalibrator
{
  public:
	explicit GpuTimestampCalibrator(CalibrationConfig config = {});

	const CalibrationConfig &config() const;
	void set_timestamp_available(bool available);
	bool timestamp_available() const;

	void begin_frame(uint64_t frame_id);
	uint64_t current_frame() const;
	uint64_t frames_begun() const;

	// Registers one timed query row and reserves its two timestamp slots.
	// The returned id is the dense table index and is used for settlement.
	uint64_t begin_query(uint64_t frame_id);
	TimestampTableRow *find_row(uint64_t query_id);
	const TimestampTableRow *find_row(uint64_t query_id) const;

	// The 「查询-帧-起止时刻-校准值」 table.
	const std::vector<TimestampTableRow> &table() const;
	std::vector<TimestampTableRow> rows_for_frame(uint64_t frame_id) const;
	std::string to_csv() const;

	void add_overhead_sample(uint64_t start_tick, uint64_t end_tick);
	OverheadCalibration calibrate_driver_overhead();
	const OverheadCalibration &overhead_calibration() const;
	double effective_driver_overhead_ns() const;

	// Settle all supplied query results for one frame. Batch entries may carry
	// older frame ids (cross-frame queries); rows stay aligned to their
	// submission frame while settled_frame_id records when they resolved.
	FrameSettlement settle_frame(uint64_t settled_frame, std::span<const RawTimestampQuery> batch);

	const SettlementCounters &counters() const;
	DeviationReport deviation_report() const;
	DeviationEvaluator &deviation_evaluator();
	const DeviationEvaluator &deviation_evaluator() const;

	QueryPoolReuseAllocator &allocator();
	const QueryPoolReuseAllocator &allocator() const;

	void reset();

	static const char *csv_header();

  private:
	void settle_one(const RawTimestampQuery &query, uint64_t settled_frame, FrameSettlement &settlement);
	void release_row_slots(const TimestampTableRow &row);
	void sync_allocator_counters();

	CalibrationConfig config_;
	bool timestamp_available_{true};
	uint64_t current_frame_{0};
	uint64_t frames_begun_{0};
	QueryPoolReuseAllocator allocator_;
	std::vector<TimestampTableRow> rows_;
	DriverOverheadCalibrator overhead_calibrator_;
	OverheadCalibration overhead_result_;
	DeviationEvaluator deviation_;
	TimestampMonotonicGuard monotonic_guard_;
	SettlementCounters counters_;
};

}        // namespace vkb::gpu_timing
