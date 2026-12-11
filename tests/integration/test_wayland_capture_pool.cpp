/**
 * @file tests/integration/test_wayland_capture_pool.cpp
 * @brief Unit tests for the pooled linear capture buffer reuse decision.
 */

// test includes
#include "../tests_common.h"

// standard includes
#include <cstdint>

#ifdef SUNSHINE_BUILD_WAYLAND

// local includes
#include "src/platform/linux/wayland.h"

namespace {
  constexpr std::uint32_t format_a = 0x34325258;  ///< Arbitrary DRM FourCC standing in for the capture format.
  constexpr std::uint32_t format_b = 0x34324258;  ///< A second DRM FourCC the compositor could switch to.

  /**
   * @brief Build a pool entry whose allocation is live and described.
   * @param format DRM pixel format the entry was allocated for.
   * @param width Entry width in pixels.
   * @param height Entry height in pixels.
   * @return Pool entry that reports a live allocation.
   */
  wl::pooled_buffer_t allocated_entry(std::uint32_t format, std::uint32_t width, std::uint32_t height) {
    wl::pooled_buffer_t entry;
    entry.bo = reinterpret_cast<struct gbm_bo *>(std::uintptr_t {1});  // Non-null stands in for a live GBM allocation.
    entry.format = format;
    entry.width = width;
    entry.height = height;
    return entry;
  }
}  // namespace

TEST(WaylandCapturePool, EmptyPoolNeverMatches) {
  wl::pooled_buffer_t pooled;

  EXPECT_FALSE(pooled.matches(format_a, 2732, 2048));
}

TEST(WaylandCapturePool, MatchingGeometryReusesPooledBuffer) {
  auto pooled = allocated_entry(format_a, 2732, 2048);

  EXPECT_TRUE(pooled.matches(format_a, 2732, 2048));
}

TEST(WaylandCapturePool, ChangedGeometryReallocates) {
  auto pooled = allocated_entry(format_a, 2732, 2048);

  EXPECT_FALSE(pooled.matches(format_a, 2560, 1440));
}

TEST(WaylandCapturePool, ChangedFormatReallocates) {
  auto pooled = allocated_entry(format_a, 2732, 2048);

  EXPECT_FALSE(pooled.matches(format_b, 2732, 2048));
}

#endif
