/**
 * @file tests/integration/test_video_idr_detection.cpp
 * @brief Unit tests for NAL-based IDR frame detection.
 */

// test includes
#include "../tests_common.h"

// standard includes
#include <cstdint>
#include <initializer_list>
#include <vector>

// local includes
#include "src/video.h"

namespace {
  /**
   * @brief Wrap raw bytes for the NAL scanner.
   *
   * @param list Bytes of the encoded Annex-B stream.
   * @return Byte vector holding the stream.
   */
  std::vector<std::uint8_t> bytes(std::initializer_list<std::uint8_t> list) {
    return {list};
  }
}

TEST(VideoIdrDetection, H264HeadersOnlyAreNotIdr) {
  auto stream = bytes({0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x0a,  // SPS
                       0x00, 0x00, 0x01, 0x68, 0xce, 0x3c});      // PPS

  EXPECT_FALSE(video::idr_in_nal_stream(stream.data(), stream.size(), video::format_h264));
}

TEST(VideoIdrDetection, H264IdrNalIsDetected) {
  auto stream = bytes({0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x0a,  // SPS
                       0x00, 0x00, 0x01, 0x68, 0xce, 0x3c,        // PPS
                       0x00, 0x00, 0x01, 0x65});                  // IDR

  EXPECT_TRUE(video::idr_in_nal_stream(stream.data(), stream.size(), video::format_h264));
}

TEST(VideoIdrDetection, H264FourByteStartCodeIsDetected) {
  auto stream = bytes({0x00, 0x00, 0x00, 0x01, 0x65});  // IDR

  EXPECT_TRUE(video::idr_in_nal_stream(stream.data(), stream.size(), video::format_h264));
}

TEST(VideoIdrDetection, H264NonIdrOnlyIsNotIdr) {
  auto stream = bytes({0x00, 0x00, 0x01, 0x41});  // non-IDR slice

  EXPECT_FALSE(video::idr_in_nal_stream(stream.data(), stream.size(), video::format_h264));
}

TEST(VideoIdrDetection, HevcIdrTypesAreDetected) {
  auto stream = bytes({0x00, 0x00, 0x01, 0x26, 0x01});  // IDR_W_RADL (19)

  EXPECT_TRUE(video::idr_in_nal_stream(stream.data(), stream.size(), video::format_hevc));

  auto stream2 = bytes({0x00, 0x00, 0x01, 0x28, 0x01});  // IDR_N_LP (20)

  EXPECT_TRUE(video::idr_in_nal_stream(stream2.data(), stream2.size(), video::format_hevc));
}

TEST(VideoIdrDetection, HevcNonIdrOnlyIsNotIdr) {
  auto stream = bytes({0x00, 0x00, 0x01, 0x02, 0x01});  // TRAIL_R (1)

  EXPECT_FALSE(video::idr_in_nal_stream(stream.data(), stream.size(), video::format_hevc));
}

TEST(VideoIdrDetection, ShortStreamsAreRejected) {
  auto stream = bytes({0x00, 0x00, 0x01});

  EXPECT_FALSE(video::idr_in_nal_stream(stream.data(), stream.size(), video::format_h264));
  EXPECT_FALSE(video::idr_in_nal_stream(nullptr, 0, video::format_h264));
}
