/**
 * @file src/platform/linux/v4l2m2m.cpp
 * @brief Native V4L2 M2M encoder backend — the direct iris path.
 *
 * The capture DMA-BUF is converted to NV12 by the GPU (the same EGL shader
 * pipeline the VA-API path uses) into a GBM NV12 buffer ring whose plane fds
 * are queued directly into the encoder's OUTPUT queue with V4L2_MEMORY_DMABUF.
 * The CAPTURE queue's buffer sizes come from the driver — no guessed sizing.
 * IDR frames are forced with V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME and detected
 * by NAL content, because the iris driver does not flag keyframe packets.
 */

// local includes
// platform includes
#include "graphics.h"

// standard includes
#include <array>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

// lib includes
#include <linux/videodev2.h>
#include <drm_fourcc.h>
#include <gbm.h>

using namespace std::chrono_literals;

namespace platf::v4l2m2m {
  /**
   * @brief Run an ioctl, retrying on interruption.
   *
   * @param fd Device file descriptor.
   * @param request Ioctl request code.
   * @param arg Ioctl argument.
   * @return The ioctl result; -1 with errno set on failure.
   */
  static int xioctl(int fd, unsigned long request, void *arg) {
    int ret;
    do {
      ret = ioctl(fd, request, arg);
    } while (ret == -1 && errno == EINTR);
    return ret;
  }

  /**
   * @brief Detect an IDR frame in an Annex-B NAL stream by parsing NAL types.
   *
   * The iris driver does not flag keyframe packets, so the packet key flag
   * alone misses real IDR frames. H.264 IDR frames start with NAL type 5;
   * start-code emulation prevention guarantees the 3-byte start code cannot
   * appear inside a NAL.
   *
   * @param data Encoded Annex-B byte stream.
   * @param size Byte count of the stream.
   * @return True when the stream contains an IDR NAL unit.
   */
  static bool idr_in_nal_stream(const std::uint8_t *data, std::size_t size) {
    if (!data || size < 4) {
      return false;
    }

    for (std::size_t i = 0; i + 3 < size; ++i) {
      if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 && (data[i + 3] & 0x1f) == 5) {
        return true;
      }
    }

    return false;
  }

  /**
   * @brief A mapped CAPTURE queue buffer.
   */
  struct capture_buf_t {
    void *start = nullptr;  ///< Mapped bitstream storage.
    std::size_t size = 0;  ///< Mapped byte count.
  };

  /**
   * @brief Stateful V4L2 M2M encoder device.
   *
   * The OUTPUT queue runs in DMABUF memory mode: NV12 plane fds come from the
   * encode device's GBM ring. The CAPTURE queue runs in MMAP mode with
   * driver-reported buffer sizes.
   */
  struct device_t {
    int fd = -1;
    std::vector<capture_buf_t> capture_bufs;  ///< Mapped CAPTURE queue buffers.
    std::uint64_t output_index_ = 0;  ///< Rolling OUTPUT queue slot counter.
    std::uint32_t output_size_ = 0;  ///< Driver-adjusted OUTPUT plane size.
    bool force_idr_ = false;  ///< The next queued frame becomes an IDR.

    /**
     * @brief Scan video nodes for an M2M encoder accepting NV12 at this size.
     *
     * Prefers the X1E's iris driver but accepts any M2M encoder that takes
     * NV12 multiplanar input.
     *
     * @param width Requested encode width.
     * @param height Requested encode height.
     * @return Opened encoder fd, or -1 when no node qualifies.
     */
    static int open_encoder_node(int width, int height) {
      int fallback = -1;

      for (int n = 0; n < 64; ++n) {
        auto path = std::format("/dev/video{}", n);
        int fd = open(path.c_str(), O_RDWR | O_NONBLOCK, 0);
        if (fd < 0) {
          continue;
        }

        v4l2_capability cap {};
        if (xioctl(fd, VIDIOC_QUERYCAP, &cap) || !(cap.capabilities & V4L2_CAP_VIDEO_M2M_MPLANE) || !(cap.capabilities & V4L2_CAP_STREAMING)) {
          close(fd);
          continue;
        }

        v4l2_format fmt {};
        fmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
        fmt.fmt.pix_mp.width = width;
        fmt.fmt.pix_mp.height = height;
        fmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_NV12;
        if (xioctl(fd, VIDIOC_TRY_FMT, &fmt)) {
          close(fd);
          continue;
        }

        auto driver = reinterpret_cast<const char *>(cap.driver);
        BOOST_LOG(info) << "[v4l2m2m] candidate "sv << path << ": driver="sv << driver << " card="sv << reinterpret_cast<const char *>(cap.card);

        if (std::string_view(driver).find("iris") != std::string_view::npos) {
          return fd;
        }

        if (fallback < 0) {
          fallback = fd;
        } else {
          close(fd);
        }
      }

      return fallback;
    }

    /**
     * @brief Open the encoder node and negotiate both queues.
     *
     * @param width Encode width.
     * @param height Encode height.
     * @param bitrate_kbps Target bitrate in kilobits per second.
     * @return Zero on success.
     */
    int init(int width, int height, int bitrate_kbps) {
      fd = open_encoder_node(width, height);
      if (fd < 0) {
        BOOST_LOG(error) << "[v4l2m2m] no M2M encoder node found"sv;
        return -1;
      }

      // OUTPUT queue: NV12, DMABUF memory, buffers supplied by the GBM ring.
      v4l2_format fmt {};
      fmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
      fmt.fmt.pix_mp.width = width;
      fmt.fmt.pix_mp.height = height;
      fmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_NV12;
      fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
      fmt.fmt.pix_mp.colorspace = V4L2_COLORSPACE_REC709;
      fmt.fmt.pix_mp.quantization = V4L2_QUANTIZATION_FULL_RANGE;
      fmt.fmt.pix_mp.ycbcr_enc = V4L2_YCBCR_ENC_709;
      if (xioctl(fd, VIDIOC_S_FMT, &fmt)) {
        BOOST_LOG(error) << "[v4l2m2m] OUTPUT S_FMT failed"sv;
        return -1;
      }
      output_size_ = fmt.fmt.pix_mp.plane_fmt[0].sizeimage;
      BOOST_LOG(info) << "[v4l2m2m] OUTPUT: "sv << fmt.fmt.pix_mp.width << 'x' << fmt.fmt.pix_mp.height << " sizeimage="sv << output_size_;

      v4l2_requestbuffers req {};
      req.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
      req.memory = V4L2_MEMORY_DMABUF;
      req.count = 4;
      if (xioctl(fd, VIDIOC_REQBUFS, &req) || req.count < 2) {
        BOOST_LOG(error) << "[v4l2m2m] OUTPUT REQBUFS(DMABUF) failed"sv;
        return -1;
      }

      // CAPTURE queue: H.264, MMAP memory, driver-reported buffer sizes.
      fmt = {};
      fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
      fmt.fmt.pix_mp.width = width;
      fmt.fmt.pix_mp.height = height;
      fmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_H264;
      fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
      if (xioctl(fd, VIDIOC_S_FMT, &fmt)) {
        BOOST_LOG(error) << "[v4l2m2m] CAPTURE S_FMT failed"sv;
        return -1;
      }
      BOOST_LOG(info) << "[v4l2m2m] CAPTURE sizeimage="sv << fmt.fmt.pix_mp.plane_fmt[0].sizeimage;

      req = {};
      req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
      req.memory = V4L2_MEMORY_MMAP;
      req.count = 8;
      if (xioctl(fd, VIDIOC_REQBUFS, &req)) {
        BOOST_LOG(error) << "[v4l2m2m] CAPTURE REQBUFS(MMAP) failed"sv;
        return -1;
      }

      capture_bufs.resize(req.count);
      for (std::uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer buf {};
        v4l2_plane plane {};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        buf.m.planes = &plane;
        buf.length = 1;
        if (xioctl(fd, VIDIOC_QUERYBUF, &buf)) {
          BOOST_LOG(error) << "[v4l2m2m] QUERYBUF "sv << i << " failed"sv;
          return -1;
        }

        capture_bufs[i].size = plane.length;
        capture_bufs[i].start = mmap(nullptr, plane.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, plane.m.mem_offset);
        if (capture_bufs[i].start == MAP_FAILED) {
          BOOST_LOG(error) << "[v4l2m2m] mmap "sv << i << " failed"sv;
          return -1;
        }
      }

      // Bitrate controls: CBR at the negotiated rate.
      v4l2_ext_controls ctrls {};
      std::array<v4l2_ext_control, 3> ctrl {};
      ctrls.ctrl_class = V4L2_CTRL_CLASS_MPEG;
      ctrls.controls = ctrl.data();
      ctrl[0].id = V4L2_CID_MPEG_VIDEO_BITRATE;
      ctrl[0].value = bitrate_kbps * 1000;
      ctrl[1].id = V4L2_CID_MPEG_VIDEO_BITRATE_MODE;
      ctrl[1].value = V4L2_MPEG_VIDEO_BITRATE_MODE_CBR;
      ctrl[2].id = V4L2_CID_MPEG_VIDEO_GOP_SIZE;
      ctrl[2].value = 0;  // GOP is driven entirely by forced IDRs
      ctrls.count = 3;
      if (xioctl(fd, VIDIOC_S_EXT_CTRLS, &ctrls)) {
        BOOST_LOG(warning) << "[v4l2m2m] bitrate controls rejected — using driver defaults"sv;
      }

      v4l2_buf_type out_type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
      v4l2_buf_type cap_type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
      if (xioctl(fd, VIDIOC_STREAMON, &out_type) || xioctl(fd, VIDIOC_STREAMON, &cap_type)) {
        BOOST_LOG(error) << "[v4l2m2m] STREAMON failed"sv;
        return -1;
      }

      return 0;
    }

    /**
     * @brief Tear the encoder down.
     */
    void fini() {
      if (fd < 0) {
        return;
      }
      for (auto &cbuf : capture_bufs) {
        if (cbuf.start && cbuf.start != MAP_FAILED) {
          munmap(cbuf.start, cbuf.size);
        }
      }
      capture_bufs.clear();
      close(fd);
      fd = -1;
    }

    /**
     * @brief Queue one converted NV12 frame into the encoder.
     *
     * @param fds Per-plane DMA-BUF file descriptors.
     * @param frame_nr Frame number encoded into the buffer timestamp so the
     *                 completed packet can be matched back to its input.
     * @return Zero on success.
     */
    int queue_input(const std::array<int, 2> &fds, int64_t frame_nr) {
      if (force_idr_) {
        v4l2_ext_controls ctrls {};
        v4l2_ext_control ctrl {};
        ctrls.ctrl_class = V4L2_CTRL_CLASS_MPEG;
        ctrls.controls = &ctrl;
        ctrls.count = 1;
        ctrl.id = V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME;
        if (xioctl(fd, VIDIOC_S_EXT_CTRLS, &ctrls)) {
          BOOST_LOG(warning) << "[v4l2m2m] FORCE_KEY_FRAME failed"sv;
        }
        force_idr_ = false;
      }

      v4l2_buffer buf {};
      std::array<v4l2_plane, 2> planes {};
      buf.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
      buf.memory = V4L2_MEMORY_DMABUF;
      buf.index = output_index_ % 4;
      buf.m.planes = planes.data();
      buf.length = 2;
      buf.timestamp.tv_sec = frame_nr / 1000;
      buf.timestamp.tv_usec = (frame_nr % 1000) * 1000;
      planes[0].m.fd = fds[0];
      planes[0].bytesused = output_size_;
      planes[1].m.fd = fds[1];
      planes[1].bytesused = output_size_;

      if (xioctl(fd, VIDIOC_QBUF, &buf)) {
        BOOST_LOG(error) << "[v4l2m2m] OUTPUT QBUF failed"sv;
        return -1;
      }
      ++output_index_;

      return 0;
    }

    /**
     * @brief Pull one completed encoded frame out of the encoder.
     *
     * Blocks up to 100 ms for the frame matching frame_nr. Capture buffers
     * are recycled immediately after their bytes are copied out.
     *
     * @param frame_nr Input frame number being waited on.
     * @param data Bitstream bytes for the completed frame.
     * @param idr Set when the completed frame is an IDR frame.
     * @return Zero on success; 1 on timeout; negative on error.
     */
    int dequeue_output(int64_t frame_nr, std::vector<std::uint8_t> &data, bool &idr) {
      auto deadline = std::chrono::steady_clock::now() + 100ms;

      while (std::chrono::steady_clock::now() < deadline) {
        v4l2_buffer buf {};
        v4l2_plane plane {};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.m.planes = &plane;
        buf.length = 1;

        int ret = ioctl(fd, VIDIOC_DQBUF, &buf);
        if (ret == 0) {
          auto want_sec = frame_nr / 1000;
          auto want_usec = (frame_nr % 1000) * 1000;
          bool matched = buf.timestamp.tv_sec == want_sec && buf.timestamp.tv_usec == want_usec;
          if (!matched) {
            BOOST_LOG(warning) << "[v4l2m2m] dropped late packet for frame "sv << (buf.timestamp.tv_sec * 1000 + buf.timestamp.tv_usec / 1000);
          }

          idr = buf.flags & V4L2_BUF_FLAG_KEYFRAME;
          data.assign((std::uint8_t *) capture_bufs[buf.index].start, (std::uint8_t *) capture_bufs[buf.index].start + plane.bytesused);

          // Recycle the capture buffer immediately.
          buf.flags = 0;
          if (xioctl(fd, VIDIOC_QBUF, &buf)) {
            BOOST_LOG(warning) << "[v4l2m2m] CAPTURE requeue failed"sv;
          }

          if (matched) {
            return 0;
          }
          continue;
        }

        if (errno == EAGAIN) {
          pollfd p {fd, POLLIN, 0};
          ret = poll(&p, 1, 20);
          if (ret < 0 && errno != EINTR) {
            return -1;
          }
          continue;
        }

        return -1;
      }

      return 1;
    }

    /**
     * @brief Force the next queued frame to be an IDR frame.
     */
    void request_idr() {
      force_idr_ = true;
    }
  };
}  // namespace platf::v4l2m2m

namespace platf {
  /**
   * @brief Engine state for the native V4L2 M2M encode device.
   */
  struct v4l2m2m_encode_device_t::impl_t {
    /**
     * @brief One GBM-backed NV12 buffer in the encoder's input ring.
     */
    struct ring_entry_t {
      struct gbm_bo *bo = nullptr;  // NV12 buffer allocated from the render node
      egl::nv12_t nv12;  // Render target: per-plane EGLImages + framebuffers
      std::array<int, 2> fds {-1, -1};  // Plane fds handed to the OUTPUT queue
    };

    file_t file;  // DRM render node
    gbm::gbm_t gbm;  // GBM device for NV12 ring allocation
    egl::display_t display;  // EGL display created from the GBM device
    egl::ctx_t ctx;  // EGL context used for the conversion
    egl::sws_t sws;  // EGL shader conversion pipeline
    int width = 0;
    int height = 0;
    int offset_x = 0;
    int offset_y = 0;

    static constexpr std::size_t ring_size = 4;
    std::array<ring_entry_t, ring_size> ring;  // NV12 buffer ring
    std::size_t ring_index = 0;  // Next ring slot to fill
    std::size_t filled_index = 0;  // Ring slot filled by the most recent convert()

    v4l2m2m::device_t v4l2;  // V4L2 M2M engine
    egl::rgb_t rgb;  // Imported capture frame
    std::uint64_t sequence = 0;  // Last seen capture sequence
  };

  int v4l2m2m_encode_device_t::init(int in_width, int in_height, int in_offset_x, int in_offset_y) {
    impl = std::make_unique<impl_t>();
    impl->width = in_width;
    impl->height = in_height;
    impl->offset_x = in_offset_x;
    impl->offset_y = in_offset_y;

    auto render_path = resolve_render_device();
    if (render_path.empty()) {
      BOOST_LOG(error) << "[v4l2m2m] no render device found"sv;
      return -1;
    }
    int render_fd = open(render_path.c_str(), O_RDWR);
    if (render_fd < 0) {
      BOOST_LOG(error) << "[v4l2m2m] Couldn't open render device: "sv << render_path;
      return -1;
    }
    impl->file = file_t {render_fd};

    if (!gbm::create_device) {
      BOOST_LOG(error) << "[v4l2m2m] libgbm not initialized"sv;
      return -1;
    }

    impl->gbm.reset(gbm::create_device(impl->file.el));
    if (!impl->gbm) {
      BOOST_LOG(error) << "[v4l2m2m] Couldn't create GBM device"sv;
      return -1;
    }

    impl->display = egl::make_display(impl->gbm.get());
    if (!impl->display) {
      BOOST_LOG(error) << "[v4l2m2m] Couldn't create EGL display"sv;
      return -1;
    }

    auto ctx_opt = egl::make_ctx(impl->display.get());
    if (!ctx_opt) {
      BOOST_LOG(error) << "[v4l2m2m] Couldn't create EGL context"sv;
      return -1;
    }
    impl->ctx = std::move(*ctx_opt);

    // The GBM NV12 ring: linear NV12 buffers the VPU imports via DMABUF.
    auto *gbm_dev = reinterpret_cast<gbm_device *>(impl->gbm.get());
    for (auto &entry : impl->ring) {
      entry.bo = gbm_bo_create(gbm_dev, in_width, in_height, GBM_FORMAT_NV12, GBM_BO_USE_LINEAR);
      if (!entry.bo) {
        BOOST_LOG(error) << "[v4l2m2m] gbm_bo_create(NV12) failed"sv;
        return -1;
      }

      int bo_fd = gbm_bo_get_fd(entry.bo);
      if (bo_fd < 0) {
        BOOST_LOG(error) << "[v4l2m2m] gbm_bo_get_fd failed"sv;
        return -1;
      }

      // One fd per plane for ownership; the NV12 image's fd count.
      std::array<file_t, egl::nv12_img_t::num_fds> fds {};
      for (auto &f : fds) {
        f = file_t {dup(bo_fd)};
      }
      close(bo_fd);

      entry.fds = {fds[0].el, fds[1].el};

      std::uint32_t y_stride = gbm_bo_get_stride_for_plane(entry.bo, 0);

      egl::surface_descriptor_t y_desc {};
      y_desc.width = in_width;
      y_desc.height = in_height;
      y_desc.fds = {fds[0].el, -1, -1, -1};
      y_desc.fourcc = DRM_FORMAT_R8;
      y_desc.modifier = 0;  // GBM_BO_USE_LINEAR
      y_desc.pitches = {y_stride, 0, 0, 0};
      y_desc.offsets = {0, 0, 0, 0};

      egl::surface_descriptor_t uv_desc {};
      uv_desc.width = in_width / 2;
      uv_desc.height = in_height / 2;
      uv_desc.fds = {fds[1].el, -1, -1, -1};
      uv_desc.fourcc = DRM_FORMAT_GR88;
      uv_desc.modifier = 0;
      uv_desc.pitches = {(std::uint32_t) gbm_bo_get_stride_for_plane(entry.bo, 1), 0, 0, 0};
      uv_desc.offsets = {y_stride * (std::uint32_t) in_height, 0, 0, 0};

      auto nv12_opt = egl::import_target(impl->display.get(), std::move(fds), y_desc, uv_desc);
      if (!nv12_opt) {
        BOOST_LOG(error) << "[v4l2m2m] NV12 ring import failed"sv;
        return -1;
      }
      entry.nv12 = std::move(*nv12_opt);
    }

    return 0;
  }

  int v4l2m2m_encode_device_t::convert(img_t &img) {
    auto &descriptor = (egl::img_descriptor_t &) img;

    if (descriptor.sequence == 0) {
      impl->rgb = egl::create_blank(img);
    } else if (descriptor.sequence > impl->sequence) {
      impl->sequence = descriptor.sequence;

      impl->rgb = egl::rgb_t {};

      auto rgb_opt = egl::import_source(impl->display.get(), descriptor.sd);
      if (!rgb_opt) {
        return -1;
      }

      impl->rgb = std::move(*rgb_opt);
    }

    auto &entry = impl->ring[impl->ring_index % impl_t::ring_size];
    impl->sws.load_vram(descriptor, impl->offset_x, impl->offset_y, impl->rgb->tex[0], false);
    impl->sws.convert_nv12(entry.nv12->buf);

    impl->filled_index = impl->ring_index % impl_t::ring_size;
    ++impl->ring_index;

    return 0;
  }

  bool v4l2m2m_encode_device_t::init_encoder(int bitrate_kbps, const video::sunshine_colorspace_t &colorspace) {
    auto sws_opt = egl::sws_t::make(impl->width, impl->height, impl->width, impl->height, AV_PIX_FMT_NV12, false);
    if (!sws_opt) {
      BOOST_LOG(error) << "[v4l2m2m] Couldn't create the conversion pipeline"sv;
      return false;
    }
    impl->sws = std::move(*sws_opt);
    impl->sws.apply_colorspace(this->colorspace, false);

    if (impl->v4l2.init(impl->width, impl->height, bitrate_kbps)) {
      return false;
    }

    return true;
  }

  v4l2m2m_encoded_frame v4l2m2m_encode_device_t::encode_frame(uint64_t frame_index, bool force_idr) {
    if (force_idr) {
      impl->v4l2.request_idr();
    }

    auto &entry = impl->ring[impl->filled_index];
    if (impl->v4l2.queue_input(entry.fds, frame_index)) {
      return {};
    }

    v4l2m2m_encoded_frame out;
    out.frame_index = frame_index;

    bool flag_idr = false;
    if (impl->v4l2.dequeue_output(frame_index, out.data, flag_idr)) {
      return {};
    }

    // The iris driver does not flag keyframe packets — detect by NAL content.
    out.idr = flag_idr || v4l2m2m::idr_in_nal_stream(out.data.data(), out.data.size());

    return out;
  }

  v4l2m2m_encode_device_t::v4l2m2m_encode_device_t() noexcept = default;

  v4l2m2m_encode_device_t::~v4l2m2m_encode_device_t() {
    impl->v4l2.fini();
  }
}  // namespace platf
