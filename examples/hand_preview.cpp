#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "ht/hand_tracker.h"

namespace {

volatile std::sig_atomic_t g_interrupted = 0;

extern "C" void OnSignal(int) { g_interrupted = 1; }

struct Options {
  std::string device = "/dev/video0";
  int width = 1280;
  int height = 720;
  int max_hands = 2;
  int threads = 2;
  int redetect_interval = 4;
  int frames = 0;
  bool mirror = true;
  bool fixture = false;
  bool headless = false;
  bool help = false;
};

void PrintUsage(const char* argv0) {
  std::cout << "Usage: " << argv0 << " [options]\n"
            << "  --device PATH     V4L2 video device (default: /dev/video0)\n"
            << "  --width N         Requested frame width (default: 1280)\n"
            << "  --height N        Requested frame height (default: 720)\n"
            << "  --max-hands N           Maximum hands to track (default: 2)\n"
            << "  --threads N             ONNX Runtime intra-op threads (default: 2)\n"
            << "  --redetect-interval N   Palm re-detect interval when slots are free (default: 4)\n"
            << "  --no-mirror       Disable horizontal webcam mirroring\n"
            << "  --fixture         Use bundled hand_rgb fixture instead of camera\n"
            << "  --frames N        Stop after N frames (0 = until quit)\n"
            << "  --headless        Do not open an X11 window\n"
            << "  --help            Show this message\n";
}

bool ParseInt(const char* s, int& out) {
  if (s == nullptr || s[0] == '\0') return false;
  char* end = nullptr;
  const long val = std::strtol(s, &end, 10);
  if (end == s || *end != '\0') return false;
  out = static_cast<int>(val);
  return true;
}

bool ParseArgs(int argc, char** argv, Options& opts, std::string& error) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        error = std::string("missing argument for ") + flag;
        return nullptr;
      }
      return argv[++i];
    };

    if (arg == "--help" || arg == "-h") {
      opts.help = true;
      return true;
    } else if (arg == "--device") {
      const char* v = need_value("--device");
      if (!v) return false;
      opts.device = v;
    } else if (arg == "--width") {
      const char* v = need_value("--width");
      if (!v || !ParseInt(v, opts.width) || opts.width <= 0) {
        error = "invalid --width";
        return false;
      }
    } else if (arg == "--height") {
      const char* v = need_value("--height");
      if (!v || !ParseInt(v, opts.height) || opts.height <= 0) {
        error = "invalid --height";
        return false;
      }
    } else if (arg == "--max-hands") {
      const char* v = need_value("--max-hands");
      if (!v || !ParseInt(v, opts.max_hands) || opts.max_hands <= 0) {
        error = "invalid --max-hands";
        return false;
      }
    } else if (arg == "--threads") {
      const char* v = need_value("--threads");
      if (!v || !ParseInt(v, opts.threads) || opts.threads <= 0) {
        error = "invalid --threads";
        return false;
      }
    } else if (arg == "--redetect-interval") {
      const char* v = need_value("--redetect-interval");
      if (!v || !ParseInt(v, opts.redetect_interval) ||
          opts.redetect_interval <= 0) {
        error = "invalid --redetect-interval";
        return false;
      }
    } else if (arg == "--frames") {
      const char* v = need_value("--frames");
      if (!v || !ParseInt(v, opts.frames) || opts.frames < 0) {
        error = "invalid --frames";
        return false;
      }
    } else if (arg == "--no-mirror") {
      opts.mirror = false;
    } else if (arg == "--fixture") {
      opts.fixture = true;
      opts.mirror = false;
    } else if (arg == "--headless") {
      opts.headless = true;
    } else {
      error = "unknown option: " + arg;
      return false;
    }
  }
  return true;
}

int xioctl(int fd, unsigned long req, void* arg) {
  int r = 0;
  do {
    r = ::ioctl(fd, req, arg);
  } while (r == -1 && errno == EINTR);
  return r;
}

uint8_t ClampU8(int v) {
  return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

void ConvertYuyvToRgb(const uint8_t* src, int width, int height,
                      int bytes_per_line, bool mirror, uint8_t* dst) {
  for (int y = 0; y < height; ++y) {
    const uint8_t* row = src + static_cast<std::size_t>(y) * bytes_per_line;
    uint8_t* out_row = dst + static_cast<std::size_t>(y) * width * 3;
    for (int x = 0; x + 1 < width; x += 2) {
      const uint8_t* p = row + static_cast<std::size_t>(x) * 2;
      const int y0 = p[0];
      const int u = p[1];
      const int y1 = p[2];
      const int v = p[3];

      const int c0 = y0 - 16;
      const int c1 = y1 - 16;
      const int d = u - 128;
      const int e = v - 128;

      const uint8_t r0 = ClampU8((298 * c0 + 409 * e + 128) >> 8);
      const uint8_t g0 = ClampU8((298 * c0 - 100 * d - 208 * e + 128) >> 8);
      const uint8_t b0 = ClampU8((298 * c0 + 516 * d + 128) >> 8);

      const uint8_t r1 = ClampU8((298 * c1 + 409 * e + 128) >> 8);
      const uint8_t g1 = ClampU8((298 * c1 - 100 * d - 208 * e + 128) >> 8);
      const uint8_t b1 = ClampU8((298 * c1 + 516 * d + 128) >> 8);

      const int dst_x0 = mirror ? (width - 1 - x) : x;
      const int dst_x1 = mirror ? (width - 2 - x) : (x + 1);

      out_row[dst_x0 * 3 + 0] = r0;
      out_row[dst_x0 * 3 + 1] = g0;
      out_row[dst_x0 * 3 + 2] = b0;
      out_row[dst_x1 * 3 + 0] = r1;
      out_row[dst_x1 * 3 + 1] = g1;
      out_row[dst_x1 * 3 + 2] = b1;
    }
  }
}

class V4l2Camera {
 public:
  ~V4l2Camera() { Close(); }

  bool Open(const std::string& device, int req_w, int req_h,
            std::string& error) {
    fd_ = ::open(device.c_str(), O_RDWR | O_NONBLOCK);
    if (fd_ < 0) {
      error = "failed to open " + device + ": " + std::strerror(errno);
      return false;
    }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = static_cast<uint32_t>(req_w);
    fmt.fmt.pix.height = static_cast<uint32_t>(req_h);
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_ANY;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) < 0) {
      error = "VIDIOC_S_FMT failed on " + device + ": " + std::strerror(errno);
      Close();
      return false;
    }
    if (fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
      error = device + " does not support YUYV pixel format";
      Close();
      return false;
    }

    width_ = static_cast<int>(fmt.fmt.pix.width);
    height_ = static_cast<int>(fmt.fmt.pix.height);
    bytes_per_line_ = static_cast<int>(fmt.fmt.pix.bytesperline);
    if (bytes_per_line_ < width_ * 2) bytes_per_line_ = width_ * 2;

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
      error = "VIDIOC_REQBUFS failed on " + device + ": " + std::strerror(errno);
      Close();
      return false;
    }

    buffers_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer buf{};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = i;
      if (xioctl(fd_, VIDIOC_QUERYBUF, &buf) < 0) {
        error = "VIDIOC_QUERYBUF failed: " + std::string(std::strerror(errno));
        Close();
        return false;
      }
      void* ptr = ::mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED,
                         fd_, buf.m.offset);
      if (ptr == MAP_FAILED) {
        error = "mmap failed: " + std::string(std::strerror(errno));
        Close();
        return false;
      }
      buffers_[i] = {ptr, buf.length};
    }

    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer buf{};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = i;
      if (xioctl(fd_, VIDIOC_QBUF, &buf) < 0) {
        error = "VIDIOC_QBUF failed: " + std::string(std::strerror(errno));
        Close();
        return false;
      }
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) < 0) {
      error = "VIDIOC_STREAMON failed: " + std::string(std::strerror(errno));
      Close();
      return false;
    }
    streaming_ = true;
    return true;
  }

  bool GrabRgb(bool mirror, std::vector<uint8_t>& rgb_out, std::string& error) {
    for (;;) {
      pollfd pfd{fd_, POLLIN, 0};
      const int pr = ::poll(&pfd, 1, 200);
      if (pr < 0) {
        if (errno == EINTR) return false;
        error = "poll failed: " + std::string(std::strerror(errno));
        return false;
      }
      if (pr == 0) {
        if (g_interrupted) return false;
        continue;
      }

      v4l2_buffer buf{};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      if (xioctl(fd_, VIDIOC_DQBUF, &buf) < 0) {
        if (errno == EAGAIN) continue;
        error = "VIDIOC_DQBUF failed: " + std::string(std::strerror(errno));
        return false;
      }

      rgb_out.resize(static_cast<std::size_t>(width_) * height_ * 3);
      ConvertYuyvToRgb(static_cast<const uint8_t*>(buffers_[buf.index].start),
                       width_, height_, bytes_per_line_, mirror,
                       rgb_out.data());

      if (xioctl(fd_, VIDIOC_QBUF, &buf) < 0) {
        error = "VIDIOC_QBUF re-queue failed: " +
                std::string(std::strerror(errno));
        return false;
      }
      return true;
    }
  }

  void Close() {
    if (fd_ >= 0 && streaming_) {
      v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      xioctl(fd_, VIDIOC_STREAMOFF, &type);
      streaming_ = false;
    }
    for (auto& b : buffers_) {
      if (b.start != nullptr && b.start != MAP_FAILED) {
        ::munmap(b.start, b.length);
      }
    }
    buffers_.clear();
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  int width() const { return width_; }
  int height() const { return height_; }

 private:
  struct Buffer {
    void* start = nullptr;
    std::size_t length = 0;
  };

  int fd_ = -1;
  bool streaming_ = false;
  int width_ = 0;
  int height_ = 0;
  int bytes_per_line_ = 0;
  std::vector<Buffer> buffers_;
};

bool LoadFixtureRgb(const std::string& dir, std::vector<uint8_t>& rgb,
                    int& width, int& height, std::string& error) {
  const std::string txt_path = dir + "/hand_rgb.txt";
  const std::string raw_path = dir + "/hand_rgb.raw";

  std::ifstream txt(txt_path);
  if (!txt) {
    error = "cannot open fixture sidecar: " + txt_path;
    return false;
  }
  int channels = 0;
  if (!(txt >> width >> height >> channels) || width <= 0 || height <= 0 ||
      channels != 3) {
    error = "invalid fixture sidecar: " + txt_path;
    return false;
  }

  const std::size_t expected =
      static_cast<std::size_t>(width) * height * 3u;
  rgb.resize(expected);
  std::FILE* f = std::fopen(raw_path.c_str(), "rb");
  if (!f) {
    error = "cannot open fixture raw file: " + raw_path;
    return false;
  }
  const std::size_t got = std::fread(rgb.data(), 1, expected, f);
  std::fclose(f);
  if (got != expected) {
    error = "short read on " + raw_path;
    return false;
  }
  return true;
}

struct RgbColor {
  uint8_t r, g, b;
};

constexpr RgbColor kTrackColors[] = {
    {0, 140, 255},   // azure
    {255, 200, 0},   // gold
    {0, 220, 90},    // green
    {220, 60, 255},  // magenta
    {255, 80, 80},   // coral
    {80, 255, 255},  // cyan
};

constexpr std::pair<int, int> kConnections[] = {
    {0, 1},   {1, 2},   {2, 3},   {3, 4},    // thumb
    {0, 5},   {5, 6},   {6, 7},   {7, 8},    // index
    {9, 10},  {10, 11}, {11, 12},            // middle
    {13, 14}, {14, 15}, {15, 16},            // ring
    {0, 17},  {17, 18}, {18, 19}, {19, 20},  // pinky
    {5, 9},   {9, 13},  {13, 17},            // palm
};

bool IsFingertip(int idx) {
  return idx == 4 || idx == 8 || idx == 12 || idx == 16 || idx == 20;
}

void PutPixelRgb(uint8_t* rgb, int w, int h, int x, int y, RgbColor c) {
  if (x < 0 || x >= w || y < 0 || y >= h) return;
  uint8_t* p = rgb + (static_cast<std::size_t>(y) * w + x) * 3;
  p[0] = c.r;
  p[1] = c.g;
  p[2] = c.b;
}

void DrawCircleFilled(uint8_t* rgb, int w, int h, int cx, int cy, int radius,
                      RgbColor c) {
  const int r2 = radius * radius;
  for (int dy = -radius; dy <= radius; ++dy) {
    for (int dx = -radius; dx <= radius; ++dx) {
      if (dx * dx + dy * dy <= r2) {
        PutPixelRgb(rgb, w, h, cx + dx, cy + dy, c);
      }
    }
  }
}

void DrawLineThick(uint8_t* rgb, int w, int h, int x0, int y0, int x1, int y1,
                   int radius, RgbColor c) {
  int dx = std::abs(x1 - x0);
  int sx = x0 < x1 ? 1 : -1;
  int dy = -std::abs(y1 - y0);
  int sy = y0 < y1 ? 1 : -1;
  int err = dx + dy;

  for (;;) {
    DrawCircleFilled(rgb, w, h, x0, y0, radius, c);
    if (x0 == x1 && y0 == y1) break;
    const int e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      x0 += sx;
    }
    if (e2 <= dx) {
      err += dx;
      y0 += sy;
    }
  }
}

int ToPixelCoord(float norm, int extent) {
  const float scaled = norm * static_cast<float>(extent);
  const float clamped =
      std::min(std::max(scaled, 0.0f), static_cast<float>(extent - 1));
  return static_cast<int>(std::lround(clamped));
}

void DrawHandsOverlay(uint8_t* rgb, int w, int h, const ht_hand* hands,
                      int count) {
  for (int i = 0; i < count; ++i) {
    const ht_hand& hand = hands[i];
    const RgbColor color = kTrackColors[hand.track_id % 6];

    int px[HT_LANDMARK_COUNT];
    int py[HT_LANDMARK_COUNT];
    bool valid[HT_LANDMARK_COUNT];

    for (int k = 0; k < HT_LANDMARK_COUNT; ++k) {
      const float x = hand.landmarks[k].x;
      const float y = hand.landmarks[k].y;
      valid[k] = std::isfinite(x) && std::isfinite(y);
      if (valid[k]) {
        px[k] = ToPixelCoord(x, w);
        py[k] = ToPixelCoord(y, h);
      }
    }

    for (const auto& edge : kConnections) {
      if (valid[edge.first] && valid[edge.second]) {
        DrawLineThick(rgb, w, h, px[edge.first], py[edge.first],
                      px[edge.second], py[edge.second], 1, color);
      }
    }

    for (int k = 0; k < HT_LANDMARK_COUNT; ++k) {
      if (!valid[k]) continue;
      if (IsFingertip(k)) {
        DrawCircleFilled(rgb, w, h, px[k], py[k], 6, {255, 255, 255});
        DrawCircleFilled(rgb, w, h, px[k], py[k], 4, color);
      } else {
        DrawCircleFilled(rgb, w, h, px[k], py[k], 4, {20, 20, 20});
        DrawCircleFilled(rgb, w, h, px[k], py[k], 3, color);
      }
    }
  }
}

class X11Window {
 public:
  ~X11Window() { Close(); }

  bool Open(int width, int height, const std::string& title,
            std::string& error) {
    display_ = XOpenDisplay(nullptr);
    if (display_ == nullptr) {
      error = "XOpenDisplay failed (check DISPLAY)";
      return false;
    }

    const int screen = DefaultScreen(display_);
    Visual* visual = DefaultVisual(display_, screen);
    const int depth = DefaultDepth(display_, screen);
    if (depth != 24 && depth != 32) {
      error = "unsupported X11 display depth: " + std::to_string(depth);
      Close();
      return false;
    }

    width_ = width;
    height_ = height;

    window_ = XCreateSimpleWindow(display_, RootWindow(display_, screen), 0, 0,
                                  static_cast<unsigned int>(width),
                                  static_cast<unsigned int>(height), 1,
                                  BlackPixel(display_, screen),
                                  BlackPixel(display_, screen));
    XStoreName(display_, window_, title.c_str());
    XSelectInput(display_, window_, KeyPressMask | ExposureMask);

    wm_delete_ = XInternAtom(display_, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(display_, window_, &wm_delete_, 1);

    gc_ = XCreateGC(display_, window_, 0, nullptr);
    bgra_.assign(static_cast<std::size_t>(width) * height, 0u);
    ximg_ = XCreateImage(display_, visual, static_cast<unsigned int>(depth),
                         ZPixmap, 0, nullptr, static_cast<unsigned int>(width),
                         static_cast<unsigned int>(height), 32, width * 4);
    if (ximg_ == nullptr) {
      error = "XCreateImage failed";
      Close();
      return false;
    }
    ximg_->data = reinterpret_cast<char*>(bgra_.data());

    XMapWindow(display_, window_);
    XFlush(display_);
    return true;
  }

  void Present(const uint8_t* rgb) {
    const std::size_t n = static_cast<std::size_t>(width_) * height_;
    for (std::size_t i = 0; i < n; ++i) {
      const uint32_t r = rgb[i * 3 + 0];
      const uint32_t g = rgb[i * 3 + 1];
      const uint32_t b = rgb[i * 3 + 2];
      bgra_[i] = (r << 16) | (g << 8) | b;
    }
    XPutImage(display_, window_, gc_, ximg_, 0, 0, 0, 0,
              static_cast<unsigned int>(width_),
              static_cast<unsigned int>(height_));
    XFlush(display_);
  }

  void SetTitle(const std::string& title) {
    if (display_ != nullptr && window_ != 0) {
      XStoreName(display_, window_, title.c_str());
    }
  }

  bool PollShouldQuit() {
    while (XPending(display_) > 0) {
      XEvent ev{};
      XNextEvent(display_, &ev);
      if (ev.type == ClientMessage &&
          static_cast<Atom>(ev.xclient.data.l[0]) == wm_delete_) {
        return true;
      }
      if (ev.type == KeyPress) {
        const KeySym sym = XLookupKeysym(&ev.xkey, 0);
        if (sym == XK_Escape || sym == XK_q || sym == XK_Q) {
          return true;
        }
      }
    }
    return false;
  }

  void Close() {
    if (ximg_ != nullptr) {
      ximg_->data = nullptr;
      XDestroyImage(ximg_);
      ximg_ = nullptr;
    }
    if (display_ != nullptr) {
      if (gc_ != nullptr) {
        XFreeGC(display_, gc_);
        gc_ = nullptr;
      }
      if (window_ != 0) {
        XDestroyWindow(display_, window_);
        window_ = 0;
      }
      XCloseDisplay(display_);
      display_ = nullptr;
    }
  }

 private:
  Display* display_ = nullptr;
  Window window_ = 0;
  GC gc_ = nullptr;
  XImage* ximg_ = nullptr;
  Atom wm_delete_ = 0;
  int width_ = 0;
  int height_ = 0;
  std::vector<uint32_t> bgra_;
};

}  // namespace

int main(int argc, char** argv) {
  Options opts;
  std::string arg_error;
  if (!ParseArgs(argc, argv, opts, arg_error)) {
    std::cerr << "error: " << arg_error << "\n";
    PrintUsage(argv[0]);
    return 2;
  }
  if (opts.help) {
    PrintUsage(argv[0]);
    return 0;
  }

  if (ht_abi_version() != HT_ABI_VERSION) {
    std::cerr << "error: libhand_tracker ABI version mismatch (expected "
              << HT_ABI_VERSION << ", got " << ht_abi_version() << ")\n";
    return 1;
  }

  ht_config cfg{};
  ht_config_defaults(&cfg);
  cfg.palm_model_path = HT_PALM_MODEL_PATH;
  cfg.landmark_model_path = HT_LANDMARK_MODEL_PATH;
  cfg.max_hands = opts.max_hands;
  cfg.intra_op_threads = opts.threads;
  cfg.redetect_interval = opts.redetect_interval;
  cfg.input_mirrored = opts.mirror ? 1 : 0;

  char err_buf[256] = {};
  std::unique_ptr<ht_tracker, decltype(&ht_tracker_destroy)> tracker(
      ht_tracker_create(&cfg, err_buf, sizeof(err_buf)), ht_tracker_destroy);
  if (!tracker) {
    std::cerr << "error: ht_tracker_create failed: " << err_buf << "\n";
    return 1;
  }

  int frame_w = 0;
  int frame_h = 0;
  std::vector<uint8_t> fixture_rgb;
  V4l2Camera camera;

  if (opts.fixture) {
    std::string fix_err;
    if (!LoadFixtureRgb(HT_FIXTURE_DIR, fixture_rgb, frame_w, frame_h,
                        fix_err)) {
      std::cerr << "error: " << fix_err << "\n";
      return 1;
    }
    std::cout << "source: fixture " << frame_w << "x" << frame_h << "\n";
  } else {
    std::string cam_err;
    if (!camera.Open(opts.device, opts.width, opts.height, cam_err)) {
      std::cerr << "error: " << cam_err << "\n";
      return 1;
    }
    frame_w = camera.width();
    frame_h = camera.height();
    std::cout << "source: " << opts.device << " (" << frame_w << "x" << frame_h
              << " YUYV, mirror=" << (opts.mirror ? "on" : "off") << ")\n";
  }

  X11Window window;
  if (!opts.headless) {
    std::string win_err;
    if (!window.Open(frame_w, frame_h, "hand-tracker | starting...", win_err)) {
      std::cerr << "error: " << win_err << "\n";
      return 1;
    }
  }

  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);

  std::vector<uint8_t> rgb;
  std::vector<ht_hand> hands(static_cast<std::size_t>(opts.max_hands));

  const auto start_tp = std::chrono::steady_clock::now();
  auto last_title_tp = start_tp;
  double ema_fps = 0.0;
  int processed = 0;

  while (!g_interrupted) {
    if (opts.frames > 0 && processed >= opts.frames) break;

    if (opts.fixture) {
      rgb = fixture_rgb;
    } else {
      std::string cam_err;
      if (!camera.GrabRgb(opts.mirror, rgb, cam_err)) {
        if (!cam_err.empty()) {
          std::cerr << "error: " << cam_err << "\n";
          return 1;
        }
        break;
      }
    }

    const auto frame_start = std::chrono::steady_clock::now();
    const int64_t timestamp_us =
        std::chrono::duration_cast<std::chrono::microseconds>(frame_start -
                                                              start_tp)
            .count();

    ht_image img{};
    img.data = rgb.data();
    img.width = frame_w;
    img.height = frame_h;
    img.stride = frame_w * 3;
    img.format = HT_PIXEL_RGB8;

    int32_t hand_count = 0;
    if (!ht_tracker_process(tracker.get(), &img, timestamp_us, hands.data(),
                            opts.max_hands, &hand_count, err_buf,
                            sizeof(err_buf))) {
      std::cerr << "error: ht_tracker_process failed: " << err_buf << "\n";
      return 1;
    }
    const auto frame_end = std::chrono::steady_clock::now();

    const int32_t drawn_count = std::min(hand_count, opts.max_hands);
    const double proc_ms =
        std::chrono::duration<double, std::milli>(frame_end - frame_start)
            .count();
    const double inst_fps = proc_ms > 0.0 ? (1000.0 / proc_ms) : 0.0;
    ema_fps = (processed == 0) ? inst_fps : (0.85 * ema_fps + 0.15 * inst_fps);

    if (opts.headless) {
      std::cout << "frame " << processed << ": hands=" << hand_count
                << " (" << std::fixed << std::setprecision(1) << proc_ms
                << " ms)";
      for (int i = 0; i < drawn_count; ++i) {
        const float tip_wz_cm = hands[i].world_landmarks[8].z * 100.0f;
        std::cout << " [id=" << hands[i].track_id << " "
                  << ht_handedness_name(hands[i].handedness)
                  << " p=" << std::setprecision(2) << hands[i].presence
                  << " wrist=(" << hands[i].landmarks[0].x << ","
                  << hands[i].landmarks[0].y << ")"
                  << " tip_z=" << std::setprecision(3) << hands[i].landmark_z[8]
                  << " tip_wz=" << std::setprecision(1) << tip_wz_cm << "cm]";
      }
      std::cout << "\n";
    } else {
      DrawHandsOverlay(rgb.data(), frame_w, frame_h, hands.data(), drawn_count);
      window.Present(rgb.data());

      if (frame_end - last_title_tp >= std::chrono::milliseconds(200)) {
        std::ostringstream title;
        title << "hand-tracker | hands: " << hand_count;
        if (drawn_count > 0) {
          title << " [";
          for (int i = 0; i < drawn_count; ++i) {
            if (i > 0) title << ", ";
            const int pct =
                static_cast<int>(std::lround(hands[i].handedness_score * 100.0f));
            title << ht_handedness_name(hands[i].handedness) << " " << pct
                  << "%";
          }
          title << "]";
        }
        title << " | " << std::fixed << std::setprecision(1) << ema_fps
              << " fps (" << proc_ms << " ms)";
        if (drawn_count > 0) {
          title << " | tip z: " << (hands[0].world_landmarks[8].z * 100.0f)
                << "cm";
        }
        title << " | Esc/q to quit";
        window.SetTitle(title.str());
        last_title_tp = frame_end;
      }

      if (window.PollShouldQuit()) break;
      if (opts.fixture) {
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
      }
    }

    ++processed;
  }

  std::cout << "processed " << processed << " frames\n";
  return 0;
}
