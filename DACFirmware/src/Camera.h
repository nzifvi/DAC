#pragma once

#include <cstddef>
#include <cstdint>
#include "esp_camera.h"
#include "esp_err.h"

class Frame {
public:
    Frame() = default;
    explicit Frame(camera_fb_t *fb) : fb_(fb) {}
    ~Frame() { release(); }

    Frame(const Frame &) = delete;
    Frame &operator=(const Frame &) = delete;
    Frame(Frame &&other) noexcept : fb_(other.fb_) { other.fb_ = nullptr; }
    Frame &operator=(Frame &&other) noexcept {
        if (this != &other) {
            release();
            fb_ = other.fb_;
            other.fb_ = nullptr;
        }
        return *this;
    }

    explicit operator bool() const { return fb_ != nullptr; }
    const uint8_t *data() const { return fb_->buf; }
    size_t size() const { return fb_->len; }
    uint16_t width() const { return (uint16_t)fb_->width; }
    uint16_t height() const { return (uint16_t)fb_->height; }
    pixformat_t format() const { return fb_->format; }
    uint64_t timestampUs() const {
        return (uint64_t)fb_->timestamp.tv_sec * 1000000ULL + (uint64_t)fb_->timestamp.tv_usec;
    }

private:
    void release() {
        if (fb_) {
            esp_camera_fb_return(fb_);
            fb_ = nullptr;
        }
    }
    camera_fb_t *fb_ = nullptr;
};

class Camera {
public:
    Camera() = default;
    ~Camera();
    Camera(const Camera &) = delete;
    Camera &operator=(const Camera &) = delete;

    esp_err_t begin(pixformat_t format = PIXFORMAT_GRAYSCALE, framesize_t frameSize = FRAMESIZE_QVGA);
    void end();
    bool running() const { return running_; }

    Frame capture();

    pixformat_t format() const { return format_; }
    uint16_t width() const;
    uint16_t height() const;
    const char *sensorName() const;
    uint16_t sensorPid() const;

    int describe(char *buf, size_t len) const;

    static const char *formatName(pixformat_t format);

private:
    pixformat_t format_ = PIXFORMAT_GRAYSCALE;
    framesize_t frameSize_ = FRAMESIZE_QVGA;
    bool running_ = false;
};
