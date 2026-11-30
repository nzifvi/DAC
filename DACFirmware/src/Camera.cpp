#include "Camera.h"

#include <cstdio>
#include "esp_heap_caps.h"
#include "esp_log.h"

#define CAMERA_ESP32S3_EYE_MODULE
#include "cameraPins.h"

static const char *TAG = "camera";
static constexpr int kXclkHz = 20000000;

static bool psramPresent() { return heap_caps_get_total_size(MALLOC_CAP_SPIRAM) > 0; }

Camera::~Camera() { end(); }

esp_err_t Camera::begin(pixformat_t format, framesize_t frameSize) {
    end();

    camera_config_t cc = {};
    cc.pin_pwdn     = PWDN_GPIO_NUM;
    cc.pin_reset    = RESET_GPIO_NUM;
    cc.pin_xclk     = XCLK_GPIO_NUM;
    cc.pin_sccb_sda = SIOD_GPIO_NUM;
    cc.pin_sccb_scl = SIOC_GPIO_NUM;
    cc.pin_d0       = Y2_GPIO_NUM;
    cc.pin_d1       = Y3_GPIO_NUM;
    cc.pin_d2       = Y4_GPIO_NUM;
    cc.pin_d3       = Y5_GPIO_NUM;
    cc.pin_d4       = Y6_GPIO_NUM;
    cc.pin_d5       = Y7_GPIO_NUM;
    cc.pin_d6       = Y8_GPIO_NUM;
    cc.pin_d7       = Y9_GPIO_NUM;
    cc.pin_vsync    = VSYNC_GPIO_NUM;
    cc.pin_href     = HREF_GPIO_NUM;
    cc.pin_pclk     = PCLK_GPIO_NUM;
    cc.xclk_freq_hz = kXclkHz;
    cc.ledc_timer   = LEDC_TIMER_0;
    cc.ledc_channel = LEDC_CHANNEL_0;
    cc.pixel_format = format;
    cc.frame_size   = frameSize;
    cc.jpeg_quality = 12;
    if (psramPresent()) {
        cc.fb_location = CAMERA_FB_IN_PSRAM;
        cc.fb_count    = 2;
        cc.grab_mode   = CAMERA_GRAB_LATEST;
    } else {
        cc.fb_location = CAMERA_FB_IN_DRAM;
        cc.fb_count    = 1;
        cc.grab_mode   = CAMERA_GRAB_WHEN_EMPTY;
    }

    const esp_err_t err = esp_camera_init(&cc);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "init failed: %s", esp_err_to_name(err));
        return err;
    }
    format_ = format;
    frameSize_ = frameSize;
    running_ = true;
    return ESP_OK;
}

void Camera::end() {
    if (running_) {
        esp_camera_deinit();
        running_ = false;
    }
}

Frame Camera::capture() {
    return running_ ? Frame(esp_camera_fb_get()) : Frame();
}

uint16_t Camera::width() const { return resolution[frameSize_].width; }
uint16_t Camera::height() const { return resolution[frameSize_].height; }

const char *Camera::sensorName() const {
    sensor_t *s = running_ ? esp_camera_sensor_get() : nullptr;
    if (!s) return "none";
    camera_sensor_info_t *info = esp_camera_sensor_get_info(&s->id);
    return info ? info->name : "unknown";
}

uint16_t Camera::sensorPid() const {
    sensor_t *s = running_ ? esp_camera_sensor_get() : nullptr;
    return s ? s->id.PID : 0;
}

int Camera::describe(char *buf, size_t len) const {
    return snprintf(buf, len, "camera=%d sensor=%s pid=0x%04x format=%s width=%u height=%u psram=%d",
                    (int)running_, sensorName(), (unsigned)sensorPid(), formatName(format_),
                    (unsigned)width(), (unsigned)height(), (int)psramPresent());
}

const char *Camera::formatName(pixformat_t format) {
    switch (format) {
        case PIXFORMAT_GRAYSCALE: return "gray";
        case PIXFORMAT_JPEG:      return "jpeg";
        case PIXFORMAT_RGB565:    return "rgb565";
        default:                  return "other";
    }
}
