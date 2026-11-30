/*
  DACFirmware - OV5640 frames to the laptop over the ESP32-S3's native USB (ESP-IDF).

  One USB port, no text console: everything on /dev/ttyACM0 is a framed packet.
  sdkconfig.defaults turns the console off so nothing else is ever written there:
    CONFIG_ESP_CONSOLE_NONE=y
    CONFIG_ESP_CONSOLE_SECONDARY_NONE=y
  ESP_LOG messages (the camera driver's included) reach the laptop as LOG packets.
  All camera detail lives in Camera.h / Camera.cpp; this file is transport and commands.

  Host -> device: ASCII lines ending in '\n'
    PING                 -> REPLY "OK PONG"
    INFO                 -> REPLY "OK key=value ..."
    CAP                  -> one IMAGE packet (or REPLY "ERR ...")
    STREAM 1 | STREAM 0  -> start / stop continuous IMAGE packets
  The camera runs on fixed settings (greyscale 320 x 240, driver defaults), so there is
  no SET command.

  Device -> host: packets, little-endian, 32-byte header then payload
    offset size field
       0     4  magic   "CAMF"
       4     1  type    1 IMAGE, 2 REPLY (text), 3 LOG (text)
       5     1  format  0 JPEG, 1 GRAY8, 2 RGB565 (big-endian pixels), 254 other, 255 text
       6     2  width
       8     2  height
      10     2  reserved
      12     4  seq     IMAGE packet counter
      16     8  t_us    device clock in microseconds (frame capture time for IMAGE)
      24     4  length  payload bytes
      28     4  crc32   CRC-32 of the payload (same value as Python's zlib.crc32)
*/

#include <cctype>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "Camera.h"
#include "driver/usb_serial_jtag.h"
#include "esp_err.h"
#include "esp_log.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

static const char *TAG = "dac";

#define USB_TX_BUFFER (32 * 1024)  // ring buffer between this task and the USB interrupt
#define USB_RX_BUFFER 1024
#define USB_CHUNK     4096         // largest single write into the ring buffer
#define USB_STALL_MS  200          // drop a packet if the host reads nothing for this long

static Camera g_camera;
static bool g_streaming = false;

// =========================================================================== packets

enum : uint8_t { PKT_IMAGE = 1, PKT_REPLY = 2, PKT_LOG = 3 };
enum : uint8_t { FMT_JPEG = 0, FMT_GRAY = 1, FMT_RGB565 = 2, FMT_OTHER = 254, FMT_TEXT = 255 };

struct __attribute__((packed)) PacketHeader {
    char     magic[4];
    uint8_t  type;
    uint8_t  format;
    uint16_t width;
    uint16_t height;
    uint16_t reserved;
    uint32_t seq;
    uint64_t t_us;
    uint32_t length;
    uint32_t crc32;
};
static_assert(sizeof(PacketHeader) == 32, "PacketHeader must be 32 bytes");

static uint32_t g_seq = 0;

static uint8_t wire_format(pixformat_t f) {
    switch (f) {
        case PIXFORMAT_JPEG:      return FMT_JPEG;
        case PIXFORMAT_GRAYSCALE: return FMT_GRAY;
        case PIXFORMAT_RGB565:    return FMT_RGB565;
        default:                  return FMT_OTHER;
    }
}

// usb_serial_jtag_write_bytes() queues a whole chunk or nothing, so large payloads go
// in chunks no bigger than the ring buffer.
static bool usb_write_all(const uint8_t *data, size_t len) {
    while (len > 0) {
        const size_t chunk = len < USB_CHUNK ? len : USB_CHUNK;
        const int n = usb_serial_jtag_write_bytes(data, chunk, pdMS_TO_TICKS(USB_STALL_MS));
        if (n <= 0) return false;
        data += n;
        len -= (size_t)n;
    }
    return true;
}

static bool send_packet(uint8_t type, uint8_t format, uint16_t width, uint16_t height,
                        uint64_t t_us, const uint8_t *data, uint32_t len) {
    PacketHeader hd;
    memcpy(hd.magic, "CAMF", 4);
    hd.type = type;
    hd.format = format;
    hd.width = width;
    hd.height = height;
    hd.reserved = 0;
    hd.seq = (type == PKT_IMAGE) ? g_seq++ : 0;
    hd.t_us = t_us;
    hd.length = len;
    // ROM CRC-32: it inverts on entry and exit, so init 0 gives the standard (zlib) CRC-32.
    hd.crc32 = esp_rom_crc32_le(0, data, len);
    return usb_write_all(reinterpret_cast<const uint8_t *>(&hd), sizeof(hd)) && usb_write_all(data, len);
}

static void reply(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void reply(const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n >= (int)sizeof(buf)) n = sizeof(buf) - 1;
    send_packet(PKT_REPLY, FMT_TEXT, 0, 0, esp_timer_get_time(), reinterpret_cast<const uint8_t *>(buf), n);
}

static bool send_frame(const Frame &f) {
    return send_packet(PKT_IMAGE, wire_format(f.format()), f.width(), f.height(), f.timestampUs(),
                       f.data(), f.size());
}

// ======================================================================= log capture
// With the console off, ESP_LOG output would otherwise go nowhere. The hook queues each
// line without blocking (it may run in the camera driver's task); the main loop sends
// them as LOG packets between frames, so they can't land in the middle of one.

struct LogLine { char text[128]; };
static QueueHandle_t g_log_q = nullptr;

static int log_hook(const char *fmt, va_list args) {
    LogLine m;
    const int n = vsnprintf(m.text, sizeof(m.text), fmt, args);
    if (n > 0 && g_log_q) xQueueSend(g_log_q, &m, 0);  // drop the line if the queue is full
    return n;
}

static void forward_logs() {
    LogLine m;
    while (g_log_q && xQueueReceive(g_log_q, &m, 0) == pdTRUE) {
        size_t n = strnlen(m.text, sizeof(m.text));
        while (n && (m.text[n - 1] == '\n' || m.text[n - 1] == '\r')) --n;
        send_packet(PKT_LOG, FMT_TEXT, 0, 0, esp_timer_get_time(), reinterpret_cast<const uint8_t *>(m.text), n);
    }
}

// ========================================================================= commands

static void handle_line(char *line) {
    char *cmd = strtok(line, " \t\r");
    if (!cmd) return;
    for (char *p = cmd; *p; ++p) *p = (char)toupper((unsigned char)*p);

    if (!strcmp(cmd, "PING")) {
        reply("OK PONG");
    } else if (!strcmp(cmd, "INFO")) {
        char desc[400];
        g_camera.describe(desc, sizeof(desc));
        reply("OK %s streaming=%d", desc, (int)g_streaming);
    } else if (!strcmp(cmd, "CAP")) {
        if (!g_camera.running()) {
            reply("ERR camera not running");
            return;
        }
        Frame f = g_camera.capture();
        if (f) send_frame(f);
        else reply("ERR capture failed");
    } else if (!strcmp(cmd, "STREAM")) {
        char *arg = strtok(nullptr, " \t\r");
        g_streaming = arg && atoi(arg) != 0;
        reply("OK STREAM %d", (int)g_streaming);
    } else if (!strcmp(cmd, "SET")) {
        reply("ERR camera settings are fixed in this firmware");
    } else {
        reply("ERR unknown command '%s'", cmd);
    }
}

static char g_line[96];
static size_t g_line_len = 0;
static bool g_line_overflow = false;

static void poll_commands(TickType_t wait) {
    uint8_t rx[64];
    const int n = usb_serial_jtag_read_bytes(rx, sizeof(rx), wait);
    for (int i = 0; i < n; ++i) {
        const char ch = (char)rx[i];
        if (ch == '\n') {
            g_line[g_line_len] = '\0';
            if (g_line_overflow) reply("ERR line too long");
            else handle_line(g_line);
            g_line_len = 0;
            g_line_overflow = false;
        } else if (g_line_len < sizeof(g_line) - 1) {
            g_line[g_line_len++] = ch;
        } else {
            g_line_overflow = true;
        }
    }
}

// ======================================================================= main loop

extern "C" void app_main(void) {
    usb_serial_jtag_driver_config_t usb_cfg = {};
    usb_cfg.tx_buffer_size = USB_TX_BUFFER;
    usb_cfg.rx_buffer_size = USB_RX_BUFFER;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb_cfg));

    g_log_q = xQueueCreate(16, sizeof(LogLine));
    esp_log_set_vprintf(log_hook);

    if (g_camera.begin() == ESP_OK) {
        ESP_LOGI(TAG, "camera ready: %s, %ux%u %s", g_camera.sensorName(), (unsigned)g_camera.width(),
                 (unsigned)g_camera.height(), Camera::formatName(g_camera.format()));
    }

    while (true) {
        const bool streaming = g_streaming && g_camera.running();
        // Idle: wait up to one tick for command bytes, so the task blocks instead of spinning.
        // Streaming: don't wait here; capture() blocks until the next frame instead.
        poll_commands(streaming ? 0 : 1);
        forward_logs();
        if (streaming) {
            Frame f = g_camera.capture();
            if (f) send_frame(f);
            else vTaskDelay(1);
        }
    }
}