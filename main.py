"""Live view of what the DAC camera sees. Press q or Esc (or close the window) to quit."""
import time

import cv2

from auxiliaries.camera import Camera

WINDOW = "DAC camera"
SCALE = 2   # 320 x 240 is small on screen; show it at twice the size


def main() -> None:
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    frames, windowStart, fps = 0, time.monotonic(), 0.0
    try:
        with Camera() as cam:
            while True:
                img = cam.getFrame()

                frames += 1
                now = time.monotonic()
                if now - windowStart >= 1.0:
                    fps = frames / (now - windowStart)
                    frames, windowStart = 0, now

                view = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                view = cv2.resize(view, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
                cv2.putText(view, f"{fps:.1f} fps", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow(WINDOW, view)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()