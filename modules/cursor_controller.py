"""
Cursor Controller
=================
Translates normalized gaze (x, y) ∈ [0,1] → screen pixel movements.
Handles:
  - Smooth cursor movement
  - Left click / double click
  - Edge scrolling
  - Click debouncing
"""

import time
import pyautogui
import numpy as np


# Safety: pyautogui will raise exception if cursor hits screen corner
pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0   # Remove built-in delay (we handle timing ourselves)

# Edge scroll zones: if gaze is within this fraction of screen edge → scroll
EDGE_ZONE       = 0.05
SCROLL_AMOUNT   = 3
SCROLL_INTERVAL = 0.12   # seconds between scroll ticks


class CursorController:
    def __init__(self, sensitivity=1.0):
        self.sensitivity = sensitivity

        # Get screen resolution
        self.screen_w, self.screen_h = pyautogui.size()

        # Dead zone: ignore tiny movements to reduce jitter
        self.dead_zone = 0.004   # normalized units (~4px on 1080p)

        # Previous cursor position (normalized)
        self._prev_gaze = None

        # Timing
        self._last_click_time  = 0
        self._click_debounce   = 0.4   # min seconds between clicks
        self._last_scroll_time = 0

        print(f"  Screen: {self.screen_w}x{self.screen_h}")

    def move(self, gaze_norm):
        """
        Move cursor to screen position corresponding to normalized gaze.
        gaze_norm: np.array([x, y]) in [0, 1]
        """
        if gaze_norm is None:
            return

        # Apply dead zone
        if self._prev_gaze is not None:
            diff = np.abs(gaze_norm - self._prev_gaze)
            if diff[0] < self.dead_zone and diff[1] < self.dead_zone:
                return

        # Map to screen pixels
        sx = int(gaze_norm[0] * self.screen_w  * self.sensitivity)
        sy = int(gaze_norm[1] * self.screen_h  * self.sensitivity)

        # Clamp
        sx = max(0, min(sx, self.screen_w  - 1))
        sy = max(0, min(sy, self.screen_h - 1))

        # Move (no duration = instant, smoother than tweening for gaze)
        pyautogui.moveTo(sx, sy)
        self._prev_gaze = gaze_norm.copy()

    def click(self):
        """Single left click with debounce."""
        now = time.time()
        if now - self._last_click_time < self._click_debounce:
            return
        self._last_click_time = now
        pyautogui.click()

    def double_click(self):
        """Double click with debounce."""
        now = time.time()
        if now - self._last_click_time < self._click_debounce:
            return
        self._last_click_time = now
        pyautogui.doubleClick()

    def right_click(self):
        """Right click."""
        pyautogui.rightClick()

    def handle_edge_scroll(self, gaze_norm):
        """
        Scroll when gaze reaches screen edges.
        Top edge → scroll up, Bottom → down, Left → scroll left, Right → right.
        """
        now = time.time()
        if now - self._last_scroll_time < SCROLL_INTERVAL:
            return

        x, y = gaze_norm

        scrolled = False
        if y < EDGE_ZONE:
            pyautogui.scroll(SCROLL_AMOUNT)
            scrolled = True
        elif y > (1 - EDGE_ZONE):
            pyautogui.scroll(-SCROLL_AMOUNT)
            scrolled = True

        if x < EDGE_ZONE:
            pyautogui.hscroll(-SCROLL_AMOUNT)
            scrolled = True
        elif x > (1 - EDGE_ZONE):
            pyautogui.hscroll(SCROLL_AMOUNT)
            scrolled = True

        if scrolled:
            self._last_scroll_time = now

    def press_key(self, key):
        """Simulate a key press."""
        pyautogui.press(key)

    def type_text(self, text):
        """Type a string."""
        pyautogui.typewrite(text, interval=0.05)
