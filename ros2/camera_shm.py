#!/usr/bin/env python3
"""
Camera process: reads DIGIT frames, writes them to shared memory.

Plain Python (no rclpy, no DDS). Writes BGR→RGB frames plus metadata
to a SharedMemory block named 'tactile_{serial}'.

Layout (header + dynamic payload):
  Offset   Size  Field        Type     Description
  ------   ----  -----        ----     -----------
      0      8   generation   uint64   Odd=writing, even=stable, 0=empty
      8      8   seq          uint64   Monotonic frame counter
     16      8   timestamp_ns uint64   time.time_ns() at capture
     24      4   height       uint32   Frame height
     28      4   width        uint32   Frame width
     32    H*W*3  data         uint8[]  BGR frame (height × width × 3)

Synchronization (lock-free, single writer / multiple readers):
  1. Publish an odd generation.
  2. Write metadata and data.
  3. Publish the next even generation.
Readers accept a copied frame only when generation is unchanged and even.
"""

import argparse
import math
import os
import signal
import sys
import time
from multiprocessing import shared_memory

import numpy as np

from digit_sdk.camera import Camera
from digit_sdk.shm_protocol import (
    CAMERA_HEADER_SIZE,
    open_shared_memory,
    write_camera_frame,
)
from digit_sdk.utils import load_config

SHM_HEADER = CAMERA_HEADER_SIZE
STARTUP_CONNECT_TIMEOUT_S = 30.0
STARTUP_CONNECT_RETRY_S = 0.5


def _parse_affinity(spec: str):
    """Parse affinity string like '0-3' or '0,2,4' into set of ints."""
    cores = set()
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            lo, hi = part.split('-', 1)
            cores.update(range(int(lo), int(hi) + 1))
        else:
            cores.add(int(part))
    return cores


def connect_with_retry(
    camera: Camera,
    *,
    verbose: bool,
    timeout_s: float = STARTUP_CONNECT_TIMEOUT_S,
) -> None:
    """Wait for a newly enumerated DIGIT UVC stream to become readable."""
    deadline = time.monotonic() + timeout_s
    attempts = 0
    while True:
        try:
            camera.connect(verbose=verbose)
            return
        except RuntimeError as error:
            camera.release()
            attempts += 1
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"camera startup failed after {attempts} attempts: {error}"
                ) from error
            print(
                f"Camera {camera.serial}: startup attempt {attempts} failed; retrying",
                flush=True,
            )
            time.sleep(STARTUP_CONNECT_RETRY_S)


def run(
    serial: str,
    sensors_root: str,
    verbose: bool = False,
    capture_fps: float = None,
    mock: bool = False,
):
    """Run the main capture loop; writes frames to shared memory."""
    shm_name = f"tactile_{serial}"

    if mock:
        config = load_config(serial=serial, sensors_root=sensors_root)
        dimensions = [
            config.get("raw_imgh"), config.get("raw_imgw"),
            config.get("imgh"), config.get("imgw"),
        ]
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            for value in dimensions
        ):
            raise ValueError(f"invalid mock camera dimensions in {serial} YAML")
        height, width = dimensions[:2]
        if dimensions[2] > dimensions[3]:
            height, width = width, height
        fps = float(
            config["framerate"] if capture_fps is None else capture_fps
        )
        camera = None
    else:
        # Create camera first — SHM size depends on resolution
        camera = Camera(
            serial=serial, sensors_root=sensors_root, framerate=capture_fps
        )
        connect_with_retry(camera, verbose=verbose)
        height, width = camera.raw_imgh, camera.raw_imgw
        fps = camera.framerate
    if not math.isfinite(float(fps)) or float(fps) <= 0:
        if camera is not None:
            camera.release()
        raise ValueError("capture FPS must be finite and positive")

    if mock:
        try:
            stale = open_shared_memory(shm_name)
        except FileNotFoundError:
            pass
        else:
            stale.close()
            raise RuntimeError(
                f"mock capture refuses existing shared memory '{shm_name}'"
            )
    else:
        # Real capture retains the existing stale-block recovery behavior.
        try:
            stale = shared_memory.SharedMemory(name=shm_name, create=False)
            stale.close()
            stale.unlink()
            if verbose:
                print(f"Unlinked stale shared memory '{shm_name}'")
        except FileNotFoundError:
            pass

    shm = shared_memory.SharedMemory(
        name=shm_name,
        create=True,
        size=SHM_HEADER + height * width * 3,
    )

    running = True

    def _cleanup(*_args):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)

    seq = 0
    generation = 0
    buf = shm.buf

    if verbose:
        if mock:
            print(f"Camera {serial}: synthetic source {width}x{height}", flush=True)
        else:
            print(f"Camera {serial}: device={camera.device} "
                  f"id={camera.dev_id}", flush=True)

    target_dt = 1.0 / fps

    try:
        if mock:
            yy, xx = np.indices((height, width))
            checker = ((xx // 16 + yy // 16) % 2) * 48
            base = (checker + (xx * 3 + yy * 5) % 160).astype(np.uint8)

        while running:
            t0 = time.monotonic()
            if mock:
                bgr = np.stack(
                    (base, np.roll(base, seq % width, axis=1), base), axis=-1
                )
            else:
                frame = camera.get_image()
                if frame is None:
                    # Recovery or corruption — wait a bit before retry
                    time.sleep(0.005)
                    continue
                # Store BGR directly (raw_bridge needs BGR, processing_engine expects BGR)
                bgr = frame
            # ROS headers require Unix-epoch time. Monotonic time is only suitable
            # for local interval measurement and must never be published as a stamp.
            ts_ns = time.time_ns()

            generation = write_camera_frame(
                buf,
                generation=generation,
                sequence=seq,
                timestamp_ns=ts_ns,
                image=bgr,
            )
            seq += 1

            # Pace at the configured capture rate.
            elapsed = time.monotonic() - t0
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)
    finally:
        # Clean up only the shared-memory block this process created.
        if camera is not None:
            camera.release()
        shm.close()
        shm.unlink()
    if verbose:
        print(f"Camera {serial}: shut down", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="DIGIT camera → shared memory writer")
    parser.add_argument('--serial', required=True, help='Sensor serial')
    parser.add_argument('--sensors-root', required=True,
                        help='Path to sensors config directory')
    parser.add_argument('--verbose', action='store_true',
                        help='Verbose output')
    parser.add_argument('--cpu-affinity', type=str, default='',
                        help='CPU core affinity (e.g. "0-3" or "0,2,4")')
    parser.add_argument('--capture-fps', type=float, default=None,
                        help='Override sensor YAML capture FPS (unset keeps YAML)')
    parser.add_argument('--mock', action='store_true',
                        help='Write synthetic frames without opening a camera')
    args = parser.parse_args()

    if args.cpu_affinity:
        cores = _parse_affinity(args.cpu_affinity)
        if cores:
            os.sched_setaffinity(0, cores)

    try:
        run(serial=args.serial, sensors_root=args.sensors_root,
            verbose=args.verbose, capture_fps=args.capture_fps, mock=args.mock)
    except KeyboardInterrupt:
        return
    except Exception as e:
        print(f"FATAL: {e}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
