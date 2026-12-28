# Bird Watch — Home Assistant App

Visual bird detection, species classification, nest zone monitoring, and BirdNET-Go audio-visual fusion for Home Assistant.

## Architecture

- **Home Assistant App (`bird_watch/`)**:
  - Ingress Web UI (`:8099`) for live nest ROI/exclusion zone editing, sighting gallery (full frame, native-resolution crop, short visit clip, top-3 visual predictions, audio confirmation badge, 1-click relabeling), species stats, and Birdsong/CSV export.
  - Worker API (`:8767`) serving config, zones, local species checklist, self-updating worker package tarball, and 1-line systemd installer (`/install.sh`).
  - Home Assistant MQTT Discovery publishing bird/nest occupancy `binary_sensor`s, last species/confidence/audio-confirmed/daily-count `sensor`s, and latest bird crop snapshot.
  - Live BirdNET-Go integration (HTTP species sync + MQTT real-time audio events) for two-way audio-visual fusion.
- **Opportunistic GPU Worker (`bird_watch/worker_pkg/`)**:
  - Connects to `go2rtc` RTSP restream via `ffmpeg` (`-skip_frame nokey` + stderr corrupt-frame filtering) plus a rolling H.264 clip ring buffer.
  - **Stage 1 (YOLO)**: Runs on native-resolution nest ROI crops + masked full frame with a fast motion/change gate.
  - **Stage 2 (BioCLIP-2)**: Classifies padded native-resolution bird crops constrained to your regional + BirdNET-Go species list using multi-frame visit voting.
  - Uses `/run/arbiter/arbiter.sock` for opportunistic GPU leasing when present, releasing immediately on demand and falling back to CPU seamlessly.

## Installation

1. In Home Assistant, go to **Settings → Apps → App Store → Repositories** and add `https://github.com/onetxpanda/ha-bird-watch`.
2. Install **Bird Watch**, configure `stream_name`, `go2rtc_url`, `restream_url`, and `birdnet_url`, and start the app.
3. Open the **Bird Watch** Ingress UI → **Worker** tab to copy the 1-line installer onto your GPU host.
