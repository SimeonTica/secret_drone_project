# Laptop Simulation Setup

Created 2026-10-14. Goal: run the simulation plan (see `Simulation_and_Model_Plan.md`) fully on the laptop, with no cloud GPUs.

## Laptop (checked 2026-10-14)
- Windows 11, AMD Ryzen 7 5800H (16 threads), 16 GB RAM
- NVIDIA RTX 3050 Ti Laptop GPU, 4 GB VRAM
- 512 GB SSD, only ~38 GB free
- Existing WSL2 distro: Ubuntu 26.04 (too new for ROS 2 Humble / PX4 scripts; leave it alone)

## What runs on the laptop

| Plan phase | On the laptop? |
|---|---|
| A: OpenVINS on EuRoC + evo | Yes. Mostly CPU work. |
| B/C: PX4 SITL + Gazebo, GPS cut, drift experiments | Yes. Recording can run headless. |
| D: simulated map-matching fixes | Yes. Scripting only. |
| E: real model in the loop | Yes, but over Gazebo terrain (orthophoto draped on DEM heightmap), not Isaac Sim. |
| Fine-tuning DINOv2-S / XFeat | Slow but possible: small batches, mixed precision, gradient checkpointing, overnight runs. |
| Isaac Sim / Unreal + Cesium | No. 4 GB VRAM is below the minimum. |

## Blockers to fix first
1. **Disk:** free ~80–100 GB (or use an external SSD for datasets and bags). ROS 2 + PX4 + Gazebo ≈ 15–20 GB; datasets and bags another 20–50 GB.
2. **OS version:** install a separate Ubuntu 22.04 WSL distro (matches JetPack 6 and ROS 2 Humble).
3. **RAM:** WSL gets ~7 GB by default; raise it (step 2).

## Setup: WSL2 + Ubuntu 22.04

Chosen over dual-boot because of the limited disk space. If Gazebo's 3D view is unusable under WSL, run headless and inspect results in RViz2 / Foxglove. Switch to dual-boot later only if WSL blocks progress.

1. **Install Ubuntu 22.04** (PowerShell):
   ```powershell
   wsl --install -d Ubuntu-22.04
   ```
2. **Give WSL more resources:** create `C:\Users\xoryt\.wslconfig`:
   ```ini
   [wsl2]
   memory=10GB
   processors=12
   swap=8GB
   ```
   Then `wsl --shutdown` and reopen Ubuntu.
3. **ROS 2 Humble:** official apt install of `ros-humble-desktop`, plus `sudo apt install python3-colcon-common-extensions`.
4. **PX4 + Gazebo Harmonic:**
   ```bash
   git clone https://github.com/PX4/PX4-Autopilot.git --recursive
   bash ./PX4-Autopilot/Tools/setup/ubuntu.sh      # also installs Gazebo Harmonic
   cd PX4-Autopilot && make px4_sitl gz_x500
   # if the 3D view crashes or is too slow:
   HEADLESS=1 make px4_sitl gz_x500
   ```
   Then the Micro XRCE-DDS Agent + `px4_msgs` (PX4 ↔ ROS 2 bridge). Install QGroundControl on Windows; it connects to the simulator over UDP.
5. **VIO + evaluation:** build OpenVINS in a ROS 2 workspace; `pip install evo`. Download only 2–3 EuRoC sequences (MH_01, MH_03, V1_01) to save space.

## Order of work
1. Phase A first (OpenVINS on EuRoC + evo). It doesn't need Gazebo, so it proves the VIO pipeline works independently.
2. In parallel, partner sets up PX4 + Gazebo + ROS 2 bridge.
3. Then Phases B → C → D → E as in `Simulation_and_Model_Plan.md`.

## Status
- [ ] Free disk space
- [ ] Ubuntu 22.04 WSL distro installed
- [ ] `.wslconfig` set
- [ ] ROS 2 Humble
- [ ] PX4 + Gazebo running (`make px4_sitl gz_x500`)
- [ ] OpenVINS + evo
- [ ] EuRoC sequences downloaded
