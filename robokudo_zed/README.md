# robokudo_zed

Starts a [ZED](https://www.stereolabs.com/) stereo camera, tested with a ZED Mini and a ZED 2i, so that RoboKudo's `zed` camera preset can read it, and
runs RoboKudo's tabletop segmentation on it. The camera driver itself is Stereolabs' `zed_wrapper`.

## Install

1. Install the [ZED SDK](https://www.stereolabs.com/developers/release) 5.6 for your Ubuntu and CUDA version. It needs
   an NVIDIA GPU, and the driver does not build without it.

   If CUDA comes from Ubuntu's `nvidia-cuda-toolkit`, keep the installer from adding a second CUDA. It copies TensorRT,
   which the depth needs, to `/usr/local/cuda` regardless, so that folder has to exist first:

   ```bash
   sudo mkdir -p /usr/local/cuda/lib64 /usr/local/cuda/include
   echo /usr/local/cuda/lib64 | sudo tee /etc/ld.so.conf.d/zed-tensorrt.conf
   sh ZED_SDK_Ubuntu24_cuda12*.run -- skip_cuda skip_python
   ```
2. Add the driver to the `src` folder of your ROS workspace and install its dependencies:

   ```bash
   vcs import src < src/cram_ros2_packages/robokudo_zed/jazzy.repos
   rosdep install --from-paths src/zed-ros2-wrapper src/cram_ros2_packages/robokudo_zed --ignore-src -r -y
   ```

3. Build the driver and this package:

   ```bash
   colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release --packages-up-to zed_wrapper robokudo_zed
   ```

## Run

With the CRAM virtual environment active:

```bash
ros2 launch robokudo_zed stereo_tabletop.launch.py    # camera and RoboKudo
ros2 launch robokudo_zed zed.launch.py                # camera only
```

`camera_model:=zed2i` starts a ZED 2i instead of a ZED Mini (`zedm`).
`analysis_engine:=<name>` runs another RoboKudo analysis engine on the camera.

## Troubleshooting

`lsusb -d 2b03:` has to list two devices, a motion sensor and a camera, `2b03:f681` and `2b03:f682` for a ZED Mini. If the camera is
missing, use a USB 3 port, and turn the USB-C plug at the camera around: it only works one way.
