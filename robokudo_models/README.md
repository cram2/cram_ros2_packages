# robokudo_models

Models trained for RoboKudo's annotators, kept out of the CRAM repository because of their size.

| Model | What it does | Kind |
|---|---|---|
| `weights/garment_keypoints_2fold` | Finds 22 keypoints of a spread out or two-fold folded garment | ViTPose |
| `weights/cloth_fold.pt` | Finds folds in an image of a cloth coloured by height | YOLO11 |

`cloth_fold.pt` was trained with Ultralytics and is marked as AGPL-3.0 by it.

## Install

The weights (1.7 GB) are stored with [Git LFS](https://git-lfs.com). Cloning or pulling this repository does not download
them, so fetch them once in the `src` folder of your ROS workspace:

```bash
sudo apt install git-lfs
git lfs install
git -C cram_ros2_packages lfs pull --include="robokudo_models/weights" --exclude=""
cd .. && colcon build --symlink-install --packages-select robokudo_models
```

`--symlink-install` keeps the build from copying the weights.

## Use a model

RoboKudo finds a model by the package and the path within it:

```python
FileLoader.get_path_to_file_in_ros_package(
    ros_package_name="robokudo_models",
    relative_path="weights/garment_keypoints_2fold",
)
```

For the `YoloAnnotator`, set `ros_package_name` to `robokudo_models`, `weights_path` to `weights/<model>.pt` and
`class_names_path` to `data/json/id2name_<model>.json`.

## Add a model

- YOLO: `weights/<model>.pt`, with its class names in `data/json/id2name_<model>.json`.
- Transformers: a folder `weights/<model>/` with `config.json` and `model.safetensors`.

Both are installed without changing `CMakeLists.txt`. Add a row to the table above.

GitHub does not accept Git LFS files in a public fork. Open the pull request without the weights, and a maintainer adds them
to this repository.
