# Demo clips

The clips are cut from free Pexels videos and are stored on Hugging Face, not here:

```bash
huggingface-cli download usamaahmed123/LLM-controlled-drone --include "clips/*" --local-dir ..
```

| File | Pexels video |
|---|---|
| `forest_road.mp4` | [13947025](https://www.pexels.com/video/13947025/) |
| `traffic_street_portrait.mp4` (`traffic_street.mp4`) | [13560476](https://www.pexels.com/video/13560476/) |
| `traffic_intersection.mp4` | [6573936](https://www.pexels.com/video/6573936/) + [6573933](https://www.pexels.com/video/6573933/) |

The `.json` files are cached YOLOv8s detections for these clips.
