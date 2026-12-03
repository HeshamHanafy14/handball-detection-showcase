# Handball Video Analytics: Player, Goalkeeper, Referee and Ball Detection

Master's research project at Ain Shams University on computer vision for handball video.
Work in progress. A paper is in preparation, so this repository shows the idea and some results, not the full pipeline.

## What it does
A YOLO-based detector for handball match video with four classes: **player, goalkeeper, referee, ball**.
Detections feed a tracker that gives each person an ID number, and the two teams are shown in different colours.

![demo](images/demo_system.gif)

*A short clip from one of my own matches (a development clip). I play handball professionally, so I know which mistakes matter on the court.*

## Key finding: the ball failed because of the labels, not the model
The first model detected people well (mAP50 about 0.90) but almost never found the ball (F1 = 0.00).
Instead of changing the architecture, I audited the training data and found many frames where a visible ball had **no label**. The model was being taught that those balls are background.

What I did:
1. Audited the data and found near-duplicate frames leaking between the train and validation splits, so I rebuilt a **leak-free, group-based split**.
2. **Manually re-labelled the missing balls**, keeping the original files untouched.
3. Retrained with **identical settings and code**. The corrected labels are the only difference.

Ball F1 rose from 0.00 to 0.26 on a held-out test set, which I evaluated once, after fixing the final model.

| Baseline (original labels): ball missed | Final (corrected labels): ball found |
|---|---|
| ![baseline](images/baseline_ball_missed.jpg) | ![final](images/final_ball_found.jpg) |

## Earlier version: first tracking tests
These clips are from my own matches and show the **first version** of the project, before later improvements. They are kept to show the progress. In these early tests the ball is found in some frames but not all, and the IDs are not yet stable.

| Handheld camera, fast panning | Wide view with many players |
|---|---|
| ![demo 2](images/demo_2.gif) | ![demo 4](images/demo_4.gif) |

![earlier demo](images/demo.gif)

## Results of the first version (held-out test set, evaluated once)
Values are mAP50 / F1. YOLO11s, input size 1280. Later versions of the project are not reported here.

| Class | Before label correction | After label correction |
|---|---|---|
| Player | 0.90 / 0.82 | 0.90 / 0.84 |
| Goalkeeper | 0.87 / 0.86 | **0.92 / 0.89** |
| Referee | **0.78 / 0.78** | 0.62 / 0.62 |
| Ball | 0.08 / 0.00 | **0.22 / 0.26** |

## Limitations (reported honestly)
- **The ball is the hardest part.** It is tiny, fast and often blurred, especially with a handheld camera, so it is still missed in many frames.
- **Referees are sometimes mixed up with other people.** Players, goalkeepers, coaches or spectators can be labelled as referee, and the reverse. On the test set of the first version, the referee score dropped from 0.78 to 0.62 after the label correction.
- **Player IDs can change** after players overlap or the camera cuts.
- Single training run per model. No confidence intervals yet.

## What I am working on
Better ball detection, more stable player IDs, and fewer referee and goalkeeper mix-ups.

## What this project shows
- Checking data quality before changing the model.
- Building a fair test: a split without leaks, and a test set used once.
- Training, evaluating and reporting results honestly, including the weak parts.
- Turning a detector into a working video system on real match footage.

## Code in this repository
| File | Purpose |
|---|---|
| `tools/draw_predictions.py` | Draw clean predictions on a single image (used for the figures above) |
| `src/infer_video.py` | Run detection and ByteTrack on a video and export an annotated video plus CSV logs |
| `tools/make_demo_gif.py` | Run detection and tracking on a video segment and save a GIF (used for the demo above) |
| `src/common.py` | Small shared helpers |

Trained weights, datasets and the full training and evaluation pipeline are intentionally **not** included.

```bash
pip install -r requirements.txt
python tools/draw_predictions.py --weights <your_weights.pt> --source frame.jpg --output out.jpg
```

## Author
Hesham Hanafy · [LinkedIn](https://www.linkedin.com/in/heshamhanafy14/)

## License
All rights reserved. See [LICENSE](LICENSE). This repository is for viewing and evaluation only.
