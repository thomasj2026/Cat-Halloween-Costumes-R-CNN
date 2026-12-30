# Cat Halloween Costumes: Mask R-CNN

Can an off-the-shelf object detector still recognize a cat when it is wearing a Halloween costume? This project runs a pretrained Mask R-CNN on eight images of the same scene: a cat with no costume, a black cat, and the cat dressed as a black cat, bunny, dog, reindeer, shark and witch.

Built for MAE 5810 (Robot Perception) at Cornell University.

![Detections at a 0.50 confidence threshold](figures/fig1_all_CL50.png)

## What was done

- Ran Mask R-CNN (Inception V2 backbone, pretrained on COCO, no fine-tuning) on the CPU with OpenCV's DNN module.
- Drew the box, mask, label and score for every detection.
- Swept the confidence threshold from 0.90 down to 0.05 to see which detections appear or disappear.
- Compared the scores of the competing classes: cat, teddy bear, dog and sheep.

## Results

Detections at a confidence threshold of 0.50:

| Image | Detections |
|---|---|
| No costume | cat 1.00, cat 0.89, cat 0.88 |
| Black cat | cat 1.00 |
| Black-cat costume | cat 1.00 |
| Bunny | cat 0.88, teddy bear 0.61 |
| Dog | teddy bear 0.99 |
| Reindeer | teddy bear 0.94, cat 0.86 |
| Shark | cat 0.85, sheep 0.70 |
| Witch | cat 0.97, cat 0.92, cat 0.89, cat 0.79 |

- **The cat was found in 7 of 8 images.** The dog costume hid it: its best cat score was only 0.32.
- **Plush costumes look like toys.** "Teddy bear" was the top label for the dog and reindeer costumes.
- **One cat can be counted several times.** The no-costume and witch images each produced overlapping cat detections.
- **The threshold is a trade-off.** At 0.90 the bunny and shark images have no detections; at 0.10 and below, background labels such as couch, chair and bed appear.

## Run it yourself

Requires Python 3.12 or newer. The commands below are for Linux, macOS or WSL.

```bash
git clone https://github.com/thomasj2026/Cat-Halloween-Costumes-R-CNN.git
cd Cat-Halloween-Costumes-R-CNN

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the pretrained weights (170 MB, not stored in this repo):

```bash
curl -LO http://download.tensorflow.org/models/object_detection/mask_rcnn_inception_v2_coco_2018_01_28.tar.gz
tar -xzf mask_rcnn_inception_v2_coco_2018_01_28.tar.gz
cp mask_rcnn_inception_v2_coco_2018_01_28/frozen_inference_graph.pb model/
```

Run the detector at the default 0.50 threshold:

```bash
python mask_rcnn_cat.py
```

Or reproduce the full threshold sweep and the figures:

```bash
python mask_rcnn_cat.py --pbtxt lowcl.pbtxt --cl 0.9 0.7 0.5 0.3 0.1 0.05
python make_figures.py
```

Annotated images and `detections.json` are written to `results/`, and plots to `figures/`. `make_figures.py` needs the full sweep to have been run first. To try your own photos, put `.JPG` files (uppercase extension) in a folder and pass `--images your_folder --out your_results`.
