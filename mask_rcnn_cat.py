import argparse, json, os, glob
import cv2
import numpy as np

# COCO labels used by the TF Object Detection API (90 ids, 80 in use; gaps are unused ids).
# Index i in this list == network class id i (0-based, background excluded).
COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "N/A", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A", "backpack",
    "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A", "N/A",
    "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "N/A", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# one distinct colour per detection (BGR), so overlapping instances of the same class can be told apart
PALETTE = [(230, 159, 0), (0, 114, 230), (115, 158, 0), (0, 200, 240), (167, 121, 204),
           (0, 94, 213), (233, 180, 86), (66, 66, 230), (200, 200, 60), (160, 90, 160)]


def load_net(model_dir, pbtxt_name="mask_rcnn_inception_v2_coco_2018_01_28.pbtxt"):
    pb = os.path.join(model_dir, "frozen_inference_graph.pb")
    pbtxt = os.path.join(model_dir, pbtxt_name)
    net = cv2.dnn.readNetFromTensorflow(pb, pbtxt)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def run_net(net, img):
    """Forward pass. Returns raw boxes [1,1,N,7] and masks [N,90,15,15]."""
    blob = cv2.dnn.blobFromImage(img, size=(800, 800), swapRB=True, crop=False)  # 800x800 as in OpenCV models.yml
    net.setInput(blob)
    boxes, masks = net.forward(["detection_out_final", "detection_masks"])
    return boxes, masks


def parse(boxes, masks, img_shape, cl, mask_thr=0.3):
    H, W = img_shape[:2]
    dets = []
    for i in range(boxes.shape[2]):
        cls_id = int(boxes[0, 0, i, 1])
        score = float(boxes[0, 0, i, 2])
        if score < cl:
            continue
        x1, y1, x2, y2 = (boxes[0, 0, i, 3:7] * np.array([W, H, W, H])).astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        m = cv2.resize(masks[i, cls_id], (x2 - x1 + 1, y2 - y1 + 1))
        dets.append(dict(label=COCO_LABELS[cls_id], class_id=cls_id, score=score,
                         box=[int(x1), int(y1), int(x2), int(y2)], mask=(m > mask_thr)))
    return dets


def draw(img, dets, cl, title=None):
    out = img.copy()
    H, W = img.shape[:2]
    t = max(2, int(round(min(H, W) / 300)))
    fs = min(H, W) / 900
    for k, d in enumerate(dets):
        x1, y1, x2, y2 = d["box"]
        c = PALETTE[k % len(PALETTE)]
        roi = out[y1:y2 + 1, x1:x2 + 1]
        roi[d["mask"]] = (0.55 * np.array(c) + 0.45 * roi[d["mask"]]).astype(np.uint8)
        cnts, _ = cv2.findContours(d["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(roi, cnts, -1, c, t)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, t)
        txt = f"{d['label']}: {d['score']:.2f}"
        (tw, th), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        ty = max(y1, th + bl + 4)
        cv2.rectangle(out, (x1, ty - th - bl - 4), (x1 + tw + 6, ty), c, -1)
        cv2.putText(out, txt, (x1 + 3, ty - bl - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), t)
    banner = title or f"CL = {cl:.2f}  |  {len(dets)} detection(s)"
    (tw, th), bl = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, t)
    cv2.rectangle(out, (0, H - th - bl - 14), (tw + 16, H), (0, 0, 0), -1)
    cv2.putText(out, banner, (8, H - bl - 7), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, (255, 255, 255), t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="images")
    ap.add_argument("--model", default="model")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cl", type=float, nargs="+", default=[0.5])
    ap.add_argument("--pbtxt", default="mask_rcnn_inception_v2_coco_2018_01_28.pbtxt",
                    help="use lowcl.pbtxt (internal threshold 0.01) to explore CL < 0.3")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    net = load_net(args.model, args.pbtxt)
    report = {}
    for path in sorted(glob.glob(os.path.join(args.images, "*.JPG"))):
        name = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path)
        boxes, masks = run_net(net, img)
        # every candidate the network returned (above the graph's internal threshold)
        report[name] = {"raw": [dict(label=COCO_LABELS[int(boxes[0, 0, i, 1])],
                                     score=round(float(boxes[0, 0, i, 2]), 4))
                                for i in range(boxes.shape[2])]}
        for cl in args.cl:
            dets = parse(boxes, masks, img.shape, cl)
            cv2.imwrite(os.path.join(args.out, f"{name}_CL{int(round(cl*100)):02d}.jpg"), draw(img, dets, cl))
            report[name][f"CL={cl}"] = [dict(label=d["label"], score=round(d["score"], 3), box=d["box"]) for d in dets]
            print(f"{name:20s} CL={cl:.2f}: " + (", ".join(f"{d['label']}({d['score']:.2f})" for d in dets) or "no detections"))
    with open(os.path.join(args.out, "detections.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
