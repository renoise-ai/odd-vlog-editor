"""主体识别的跨平台版本（Linux用；Mac 上默认用 vision/odd_vision.swift）。

用法：python3 detect_py.py <输出目录> <图片1> [图片2 ...]
输出格式和 odd_vision 完全一样：<输出目录>/<图片名>.json + <图片名>_inst<N>.png。
- 物体检测：mediapipe EfficientDet-Lite0（COCO 80 类：人、猫狗、车、杯子、瓶子……）
- 人脸：mediapipe BlazeFace
- 主体蒙版：rembg 抠出前景，再按每个检测框切成单个主体的蒙版
模型文件首次运行时自动下载到 ~/.cache/odd-vlog/。
"""
import json, os, sys, urllib.request
import numpy as np
from PIL import Image

CACHE = os.path.expanduser('~/.cache/odd-vlog')
MODELS = {
    'det': ('https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/latest/efficientdet_lite0.tflite',
            'efficientdet_lite0.tflite'),
    'face': ('https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite',
             'blaze_face_short_range.tflite'),
}
ANIMALS = {'cat', 'dog', 'bird', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'teddy bear'}
VEHICLES = {'car', 'bus', 'truck', 'train', 'motorcycle', 'bicycle', 'boat', 'airplane'}
# 换成和 macOS Vision 场景标签同一套说法，下游 decorate.py 不用区分来源
LABEL_ALIAS = {'car': 'vehicle', 'bus': 'bus', 'truck': 'vehicle', 'train': 'train', 'motorcycle': 'motorcycle', 'bicycle': 'bicycle',
               'cup': 'cup', 'wine glass': 'cup', 'bottle': 'bottle', 'bowl': 'bowl', 'person': 'people', 'cat': 'cat', 'dog': 'dog',
               'teddy bear': 'toy', 'cake': 'food', 'donut': 'food', 'pizza': 'food', 'sandwich': 'food', 'banana': 'food',
               'apple': 'food', 'orange': 'food', 'book': 'book', 'potted plant': 'plant', 'umbrella': 'umbrella'}


def model(key):
    url, name = MODELS[key]
    p = os.path.join(CACHE, name)
    if not os.path.exists(p):
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(url, p)
    return p


def main(out_dir, paths):
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision as mpv
    os.makedirs(out_dir, exist_ok=True)
    det = mpv.ObjectDetector.create_from_options(mpv.ObjectDetectorOptions(
        base_options=mpt.BaseOptions(model_asset_path=model('det')), score_threshold=0.3, max_results=8))
    face = mpv.FaceDetector.create_from_options(mpv.FaceDetectorOptions(base_options=mpt.BaseOptions(model_asset_path=model('face'))))
    try:
        from rembg import new_session, remove
        seg = new_session('u2netp')
    except Exception:
        seg = None
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        im = Image.open(path).convert('RGB'); W, H = im.size
        mimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(im))
        res = dict(image=path, faces=[], humans=[], animals=[], salient=[], text=[], labels=[], instances=[])
        boxes = []
        for d in det.detect(mimg).detections:
            c = d.categories[0]; b = d.bounding_box
            bb = [b.origin_x / W, b.origin_y / H, b.width / W, b.height / H]
            lab = c.category_name
            item = dict(bbox=bb, conf=float(c.score))
            if lab == 'person': res['humans'].append(item)
            elif lab in ANIMALS: res['animals'].append(dict(item, label=lab.title()))
            else: res['salient'].append(item)
            res['labels'].append(dict(id=LABEL_ALIAS.get(lab, lab), conf=float(c.score)))
            boxes.append((lab, bb))
        for d in face.detect(mimg).detections:
            b = d.bounding_box
            res['faces'].append(dict(bbox=[b.origin_x / W, b.origin_y / H, b.width / W, b.height / H], conf=float(d.categories[0].score)))
        if not boxes: res['labels'].append(dict(id='scenery', conf=0.5))
        if seg is not None:
            fg = np.array(remove(im, session=seg, only_mask=True).convert('L').resize((W, H))) > 127
            k = 1
            for lab, (x, y, w, h) in boxes or [('salient', [0, 0, 1, 1])]:
                m = np.zeros_like(fg)
                x0, y0, x1, y1 = int(x * W), int(y * H), int((x + w) * W), int((y + h) * H)
                m[y0:y1, x0:x1] = fg[y0:y1, x0:x1]
                if m.mean() < 0.005: continue
                p = os.path.join(out_dir, f'{name}_inst{k}.png')
                Image.fromarray((m * 255).astype(np.uint8)).save(p)
                res['instances'].append(dict(index=k, mask=p)); k += 1
        json.dump(res, open(os.path.join(out_dir, f'{name}.json'), 'w'), ensure_ascii=False, indent=1)
        print(f"{name}: faces={len(res['faces'])} humans={len(res['humans'])} animals={len(res['animals'])} instances={len(res['instances'])}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
