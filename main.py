import os
import argparse
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH='blaze_face_short_range.tflite'
MODEL_URL='https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite'

#download model if we don't have it yet
if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def process_img(img, face_detection, timestamp_ms=0, video_mode=False):
    H, W, _=img.shape
    img_rgb=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image=mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    if video_mode:
        out=face_detection.detect_for_video(mp_image, timestamp_ms)
    else:
        out=face_detection.detect(mp_image)

    #print(out.detections)
    if out.detections is not None:
        for detection in out.detections:
            bbox=detection.bounding_box

            #Tasks API already gives pixel coords, no need to multiply by W/H
            x1, y1, w, h=bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

            #img =cv2.rectangle(img, (x1, y1), (x1+w, y1+h), (0, 255, 0), 10)

            #blur faces
            img[y1:y1+h, x1:x1+w, :] =cv2.blur(img[y1:y1+h, x1:x1+w, :], (30,30))
    return img

args=argparse.ArgumentParser()
args.add_argument("--mode", default='webcam')
args.add_argument("--filePath", default=None)
args=args.parse_args()


output_dir='./output'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

#read image



#detect faces
base_options=python.BaseOptions(model_asset_path=MODEL_PATH)

if args.mode in ["image"]:
    options=vision.FaceDetectorOptions(base_options=base_options, running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.5)
    with vision.FaceDetector.create_from_options(options) as face_detection:
        img=cv2.imread(args.filePath)

        
        img=process_img(img, face_detection)
        
        
        #save image
        cv2.imwrite(os.path.join(output_dir, 'output.png'), img)
elif args.mode in ['video']:
    options=vision.FaceDetectorOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO, min_detection_confidence=0.5)
    with vision.FaceDetector.create_from_options(options) as face_detection:
        cap=cv2.VideoCapture(args.filePath)
        ret, frame=cap.read()

        output_video=cv2.VideoWriter(os.path.join(output_dir, 'output.mp4'), cv2.VideoWriter_fourcc(*'MP4V'), 25, (frame.shape[1], frame.shape[0]))
        
        ts=0
        while ret:
            frame=process_img(frame, face_detection, timestamp_ms=ts, video_mode=True)
            output_video.write(frame)
            ts+=40
            ret, frame=cap.read()
            
        cap.release()
        output_video.release()
elif args.mode in ['webcam']:
    options=vision.FaceDetectorOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO, min_detection_confidence=0.5)
    with vision.FaceDetector.create_from_options(options) as face_detection:
        cap=cv2.VideoCapture(0)
        ret, frame=cap.read()

        ts=0
        while ret:
            frame=process_img(frame, face_detection, timestamp_ms=ts, video_mode=True)
            cv2.imshow('frame', frame)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
            ts+=40
            ret, frame=cap.read()
            
        cap.release()
        cv2.destroyAllWindows()