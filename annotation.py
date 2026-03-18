import json
import numpy as np
import cv2 # cv2(Open Source Computer Vision Library)
import os

def convert_json_to_masks(json_path, output_dir):
    # 저장할 폴더 만들기
    os.makedirs(output_dir, exist_ok=True)

    # 1. JSON(JavaScript Object Notation) 파일 읽기
    with open(json_path, 'r') as f:
        data = json.load(f)

    # 2. image_id를 키(Key)로, 이미지 정보를 값(Value)으로 하는 딕셔너리 생성
    images_info = {img['id']: img for img in data['images']}

    # 3. 이미지 정보별로 빈 캔버스를 만들고 좌표를 따라 색칠하기
    for img_id, img_info in images_info.items():
        width = img_info['width']
        height = img_info['height']
        filename = img_info['file_name']

        # 0(배경)으로 채워진 빈 흑백 캔버스 생성
        mask = np.zeros((height, width), dtype=np.uint8)

        # 현재 이미지(img_id)에 해당하는 모든 정답(annotation) 찾기
        anns = [a for a in data['annotations'] if a['image_id'] == img_id]
        
        for ann in anns:
            # 다각형(Polygon) 좌표 가져오기
            for seg in ann['segmentation']:
                # [x1, y1, x2, y2...] 리스트를 (N, 2) 형태의 NumPy 배열로 묶기
                pts = np.array(seg, np.int32).reshape((-1, 2))
                
                # cv2(Open Source Computer Vision Library)를 이용해 캔버스에 다각형 안쪽을 255(흰색)로 칠하기
                cv2.fillPoly(mask, [pts], color=(255,))

        # 완성된 마스크를 png 파일로 저장 (원본 이미지와 이름 동일)
        save_path = os.path.join(output_dir, filename)
        cv2.imwrite(save_path, mask)
        print(f"Saved: {save_path}")

# --- 실제 실행 부분 ---
# 실제 ARCADE 데이터셋의 경로에 맞게 수정해 주세요.
json_annotation_path = "./data/ARCADE/stenosis/val/annotations/val.json" 
mask_output_folder = "./data/ARCADE/stenosis/val/masks/" # 마스크가 저장될 새 폴더

convert_json_to_masks(json_annotation_path, mask_output_folder)