from PIL import Image
import os
from tqdm import tqdm
import random

data_path = r'/home/haoran/hd/hr_ai/data/train'

def process_train_images(data_path):
    for root, _, files in os.walk(data_path):
        print(f"Processing directory: {root}")
        for file in tqdm(files):
            if not file.lower().endswith('.jpg'):
                continue
            file_path = os.path.join(root, file)
            try:
                with Image.open(file_path) as img:
                    img = img.convert("RGB")
                    width, height = img.size
                    if width == 224 and height == 224:
                        continue
                    if min(width, height) < 224:
                        os.remove(file_path)
                    else:
                        left = (width - 224) / 2
                        top = (height - 224) / 2
                        cropped_img = img.crop((left, top, left + 224, top + 224))
                        cropped_img.save(file_path)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")


def process_test_images(data_path):
    for file in tqdm(os.listdir(data_path)):
        if not file.lower().endswith('.jpg'):
            continue
        file_path = os.path.join(data_path, file)
        try:
            with Image.open(file_path) as img:
                img = img.convert("RGB")
                width, height = img.size
                if width == 224 and height == 224:
                    continue
                if min(width, height) < 224:
                    os.remove(file_path)
                else:
                    left = (width - 224) / 2
                    top = (height - 224) / 2
                    cropped_img = img.crop((left, top, left + 224, top + 224))
                    cropped_img.save(file_path)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

# process_train_images(data_path)

def train_data_augmentation(data_path):
    """
    训练数据增强：左右翻转
    """
    for root, _, files in os.walk(data_path):
        print(f"Processing directory: {root}")
        for file in tqdm(files):
            if not file.lower().endswith('.jpg'):
                continue
            file_path = os.path.join(root, file)
            try:
                with Image.open(file_path) as img:
                    img = img.convert("RGB")
                    flipped_img = img.transpose(Image.FLIP_LEFT_RIGHT)
                    flipped_img.save(file_path.replace('.jpg', '_flipped.jpg'))
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
    

# process_test_images(data_path)
import os
import random
import shutil

def add_to_test_data(data_path, test_path):
    """
    随机从每个子目录取 7 张图，重命名为 [子目录名]03.jpg~09.jpg，放到 test_path，并从原目录删除
    """
    for root, _, files in os.walk(data_path):
        # 跳过根目录（只处理子文件夹）
        if root == data_path:
            continue

        img_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if len(img_files) < 7:
            print(f"跳过 {root}：图片数量不足7张")
            continue

        folder_name = os.path.basename(root)
        chosen = random.sample(img_files, 7)

        print(f"从 {folder_name} 中取样：{chosen}")
        for i, fname in enumerate(chosen):
            src_path = os.path.join(root, fname)
            new_name = f"{folder_name}{i+3:02}.jpg"  # 03~09
            dst_path = os.path.join(test_path, new_name)

            shutil.move(src_path, dst_path)


        

# train_data_augmentation(data_path)

add_to_test_data(r'/home/haoran/hd/hr_ai/data/train', r"/home/haoran/hd/hr_ai/data/test")