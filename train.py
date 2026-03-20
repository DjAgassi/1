import os
import sys
import shutil
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from ultralytics import YOLO
from pathlib import Path  # 新增用于路径操作


# ==================== 配置参数 ====================
CSV_PATH = r"D:\project\imgs_list.csv"
DATA_ROOT = r"D:\project\traindata"
TRAIN_SUBDIR = "train"
OUTPUT_ROOT = r"D:\project\yolov8_dataset"
VAL_RATIO = 0.15
TEST_RATIO = 0.10
RANDOM_SEED = 42
USE_SYMLINK = False
TRAIN_EPOCHS = 30
PATIENCE = 5
MODEL_SIZE = 'x'
DEVICE = 'cuda:0'
IMG_SIZE = 384
BATCH_SIZE = 32
EXPORT_FORMAT = 'onnx'

ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']


def clean_filename(filename):
    return str(filename).strip().replace('\u200e', '').replace('\ufeff', '')


def find_image_file(class_dir, filename):
    filename = clean_filename(filename)
    # 精确匹配
    exact_path = os.path.join(class_dir, filename)
    if os.path.exists(exact_path):
        return exact_path

    # 去除扩展名后尝试常见扩展名
    base_name = os.path.splitext(filename)[0]
    for ext in ALLOWED_EXTENSIONS:
        candidate = os.path.join(class_dir, base_name + ext)
        if os.path.exists(candidate):
            return candidate

    # 转小写再试
    base_name_lower = base_name.lower()
    if base_name_lower != base_name:
        for ext in ALLOWED_EXTENSIONS:
            candidate = os.path.join(class_dir, base_name_lower + ext)
            if os.path.exists(candidate):
                return candidate

    # 尝试所有扩展名的小写版本
    for ext in ALLOWED_EXTENSIONS:
        candidate = os.path.join(class_dir, base_name + ext)
        if os.path.exists(candidate):
            return candidate
        candidate_lower = os.path.join(class_dir, base_name_lower + ext)
        if os.path.exists(candidate_lower):
            return candidate_lower

    return None


def get_class_mapping(data_root, train_subdir):
    train_path = os.path.join(data_root, train_subdir)
    if not os.path.exists(train_path):
        return {}
    mapping = {}
    for item in os.listdir(train_path):
        full_path = os.path.join(train_path, item)
        if os.path.isdir(full_path):
            norm = item.strip().lower()
            mapping[norm] = item
    return mapping


def preprocess_and_validate(csv_path, data_root, train_subdir):
    print("=" * 60)
    print("开始数据预检和清洗...")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    original_len = len(df)

    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.strip()

    dir_mapping = get_class_mapping(data_root, train_subdir)
    print(f"磁盘上 {os.path.join(data_root, train_subdir)} 下找到的类别文件夹: {list(dir_mapping.keys())}")

    valid_records = []
    invalid_records = []

    for idx, row in df.iterrows():
        classname = row['classname']
        img_name = row['img']
        classname_norm = classname.strip().lower()
        if classname_norm not in dir_mapping:
            invalid_records.append((classname, img_name, "类别文件夹不存在"))
            continue
        actual_class_dir = os.path.join(data_root, train_subdir, dir_mapping[classname_norm])
        found_path = find_image_file(actual_class_dir, img_name)
        if found_path:
            valid_records.append({
                'subject': row['subject'],
                'classname': classname,
                'img': os.path.basename(found_path),
                'actual_path': found_path,
                'actual_classname': dir_mapping[classname_norm]
            })
        else:
            invalid_records.append((classname, img_name, "文件不存在"))

    valid_df = pd.DataFrame(valid_records)
    print(f"有效记录数: {len(valid_df)} / {original_len}")

    if len(valid_df) > 0:
        unique_classes = sorted(valid_df['actual_classname'].unique())
        class_to_cx = {cls: f'c{i}' for i, cls in enumerate(unique_classes)}
        print("类别到cX的映射:")
        for cls, cx in class_to_cx.items():
            print(f"  {cls} -> {cx}")
        valid_df['cx_classname'] = valid_df['actual_classname'].map(class_to_cx)
    else:
        class_to_cx = {}

    if len(valid_df) == 0:
        print("错误：没有找到任何有效图片，请检查数据路径。")
        return None, None, None, None

    if invalid_records:
        print(f"无效记录数: {len(invalid_records)}，已将详情保存到 missing_files.txt")
        with open("missing_files.txt", "w", encoding="utf-8") as f:
            for cn, fn, reason in invalid_records:
                f.write(f"{cn}\t{fn}\t{reason}\n")
    else:
        print("所有记录均有效！")

    return valid_df, invalid_records, dir_mapping, class_to_cx


def split_dataset(valid_df, output_root, val_ratio, test_ratio, use_symlink=False, class_to_cx=None):
    print("=" * 60)
    print("步骤2：开始划分数据集...")

    subjects = valid_df['subject'].unique()
    train_val_subjects, test_subjects = train_test_split(
        subjects, test_size=test_ratio, random_state=RANDOM_SEED
    )
    adjusted_val_ratio = val_ratio / (1 - test_ratio) if (1 - test_ratio) > 0 else 0
    train_subjects, val_subjects = train_test_split(
        train_val_subjects, test_size=adjusted_val_ratio, random_state=RANDOM_SEED
    )

    print(f"训练集 subject 数: {len(train_subjects)}")
    print(f"验证集 subject 数: {len(val_subjects)}")
    print(f"测试集 subject 数: {len(test_subjects)}")

    if class_to_cx is not None:
        target_class_names = set(class_to_cx.values())
    else:
        target_class_names = valid_df['actual_classname'].unique()

    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(output_root, split)
        os.makedirs(split_dir, exist_ok=True)
        for cn in target_class_names:
            os.makedirs(os.path.join(split_dir, cn), exist_ok=True)

    copied_count = 0
    total_rows = len(valid_df)

    for idx, row in valid_df.iterrows():
        subject = row['subject']
        src_path = row['actual_path']
        img_name = os.path.basename(src_path)

        if class_to_cx is not None:
            target_classname = row['cx_classname']
        else:
            target_classname = row['actual_classname']

        if subject in train_subjects:
            split = 'train'
        elif subject in val_subjects:
            split = 'val'
        else:
            split = 'test'

        dst_dir = os.path.join(output_root, split, target_classname)
        dst_path = os.path.join(dst_dir, img_name)

        if os.path.exists(dst_path):
            copied_count += 1
            continue

        try:
            if use_symlink:
                os.symlink(src_path, dst_path)
            else:
                shutil.copy2(src_path, dst_path)
            copied_count += 1
        except Exception as e:
            print(f"复制文件出错: {src_path} -> {dst_path}, 错误: {e}")

        if (idx + 1) % 500 == 0:
            print(f"已处理 {idx + 1} / {total_rows} 条记录，成功复制 {copied_count} 个文件")

    print(f"\n数据集构建完成！成功复制 {copied_count} 个文件。")
    train_count = sum(len(files) for _, _, files in os.walk(os.path.join(output_root, 'train')))
    val_count = sum(len(files) for _, _, files in os.walk(os.path.join(output_root, 'val')))
    test_count = sum(len(files) for _, _, files in os.walk(os.path.join(output_root, 'test')))
    print(f"最终训练集图片数: {train_count}, 验证集图片数: {val_count}, 测试集图片数: {test_count}")

    if train_count == 0:
        raise RuntimeError("训练集为空，请检查数据。")
    return output_root


def train_yolo_classifier(data_dir, epochs, model_size, device, imgsz, batch, patience):
    print("=" * 60)
    print("步骤3：开始训练模型（yolov8）...")

    model_name = f'yolov8{model_size}-cls.pt'
    cache_path = os.path.expanduser(f'~/.ultralytics/models/{model_name}')

    print(f"需要加载的模型: {model_name}")

    if not os.path.exists(cache_path):
        print(f"警告：本地未找到预训练模型 {model_name}")
        print("\n尝试从官方源自动下载...")

    try:
        model = YOLO(model_name)
        print(f"成功加载模型: {model_name}")
    except Exception as e:
        print(f"加载模型失败: {e}")
        print("\n请尝试手动下载模型后重试。")
        sys.exit(1)

    # 训练时启用plots=True以确保生成损失曲线、准确率曲线、混淆矩阵等图表
    model.train(
        data=data_dir,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name='driver_state_cls',
        device=device,
        workers=8,
        seed=RANDOM_SEED,
        exist_ok=True,
        patience=patience,
        plots=True,                # 显式启用图表生成
    )
    print(f"训练完成！最佳模型保存在: {model.ckpt_path}")
    return model


def evaluate_on_test(model, test_dir):
    """在测试集上评估，并生成混淆矩阵等图表"""
    print("=" * 60)
    print("步骤4：在测试集上评估模型...")
    if not os.path.exists(test_dir) or len(os.listdir(test_dir)) == 0:
        print("测试集目录为空，跳过评估。")
        return None
    # 启用plots=True生成混淆矩阵
    metrics = model.val(data=test_dir, split='test', plots=True)
    print("测试集评估结果：")
    print(metrics)
    return metrics


def predict_single_image(model, image_path):
    """单图预测示例"""
    print("=" * 60)
    print("步骤5：单张图片预测示例...")
    results = model(image_path)
    for result in results:
        probs = result.probs.data.cpu().numpy()
        top1 = result.probs.top1
        class_names = result.names
        print(f"预测类别: {class_names[top1]}, 置信度: {probs[top1]:.4f}")
    return results


def export_model(model, format='onnx'):
    """导出模型"""
    print("=" * 60)
    print(f"步骤6：导出模型为 {format.upper()} 格式...")
    export_path = model.export(format=format)
    print(f"模型已导出至: {export_path}")
    return export_path


if __name__ == "__main__":
    try:
        # 1. 数据预检与清洗
        valid_df, invalid_records, dir_mapping, class_to_cx = preprocess_and_validate(CSV_PATH, DATA_ROOT, TRAIN_SUBDIR)
        if valid_df is None or len(valid_df) == 0:
            print("没有有效数据，程序终止。")
            sys.exit(1)

        # 保存类别映射到文件
        if class_to_cx:
            mapping_file = os.path.join(OUTPUT_ROOT, 'class_to_cx.json')
            os.makedirs(OUTPUT_ROOT, exist_ok=True)
            with open(mapping_file, 'w', encoding='utf-8') as f:
                json.dump(class_to_cx, f, indent=4, ensure_ascii=False)
            print(f"类别映射已保存至: {mapping_file}")

        # 如果无效记录很多，询问是否生成新的CSV文件
        if invalid_records and len(invalid_records) > 0.1 * (len(valid_df) + len(invalid_records)):
            print(f"\n注意：无效记录比例较高。")
            response = input("是否基于有效记录生成新的CSV文件（valid_imgs_list.csv）以便下次直接使用？(y/n): ").strip().lower()
            if response == 'y':
                new_csv = valid_df[['subject', 'classname', 'img']].copy()
                new_csv.to_csv("valid_imgs_list.csv", index=False)
                print("已生成 valid_imgs_list.csv，下次可将 CSV_PATH 指向此文件。")

        # 2. 构建数据集
        dataset_dir = split_dataset(
            valid_df=valid_df,
            output_root=OUTPUT_ROOT,
            val_ratio=VAL_RATIO,
            test_ratio=TEST_RATIO,
            use_symlink=USE_SYMLINK,
            class_to_cx=class_to_cx
        )

        # 3. 训练模型
        trained_model = train_yolo_classifier(
            data_dir=dataset_dir,
            epochs=TRAIN_EPOCHS,
            model_size=MODEL_SIZE,
            device=DEVICE,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,
            patience=PATIENCE
        )

        # 打印训练结果图表保存位置
        if hasattr(trained_model, 'trainer') and trained_model.trainer:
            save_dir = Path(trained_model.trainer.save_dir)
            print(f"\n训练结果已保存至: {save_dir}")
            results_file = save_dir / 'results.png'
            if results_file.exists():
                print(f"损失与指标曲线图: {results_file}")
            conf_matrix = save_dir / 'confusion_matrix.png'
            if conf_matrix.exists():
                print(f"混淆矩阵: {conf_matrix}")
            conf_matrix_norm = save_dir / 'confusion_matrix_normalized.png'
            if conf_matrix_norm.exists():
                print(f"归一化混淆矩阵: {conf_matrix_norm}")

        # 4. 测试集评估
        test_dir = os.path.join(dataset_dir, 'test')
        evaluate_on_test(trained_model, test_dir)

        # 5. 预测示例
        if os.path.exists(test_dir):
            classes = [d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))]
            if classes:
                sample_class = classes[0]
                class_dir = os.path.join(test_dir, sample_class)
                images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                if images:
                    sample_img = os.path.join(class_dir, images[0])
                    print(f"\n使用测试集图片作为示例: {sample_img}")
                    predict_single_image(trained_model, sample_img)

        # 6. 导出模型
        export_model(trained_model, format=EXPORT_FORMAT)

        print("\n" + "=" * 60)
        print("全部步骤执行成功！")

    except Exception as e:
        print(f"\n程序运行出错: {e}")
        sys.exit(1)