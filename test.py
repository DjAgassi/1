import os
import json
import shutil
import pandas as pd
from ultralytics import YOLO
from tqdm import tqdm
import torch
from sklearn.metrics import classification_report  # 新增用于计算指标


MODEL_PATH = r"D:\yolo26\runs\classify\driver_state_cls\weights\best.onnx"
IMAGE_FOLDER = r"D:\project\test_images"
OUTPUT_CSV = r"D:\project\test_images\predictions.csv"
LOW_CONF_CSV = r"D:\project\test_images\low_confidence\low_confidence_predictions.csv"
CONFIDENCE_THRESHOLD = 0.9
MAPPING_FILE = r"D:\project\yolo26_dataset\class_to_cx.json"
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

ALLOWED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

def load_mapping(mapping_file):
    if mapping_file and os.path.exists(mapping_file):
        with open(mapping_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def prepare_class_folders(base_dir):
    print("正在准备类别文件夹（c0-c9）和低置信度文件夹...")
    # 创建 c0-c9 文件夹（如果不存在），但不清空内容（保留原有图片作为真实标签来源）
    for i in range(10):
        folder_name = f'c{i}'
        folder_path = os.path.join(base_dir, folder_name)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            print(f"  已创建: {folder_path}")
        # 如果已存在，保留原有内容，不做清空
    
    # 创建/清空 low_confidence 文件夹
    low_conf_folder = os.path.join(base_dir, 'low_confidence')
    if os.path.exists(low_conf_folder):
        try:
            for item in os.listdir(low_conf_folder):
                item_path = os.path.join(low_conf_folder, item)
                if os.path.isfile(item_path) or os.path.islink(item_path):
                    os.unlink(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
            print(f"  已清空: {low_conf_folder}")
        except Exception as e:
            print(f"  清空 {low_conf_folder} 时出错: {e}")
    else:
        os.makedirs(low_conf_folder)
        print(f"  已创建: {low_conf_folder}")
    
    print("文件夹准备完毕。")

def predict_folder(model_path, folder_path, output_csv, low_conf_csv, threshold, device, mapping=None):
    # 检查文件存在性
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在：{model_path}")
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"图片文件夹不存在：{folder_path}")

    # 加载模型
    print(f"加载模型：{model_path}")
    model = YOLO(model_path)
    
    # 打印模型类别信息，便于调试
    print(f"模型包含的类别数：{len(model.names)}")
    print(f"前10个类别名称：{list(model.names.values())[:10]}")
    if len(model.names) > 10:
        print("...")

    # 收集图片
    image_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(ALLOWED_EXTENSIONS):
                image_files.append(os.path.join(root, file))

    if not image_files:
        print(f"警告：在 {folder_path} 中未找到图片文件。")
        return

    print(f"找到 {len(image_files)} 张图片，开始预测...")
    results_list = []

    for img_path in tqdm(image_files, desc="预测进度"):
        try:
            results = model(img_path, device=device)
            result = results[0]
            probs = result.probs.data.cpu().numpy()
            top1 = result.probs.top1
            raw_class = result.names[top1]
            confidence = probs[top1]

            # 应用映射（如果提供）
            if mapping and raw_class in mapping:
                final_class = mapping[raw_class]
            else:
                final_class = raw_class

            # 提取真实类别：假设图片按真实类别存放在 c0-c9 子文件夹中
            parent_dir = os.path.basename(os.path.dirname(img_path))
            if parent_dir.startswith('c') and parent_dir[1:].isdigit() and 0 <= int(parent_dir[1:]) < 10:
                true_class = parent_dir
            else:
                true_class = None  # 无法确定真实类别，不计入准确率计算

            results_list.append({
                'image_path': img_path,
                'true_class': true_class,
                'raw_class': raw_class,
                'predicted_class': final_class,
                'confidence': confidence,
                'top1_index': top1
            })
        except Exception as e:
            print(f"\n处理 {img_path} 时出错：{e}")

    # 保存全部预测结果到主CSV
    df = pd.DataFrame(results_list)
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"\n主CSV已保存至：{output_csv}，共 {len(df)} 条记录")

    # 筛选低置信度图片（confidence < threshold）
    low_conf_df = df[df['confidence'] < threshold].copy()
    low_conf_df.to_csv(low_conf_csv, index=False, encoding='utf-8-sig')
    print(f"低置信度CSV已保存至：{low_conf_csv}，共 {len(low_conf_df)} 条记录")

    # 移动图片到对应文件夹（根据置信度分支）
    print("\n开始移动图片...")
    moved_count = 0
    low_conf_folder = os.path.join(folder_path, 'low_confidence')
    
    for idx, row in df.iterrows():
        src_path = row['image_path']
        final_class = row['predicted_class']
        confidence = row['confidence']
        
        # 根据置信度决定目标文件夹
        if confidence >= threshold:
            target_folder = os.path.join(folder_path, final_class)
        else:
            target_folder = low_conf_folder
        
        dst_path = os.path.join(target_folder, os.path.basename(src_path))
        
        # 如果源路径和目标路径相同（图片已经在正确位置），跳过移动
        if os.path.normpath(src_path) == os.path.normpath(dst_path):
            continue
        
        if os.path.exists(dst_path):
            print(f"警告：目标文件已存在，跳过移动 {src_path} -> {dst_path}")
            continue
        
        try:
            shutil.move(src_path, dst_path)
            moved_count += 1
        except Exception as e:
            print(f"移动文件失败 {src_path}: {e}")
    
    print(f"移动完成，成功移动 {moved_count} 个文件。")

    # 计算准确率和召回率（仅对能确定真实类别的样本）
    df_with_true = df[df['true_class'].notna()].copy()
    if len(df_with_true) > 0:
        true_labels = df_with_true['true_class'].tolist()
        pred_labels = df_with_true['predicted_class'].tolist()
        
        # 获取所有可能的类别（c0-c9）
        all_classes = [f'c{i}' for i in range(10)]
        
        # 生成分类报告
        report = classification_report(
            true_labels,
            pred_labels,
            labels=all_classes,
            output_dict=True,
            zero_division=0
        )
        
        # 提取总体准确率
        accuracy = report['accuracy']
        # 提取宏平均召回率和加权平均召回率
        macro_recall = report['macro avg']['recall']
        weighted_recall = report['weighted avg']['recall']
        
        # 保存到txt文件
        report_txt_path = os.path.join(folder_path, 'classification_report.txt')
        with open(report_txt_path, 'w', encoding='utf-8') as f:
            f.write("分类性能报告\n")
            f.write("=" * 60 + "\n")
            f.write(f"总体准确率 (Accuracy): {accuracy:.4f}\n")
            f.write(f"宏平均召回率 (Macro Recall): {macro_recall:.4f}\n")
            f.write(f"加权平均召回率 (Weighted Recall): {weighted_recall:.4f}\n")
            f.write("\n各类别详细指标:\n")
            f.write("-" * 60 + "\n")
            for cls in all_classes:
                if cls in report:
                    prec = report[cls]['precision']
                    rec = report[cls]['recall']
                    f1 = report[cls]['f1-score']
                    support = report[cls]['support']
                    f.write(f"{cls}: precision={prec:.4f}, recall={rec:.4f}, f1={f1:.4f}, support={support}\n")
            f.write("\n宏平均:\n")
            f.write(f"  precision: {report['macro avg']['precision']:.4f}\n")
            f.write(f"  recall: {report['macro avg']['recall']:.4f}\n")
            f.write(f"  f1-score: {report['macro avg']['f1-score']:.4f}\n")
            f.write("\n加权平均:\n")
            f.write(f"  precision: {report['weighted avg']['precision']:.4f}\n")
            f.write(f"  recall: {report['weighted avg']['recall']:.4f}\n")
            f.write(f"  f1-score: {report['weighted avg']['f1-score']:.4f}\n")
        
        print(f"\n分类报告已保存至: {report_txt_path}")
        print(f"总体准确率: {accuracy:.4f}")
    else:
        print("警告：无法确定任何图片的真实类别，无法计算准确率/召回率。")

    # 预览前5行（全部结果）
    print("\n预览主CSV前5行：")
    print(df.head())
    if len(low_conf_df) > 0:
        print("\n预览低置信度CSV前5行：")
        print(low_conf_df.head())
    else:
        print("\n没有低置信度图片。")

if __name__ == "__main__":
    # 0. 准备类别文件夹（创建c0-c9但不清空，清空low_confidence）
    prepare_class_folders(IMAGE_FOLDER)

    # 1. 加载映射
    mapping = load_mapping(MAPPING_FILE)
    if mapping:
        print(f"已加载类别映射，共 {len(mapping)} 个映射项")
    else:
        print("未找到映射文件，将直接使用模型输出的类别名")

    # 2. 开始预测
    predict_folder(
        model_path=MODEL_PATH,
        folder_path=IMAGE_FOLDER,
        output_csv=OUTPUT_CSV,
        low_conf_csv=LOW_CONF_CSV,
        threshold=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        mapping=mapping
    )