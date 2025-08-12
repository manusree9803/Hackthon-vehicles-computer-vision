import os
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from ultralytics import YOLO

# 1. Define your classes
CLASSES = ['car', 'bus', 'motorbike', 'truck']

# 2. Paths — update these according to your setup
XML_DIR = r"C:\Users\manus\Downloads\vehicle\train\Final Train Dataset"  # XML files folder
YOLO_LABELS_DIR = r"C:\Users\manus\Downloads\vehicle\train\labels"      # Output folder for YOLO txt files
DATA_YAML = r"C:\Users\manus\Downloads\vehicle\data.yaml"               # Dataset YAML file for YOLOv8 training

os.makedirs(YOLO_LABELS_DIR, exist_ok=True)

# 3. Convert bounding box coordinates to YOLO format
def convert_bbox(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x_center = (box[0] + box[1]) / 2.0
    y_center = (box[2] + box[3]) / 2.0
    width = box[1] - box[0]
    height = box[3] - box[2]
    x_center *= dw
    width *= dw
    y_center *= dh
    height *= dh
    return (x_center, y_center, width, height)

# 4. Parse XML and create YOLO txt labels
def xml_to_yolo(xml_file):
    try:
        tree = ET.parse(xml_file)
    except ET.ParseError as e:
        print(f"Warning: Skipping invalid XML file {xml_file}: {e}")
        return None

    root = tree.getroot()
    size = root.find('size')
    if size is None:
        print(f"Warning: No size tag in {xml_file}, skipping file.")
        return None

    w = int(size.find('width').text)
    h = int(size.find('height').text)
    if w == 0 or h == 0:
        print(f"Warning: Invalid image size in {xml_file}, skipping file.")
        return None

    yolo_labels = []
    for obj in root.iter('object'):
        cls_name = obj.find('name').text.lower()
        if cls_name not in CLASSES:
            continue
        cls_id = CLASSES.index(cls_name)
        xmlbox = obj.find('bndbox')
        if xmlbox is None:
            print(f"Warning: No bounding box in object of {xml_file}, skipping object.")
            continue
        b = (
            float(xmlbox.find('xmin').text),
            float(xmlbox.find('xmax').text),
            float(xmlbox.find('ymin').text),
            float(xmlbox.find('ymax').text),
        )
        bb = convert_bbox((w, h), b)
        yolo_labels.append(f"{cls_id} {' '.join(f'{a:.6f}' for a in bb)}")
    return yolo_labels

# 5. Convert all XML files to YOLO labels
def convert_all_xml_to_yolo():
    xml_files = [f for f in os.listdir(XML_DIR) if f.endswith('.xml')]
    print(f"Found {len(xml_files)} XML files in {XML_DIR}")
    for xml_file in xml_files:
        xml_path = os.path.join(XML_DIR, xml_file)
        yolo_labels = xml_to_yolo(xml_path)
        if yolo_labels is None:
            continue
        txt_file = xml_file.replace('.xml', '.txt')
        txt_path = os.path.join(YOLO_LABELS_DIR, txt_file)
        with open(txt_path, 'w') as f:
            for line in yolo_labels:
                f.write(line + '\n')
    print(f"Conversion complete! YOLO label files saved in {YOLO_LABELS_DIR}")

# 6. Visualize object distribution from YOLO label txt files
def visualize_object_distribution():
    class_counts = {cls: 0 for cls in CLASSES}
    widths = []
    heights = []

    for file in os.listdir(YOLO_LABELS_DIR):
        if not file.endswith('.txt'):
            continue
        with open(os.path.join(YOLO_LABELS_DIR, file), 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                if cls_id < 0 or cls_id >= len(CLASSES):
                    continue
                class_counts[CLASSES[cls_id]] += 1
                width = float(parts[3])
                height = float(parts[4])
                widths.append(width)
                heights.append(height)

                # Debug print for visualization data check
                print(f"File: {file}, Class: {CLASSES[cls_id]}, Width: {width}, Height: {height}")

    # Plot bar chart of object counts
    plt.figure(figsize=(8, 5))
    plt.bar(class_counts.keys(), class_counts.values(), color='skyblue')
    plt.title('Number of Objects per Class')
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

    # Plot bbox width histogram (limit to range 0-1)
    plt.figure(figsize=(8, 5))
    plt.hist(widths, bins=30, range=(0, 1), color='salmon', edgecolor='black')
    plt.title('Bounding Box Width Distribution')
    plt.xlabel('Width (Normalized)')
    plt.ylabel('Frequency')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

    # Plot bbox height histogram (limit to range 0-1)
    plt.figure(figsize=(8, 5))
    plt.hist(heights, bins=30, range=(0, 1), color='lightgreen', edgecolor='black')
    plt.title('Bounding Box Height Distribution')
    plt.xlabel('Height (Normalized)')
    plt.ylabel('Frequency')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

# 7. Train YOLOv8 model
def train_model():
    model = YOLO('yolov8n.pt')  # Load pre-trained YOLOv8n model
    model.train(
        data=DATA_YAML,
        epochs=30,
        batch=16,
        imgsz=640,
        project='vehicle_detection',
        name='yolov8_vehicle',
        exist_ok=True
    )
    print("Training complete!")

if __name__ == "__main__":
    convert_all_xml_to_yolo()
    visualize_object_distribution()
    train_model()
