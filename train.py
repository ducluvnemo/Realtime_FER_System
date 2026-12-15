import copy
import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

DATA_DIR = "data"
OUT_ONNX = "models/emotion_mobilenetv3.onnx"
BATCH_SIZE = 64
EPOCHS = 6
LR = 1e-3
MAX_RETRIES = 5  # Số lần retry khi gặp lỗi


def load_datasets():
    """Tải dataset với retry logic"""
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"📂 Lần {attempt}/{MAX_RETRIES} - Đang tải dataset...")
            train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf)
            test_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "test"), transform=test_tf)
            print("✓ Tải dataset thành công")
            return train_ds, test_ds
        except Exception as e:
            print(f"⚠️  Lỗi tải dataset (lần {attempt}): {e}")
            if attempt < MAX_RETRIES:
                print(f"⏳ Chờ 5 giây rồi thử lại...")
                time.sleep(5)
            else:
                print("❌ Không thể tải dataset sau nhiều lần thử")
                raise


def train_epoch(model, train_loader, criterion, optimizer, device, epoch, EPOCHS):
    """Huấn luyện 1 epoch với retry logic"""
    model.train()
    running_loss = 0.0
    num_batches = len(train_loader)
    
    print(f"\n🔥 EPOCH {epoch}/{EPOCHS}")
    print(f"   Training ({num_batches} batches)...", end="", flush=True)
    
    for step, (x, y) in enumerate(train_loader, start=1):
        try:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.size(0)

            if step % 50 == 0:
                current_loss = running_loss / (step * BATCH_SIZE)
                progress_pct = (step / num_batches) * 100
                print(f"\r   Training ({num_batches} batches)... {progress_pct:6.1f}% | Loss: {current_loss:.4f}", end="", flush=True)
        
        except RuntimeError as e:
            print(f"\n⚠️  Lỗi CUDA/Memory lúc batch {step}: {e}")
            print("💾 Giải phóng bộ nhớ và thử lại...")
            torch.cuda.empty_cache()
            time.sleep(2)
            # Thử lại batch này
            try:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * y.size(0)
                print("✓ Batch thử lại thành công")
            except Exception as e2:
                print(f"❌ Batch này không thể khôi phục: {e2}")
                continue

    avg_loss = running_loss / len(train_loader.dataset)
    print(f"\r   Training ({num_batches} batches)... 100.0% | Avg Loss: {avg_loss:.4f}")
    return avg_loss


def validate(model, test_loader, device):
    """Kiểm tra với retry logic"""
    model.eval()
    correct, total = 0, 0
    
    for attempt in range(1, 4):
        try:
            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(device), y.to(device)
                    preds = model(x).argmax(dim=1)
                    correct += (preds == y).sum().item()
                    total += y.size(0)
            break
        except RuntimeError as e:
            print(f"⚠️  Lỗi validation (lần {attempt}): {e}")
            torch.cuda.empty_cache()
            if attempt < 3:
                time.sleep(2)
            else:
                raise

    acc = 100.0 * correct / total if total > 0 else 0.0
    return acc


def main():
    while True:  # Loop chính - chạy liên tục
        try:
            os.makedirs(os.path.dirname(OUT_ONNX), exist_ok=True)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print("=" * 70)
            print("🚀 Đang huấn luyện trên thiết bị:", device)
            print("=" * 70)

            # Tải dataset
            train_ds, test_ds = load_datasets()
            num_classes = len(train_ds.classes)

            print("✓ Thứ tự nhãn (ImageFolder):", train_ds.classes)
            print(f"✓ Tổng ảnh train: {len(train_ds)} | Tổng ảnh test: {len(test_ds)}")
            print(f"✓ Số lớp (cảm xúc): {num_classes}")

            train_loader = DataLoader(
                train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False
            )
            test_loader = DataLoader(
                test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False
            )

            # Khởi tạo model
            print(f"\n🧠 Khởi tạo MobileNetV3 Small với {num_classes} cảm xúc...")
            model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)
            model = model.to(device)
            print("✓ Model sẵn sàng")

            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

            best_acc = -1.0
            best_weights = copy.deepcopy(model.state_dict())

            print(f"\n📊 Bắt đầu huấn luyện ({EPOCHS} epochs)...")
            print("=" * 70)

            # Vòng huấn luyện chính
            for epoch in range(1, EPOCHS + 1):
                try:
                    # Training
                    avg_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch, EPOCHS)

                    scheduler.step()

                    # Validation
                    acc = validate(model, test_loader, device)
                    print(f"   Testing  → Accuracy: {acc:6.2f}%")

                    # Lưu best model
                    if acc >= best_acc:
                        best_acc = acc
                        best_weights = copy.deepcopy(model.state_dict())
                        print(f"   ⭐ NEW BEST: {acc:.2f}%")

                except Exception as e:
                    print(f"\n❌ Lỗi ở epoch {epoch}: {e}")
                    print("🔄 Tiếp tục với epoch tiếp theo...\n")
                    torch.cuda.empty_cache()
                    continue

            # Xuất ONNX
            print("\n" + "=" * 70)
            print("✓ Huấn luyện hoàn tất!")
            print(f"✓ Best Test Accuracy: {best_acc:.2f}%")

            print(f"\n💾 Đang xuất model tốt nhất ra ONNX...")
            model.load_state_dict(best_weights)
            model.eval().cpu()

            dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)
            torch.onnx.export(
                model,
                dummy_input,
                OUT_ONNX,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                opset_version=17,
            )
            print(f"✓ Xuất thành công: {OUT_ONNX}")
            print("=" * 70)
            print("🎉 XONG! Bạn có thể chạy: py -3.11 -m streamlit run app.py")
            print("=" * 70)
            break  # Thoát loop nếu huấn luyện thành công

        except KeyboardInterrupt:
            print("\n\n⛔ Người dùng dừng chương trình")
            break
        except Exception as e:
            print(f"\n\n❌ Lỗi nghiêm trọng: {e}")
            print("⏳ Chờ 10 giây rồi khởi động lại huấn luyện...\n")
            torch.cuda.empty_cache()
            time.sleep(10)


if __name__ == "__main__":
    main()