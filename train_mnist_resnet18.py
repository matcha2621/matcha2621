import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from tqdm import tqdm


def main():
    # ハイパーパラメータの設定
    batch_size = 128
    epochs = 5
    learning_rate = 0.01
    momentum = 0.9
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Using device: {device}")

    # データの前処理
    transform = transforms.Compose([
        transforms.Resize(224),  # ResNet18は224x224の入力を期待
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNISTの平均と標準偏差
    ])

    # MNISTデータセットのダウンロードと読み込み
    print("Loading MNIST dataset...")
    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    # データローダーの作成
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    # timmからResNet18モデルを取得
    print("Loading ResNet18 model from timm...")
    model = timm.create_model('resnet18', pretrained=False, num_classes=10)

    # MNISTは1チャンネル（グレースケール）なので、最初の畳み込み層を調整
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    model = model.to(device)

    # 損失関数とオプティマイザーの設定
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)

    # トレーニングループ
    print(f"\nStarting training for {epochs} epochs...")
    for epoch in range(epochs):
        # トレーニングフェーズ
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(device), target.to(device)

            # 勾配をゼロに
            optimizer.zero_grad()

            # 順伝播
            output = model(data)
            loss = criterion(output, target)

            # 逆伝播と最適化
            loss.backward()
            optimizer.step()

            # 統計情報の更新
            train_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            # プログレスバーの更新
            pbar.set_postfix({
                'loss': f'{train_loss/(batch_idx+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })

        train_accuracy = 100. * correct / total
        avg_train_loss = train_loss / len(train_loader)

        # 検証フェーズ
        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(test_loader, desc=f'Epoch {epoch+1}/{epochs} [Test]')
            for data, target in pbar:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)

                test_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

                pbar.set_postfix({
                    'loss': f'{test_loss/(len(pbar.n)+1):.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })

        test_accuracy = 100. * correct / total
        avg_test_loss = test_loss / len(test_loader)

        print(f'\nEpoch {epoch+1}/{epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
        print(f'  Test Loss: {avg_test_loss:.4f}, Test Acc: {test_accuracy:.2f}%')
        print('-' * 60)

    # モデルの保存
    print("\nSaving model...")
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'test_accuracy': test_accuracy,
    }, 'mnist_resnet18_model.pth')

    print(f"Training completed! Final test accuracy: {test_accuracy:.2f}%")
    print("Model saved as 'mnist_resnet18_model.pth'")


if __name__ == '__main__':
    main()
