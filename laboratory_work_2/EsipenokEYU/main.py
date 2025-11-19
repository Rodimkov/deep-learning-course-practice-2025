import os
import torch
import torchvision
import torchvision.datasets
import torchvision.transforms
import torch.utils.data
import torch.nn
from matplotlib import pyplot as plot
import time

batch_size = 128
epochs = 20
learning_rate = 0.00125

root = os.getcwd()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

train = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=torchvision.transforms.ToTensor())
test = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=torchvision.transforms.ToTensor())


def normalize(dataset):
    mean = dataset.data.mean(axis=(0, 1, 2))/255
    std = dataset.data.std(axis=(0, 1, 2))/255
    return torch.tensor(mean).reshape(3, 1, 1), torch.tensor(std).reshape(3, 1, 1)


def show_image(image):
    img = image[0].numpy().transpose(1, 2, 0)
    plot.title([image[1]])
    plot.imshow((img * 255).astype('uint8'))


def show_images(images, title):
    fig, axes = plot.subplots(3, 3)
    fig.suptitle(title)
    plot.setp(plot.gcf().get_axes(), xticks=[], yticks=[])
    for i, ax in enumerate(axes.flat):
        image = images[i][0].numpy().transpose(1, 2, 0)
        ax.imshow((image * 255).astype('uint8'))
        ax.set_title(train.classes[images[i][1]])


show_images(train, f'Train: {len(train)} images')
show_images(test, f'Test: {len(test)} images')
show_image(train[16])
print(f'Hyperparams: learning rate = {learning_rate}, batch size = {batch_size}, number of epochs = {epochs}')

means, stds = normalize(train)
train = torchvision.datasets.CIFAR10(
    root=root, train=True, download=True,
    transform=torchvision.transforms.Compose(
        [torchvision.transforms.ToTensor(), torchvision.transforms.Normalize(means, stds)]
    )
)

means, stds = normalize(test)
test = torchvision.datasets.CIFAR10(
    root=root, train=False, download=True,
    transform=torchvision.transforms.Compose(
        [torchvision.transforms.ToTensor(), torchvision.transforms.Normalize(means, stds)]
    )
)

train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False)


def get_accuracy(model, data_loader, device):
    tp = 0
    n = 0
    with torch.no_grad():
        for images, labels in data_loader:
            labels = labels.to(device)
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            n += labels.size(0)
            tp += (predicted == labels).sum()
    return tp / n


def get_loss(model, data_loader, device):
    loss = 0
    n = 0
    with torch.no_grad():
        for images, labels in data_loader:
            labels = labels.to(device)
            images = images.to(device)
            outputs = model(images)
            loss += loss_function(outputs, labels)
            n += labels.size(0)
    return loss / n


class ResNetNetwork(torch.nn.Module):
    def __init__(self):
        super(ResNetNetwork, self).__init__()
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv2d(3, 64, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(inplace=True)
        )
        self.conv_and_pool_1 = torch.nn.Sequential(
            torch.nn.Sequential(
                torch.nn.Conv2d(64, 128, kernel_size=3, padding=1),
                torch.nn.BatchNorm2d(128),
                torch.nn.ReLU(inplace=True)
            ),
            torch.nn.MaxPool2d(kernel_size=2)
        )
        self.res1 = torch.nn.Sequential(
            torch.nn.Sequential(
                torch.nn.Conv2d(128, 128, kernel_size=3, padding=1),
                torch.nn.BatchNorm2d(128),
                torch.nn.ReLU(inplace=True)
            ),
            torch.nn.Sequential(
                torch.nn.Conv2d(128, 128, kernel_size=3, padding=1),
                torch.nn.BatchNorm2d(128),
                torch.nn.ReLU(inplace=True)
            )
        )
        self.conv_and_pool_2 = torch.nn.Sequential(
            torch.nn.Sequential(
                torch.nn.Conv2d(128, 256, kernel_size=3, padding=1),
                torch.nn.BatchNorm2d(256),
                torch.nn.ReLU(inplace=True)
            ),
            torch.nn.MaxPool2d(kernel_size=2)
        )
        self.conv_and_pool_3 = torch.nn.Sequential(
            torch.nn.Sequential(
                torch.nn.Conv2d(256, 512, kernel_size=3, padding=1),
                torch.nn.BatchNorm2d(512),
                torch.nn.ReLU(inplace=True)
            ),
            torch.nn.MaxPool2d(kernel_size=2)
        )
        self.res2 = torch.nn.Sequential(
            torch.nn.Sequential(
                torch.nn.Conv2d(512, 512, kernel_size=3, padding=1),
                torch.nn.BatchNorm2d(512),
                torch.nn.ReLU(inplace=True)
            ),
            torch.nn.Sequential(
                torch.nn.Conv2d(512, 512, kernel_size=3, padding=1),
                torch.nn.BatchNorm2d(512),
                torch.nn.ReLU(inplace=True)
            )
        )
        self.final_pool = torch.nn.MaxPool2d(kernel_size=4)
        self.dense = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(512, 10)
        )

    def forward(self, x):
        result = self.conv1(x)
        result = self.conv_and_pool_1(result)
        result = self.res1(result) + result
        result = self.conv_and_pool_2(result)
        result = self.conv_and_pool_3(result)
        result = self.res2(result) + result
        result = self.final_pool(result)
        result = self.dense(result)
        return result


Network = ResNetNetwork()

loss_function = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(Network.parameters(), lr=learning_rate)


def train(network):
    for epoch in range(epochs):
        start = time.time()
        losses = []
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            outputs = network(images)
            loss = loss_function(outputs, labels)
            losses.append(loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print(f"\rBatch № {i+1}", end="", flush=True)

        duration = time.time() - start
        print(f'\rEpoch {epoch + 1}: loss = {torch.stack(losses).mean()}, accuracy = {get_accuracy(network,train_loader, device)}, time = {duration}')
    print(f'Test accuracy: {get_accuracy(network, test_loader, device)}')
    print(f'Test loss: {get_loss(network, test_loader, device)}')


train(Network)
