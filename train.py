import torch
from torch import optim
from loader import load_data
from model import WasteSegregationModel
from torchvision.transforms import v2
import tqdm



def train(model, train_dataloader, val_dataloader, criterion, optimizer, num_epochs):
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        correct, total = 0, 0
        
        pbar = tqdm.tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc=f'Epoch {epoch+1}/{num_epochs}')
        for batch_idx, (images, labels) in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            pbar.set_postfix({'loss': loss.item()})

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()   
        
        avg_loss = total_loss / len(train_dataloader)
        train_accuracy = correct / total
        
        
        
        model.eval()
        with torch.no_grad():
            correct, total = 0, 0
            val_pbar = tqdm.tqdm(val_dataloader, desc='Validation')
            for images, labels in val_pbar:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}, Training Accuracy: {train_accuracy:.4f}, Validation Accuracy: {accuracy:.4f}")

        model_path = f'waste_segregation_model_epoch_{epoch+1}.pth'
        torch.save(model.state_dict(), model_path)






NUM_CLASSES = 5
NUM_EPOCHS = 75
BATCH_SIZE = 32
IMG_WIDTH, IMG_HEIGHT = 224, 224
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = v2.Compose([
        v2.Resize((IMG_WIDTH, IMG_HEIGHT)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
model = WasteSegregationModel(NUM_CLASSES).to(DEVICE)

CRITERION = torch.nn.CrossEntropyLoss()
OPTIMIZER = optim.Adam(model.parameters(), lr=LEARNING_RATE)
train_dataloader, val_dataloader = load_data(data_dir='RealWaste', transform=transform, batch_size=BATCH_SIZE, img_size=(IMG_WIDTH, IMG_HEIGHT))

train(model, train_dataloader, val_dataloader, CRITERION, OPTIMIZER, NUM_EPOCHS)