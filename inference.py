import torch
from torchvision.transforms import v2
from model import WasteSegregationModel

from PIL import Image
import matplotlib.pyplot as plt
import cv2
import time


model_path = 'waste_segregation_model_epoch_10.pth'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = WasteSegregationModel(num_classes=5).to(DEVICE)
state = torch.load(model_path, map_location=DEVICE)
model.load_state_dict(state)
model.eval()


transform = v2.Compose([
        v2.Resize((224, 224)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

if __name__ == "__main__":
    video_capture = cv2.VideoCapture(0)
    prev_time = time.time()
    fps = 0.0
    alpha = 0.9
    while True:
        ret, frame = video_capture.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image)
        input_tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(input_tensor)
            predicted_class = torch.argmax(output, dim=1).item()

        current_time = time.time()
        dt = current_time - prev_time
        prev_time = current_time
        if dt > 0:
            instant_fps = 1.0 / dt
            fps = alpha * fps + (1 - alpha) * instant_fps if fps > 0 else instant_fps

        cv2.putText(frame, f'Predicted: {predicted_class}  FPS: {fps:.1f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow('Waste Segregation Inference', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()



"""
if "__name__" == "__main__":
    image_path = 'test_image.jpg'
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
        predicted_class = torch.argmax(output, dim=1).item()

    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    plt.title(f'Predicted Class: {predicted_class}')
    plt.axis('off')
    plt.show()
"""
    
    