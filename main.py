import torch
import torch.nn as nn
from torchvision import transforms
from fastapi import FastAPI, UploadFile, File
import io
import uvicorn
from PIL import Image

class EuroSAT(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
    )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*16*16, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
    )
    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x

transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

test_app = FastAPI()
model = EuroSAT()
model.load_state_dict(torch.load('model (1).pth', map_location='cpu', weights_only=True))
classes = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial', 'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']

@test_app.post('/predict')
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    tensor = transforms(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor)
        prediction = outputs.argmax(dim=1).item()
    return {'prediction': classes[prediction], 'class_index': prediction}

if __name__ == '__main__':
    uvicorn.run(test_app, host='127.0.0.1', port=8000)