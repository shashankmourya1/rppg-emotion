# Human Face Emotion Detection

A Python project for real-time human face emotion detection using Microsoft's ResNet-50 FERPlus model and OpenCV.

## Features

- **Real-time emotion detection** from webcam
- **Static image analysis** from files
- **Face detection** using OpenCV Haar Cascades
- **Multiple emotion classification** with confidence scores
- **User-friendly interface** with live preview

## Supported Emotions

The Microsoft ResNet-50 FERPlus model can detect the following emotions:
- Neutral
- Happiness
- Surprise
- Sadness
- Anger
- Disgust
- Fear
- Contempt

## Installation

1. **Clone or download this project**

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Option 1: Jupyter Notebook (Recommended)

Launch Jupyter and use the interactive notebook:
```bash
jupyter notebook emotion_detection.ipynb
```

**Features:**
- 📊 Interactive visualizations with matplotlib
- 🔘 Click-to-capture button for easy testing
- 📈 Beautiful emotion analysis charts
- 🖼️ Support for both webcam and static images
- 📝 Step-by-step guided experience

### Option 2: Python Script

Run the command-line script:
```bash
python emotion_detection.py
```

**Options:**
1. **Live Webcam Analysis**:
   - Select option 1
   - Position your face in front of the camera
   - Press 'c' to capture and analyze your current expression
   - Press 'q' to quit

2. **Static Image Analysis**:
   - Select option 2
   - Provide the path to an image file
   - The system will detect faces and analyze emotions for each face

## Requirements

- Python 3.7+
- Webcam (for live analysis)
- Internet connection (for first-time model download)

## Dependencies

- `transformers`: For the FERPlus emotion detection model
- `torch`: PyTorch backend for transformers
- `opencv-python`: For face detection and camera access
- `Pillow`: For image processing
- `numpy`: For numerical operations
- `jupyter`: For interactive notebook experience
- `ipywidgets`: For interactive UI components
- `matplotlib`: For beautiful visualizations and charts

## Model Information

This project uses the **microsoft/resnet-50-ferplus** model from Hugging Face:
- Based on ResNet-50 architecture
- Trained on the FER+ dataset
- Provides confidence scores for 8 different emotions
- High accuracy for facial emotion recognition

## Troubleshooting

### Camera Issues
- Make sure your webcam is not being used by another application
- Try running the script with administrator/sudo privileges if camera access is denied

### Model Download Issues
- Ensure you have a stable internet connection for the first run
- The model (~100MB) will be downloaded automatically on first use

### Face Detection Issues
- Ensure good lighting conditions
- Face should be clearly visible and facing the camera
- Try adjusting the distance from the camera

## Performance Notes

- The model download happens only on the first run
- Face detection runs in real-time
- Emotion analysis takes 1-2 seconds per face
- Better results with well-lit, frontal face images

## License

This project uses the Microsoft ResNet-50 FERPlus model which is available under the MIT license.

## Contributing

Feel free to submit issues and enhancement requests!
