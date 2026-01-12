# Human Activity Detection

A web application that detects and classifies human activities in videos using computer vision and deep learning techniques.

## Overview

This project implements a human activity recognition system that analyzes video content to identify and classify various human activities such as walking, jumping, waving, etc. The system combines pose estimation with LSTM-based classification to recognize temporal patterns in human movements.

## Features

- Web-based interface for easy video upload and analysis
- Real-time human activity detection and classification
- Pose estimation using Detectron2
- LSTM-based activity classification
- Support for various video formats (MP4)
- Downloadable results with activity annotations

## Requirements

- Python 3.7+
- Flask
- OpenCV
- PyTorch
- Detectron2
- NumPy
- TorchVision
- PyTorch Lightning

## Installation

1. Clone or download this repository
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Install Detectron2 following the official installation guide:
   ```bash
   # For CPU-only version
   pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cpu/torch1.13/index.html
   ```

4. Ensure you have a pre-trained model in the `models/` directory named `saved_model.ckpt`

## Usage

1. Run the application:
   ```bash
   python app.py
   ```

2. Open your browser and navigate to `http://127.0.0.1:5000`

3. Upload a video file or use the sample video

4. Click the "Start Activity Analysis" button to begin processing

5. View the results and download the annotated video if desired

## Project Structure

```
Human Activity Detection/
├── app.py              # Main Flask application
├── requirements.txt    # Python dependencies
├── src/
│   ├── lstm.py       # LSTM model implementation
│   └── video_analyzer.py # Video analysis functions
├── models/            # Pre-trained models directory
├── templates/         # HTML templates
│   └── index.html
├── static/            # Static assets (CSS, JS, images)
└── README.md
```

## How It Works

1. **Pose Estimation**: The system uses Detectron2 to estimate human poses in each frame
2. **Feature Extraction**: Key points from the pose estimation are extracted as features
3. **Temporal Classification**: LSTM model processes the sequence of features to classify activities
4. **Result Visualization**: Activities are annotated on the video frames

## Model Architecture

The system uses:
- **Detectron2** for pose estimation (Keypoint R-CNN model)
- **LSTM Network** for temporal activity classification
- **Flask** for web interface

## Supported Activities

The model can detect and classify various human activities including:
- Walking
- Running
- Jumping
- Waving
- Clapping
- And more based on training data

## Limitations

- Requires good lighting conditions for accurate pose detection
- Performance may vary with occluded subjects
- Processing time depends on video length
- CPU inference might be slow for long videos

## License

This project is available for educational purposes.