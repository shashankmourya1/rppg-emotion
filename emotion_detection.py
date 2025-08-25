"""
Human Face Emotion Detection using Microsoft ResNet-50 FERPlus
"""
import cv2
import numpy as np
from PIL import Image
from transformers import pipeline
import sys


class EmotionDetector:
    def __init__(self):
        """Initialize the emotion detector with the FERPlus model."""
        try:
            print("Loading emotion detection model...")
            self.emotion_model = pipeline(
                "image-classification", 
                model="microsoft/resnet-50-ferplus"
            )
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
        
        # Load face cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def detect_faces(self, image):
        """Detect faces in the image using OpenCV."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return faces
    
    def predict_emotion(self, image):
        """Predict emotion from image."""
        try:
            # Convert BGR to RGB (OpenCV uses BGR, PIL uses RGB)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            
            # Get emotion predictions
            results = self.emotion_model(pil_image)
            return results
        except Exception as e:
            print(f"Error in emotion prediction: {e}")
            return []
    
    def capture_and_analyze(self):
        """Capture image from webcam and analyze emotions."""
        print("Initializing camera...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Camera ready! Press 'c' to capture and analyze, 'q' to quit")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read from camera")
                    break
                
                # Detect faces
                faces = self.detect_faces(frame)
                
                # Draw rectangles around faces
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, 'Face', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                # Display the frame
                cv2.imshow('Face Detection - Press "c" to analyze emotion, "q" to quit', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    if len(faces) > 0:
                        print("\nAnalyzing emotion...")
                        # Take the first detected face
                        x, y, w, h = faces[0]
                        face_crop = frame[y:y+h, x:x+w]
                        
                        # Predict emotion
                        emotions = self.predict_emotion(face_crop)
                        
                        print(f"\nEmotion Analysis Results:")
                        print("-" * 40)
                        for emotion in emotions:
                            print(f"{emotion['label']}: {emotion['score']:.4f} ({emotion['score']*100:.2f}%)")
                        print("-" * 40)
                    else:
                        print("No faces detected! Please position your face in front of the camera.")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    def analyze_image(self, image_path):
        """Analyze emotion from a static image file."""
        try:
            image = cv2.imread(image_path)
            if image is None:
                print(f"Error: Could not load image from {image_path}")
                return
            
            faces = self.detect_faces(image)
            
            if len(faces) == 0:
                print("No faces detected in the image")
                return
            
            print(f"Found {len(faces)} face(s) in the image")
            
            for i, (x, y, w, h) in enumerate(faces):
                face_crop = image[y:y+h, x:x+w]
                emotions = self.predict_emotion(face_crop)
                
                print(f"\nFace {i+1} - Emotion Analysis:")
                print("-" * 30)
                for emotion in emotions:
                    print(f"{emotion['label']}: {emotion['score']:.4f} ({emotion['score']*100:.2f}%)")
                print("-" * 30)
        
        except Exception as e:
            print(f"Error analyzing image: {e}")


def main():
    """Main function to run the emotion detector."""
    detector = EmotionDetector()
    
    print("\nFace Emotion Detection System")
    print("=" * 40)
    print("1. Live webcam analysis")
    print("2. Analyze static image")
    print("=" * 40)
    
    choice = input("Choose option (1 or 2): ").strip()
    
    if choice == "1":
        detector.capture_and_analyze()
    elif choice == "2":
        image_path = input("Enter image path: ").strip()
        detector.analyze_image(image_path)
    else:
        print("Invalid choice. Please run the script again.")


if __name__ == "__main__":
    main()
