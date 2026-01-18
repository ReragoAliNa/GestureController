import urllib.request
import os

url = "https://raw.githubusercontent.com/kazuhito00/hand-gesture-recognition-using-mediapipe/main/model/keypoint_classifier/keypoint.csv"
output_path = "models/external_data.csv"

def download_data():
    print(f"Downloading from {url}...")
    try:
        urllib.request.urlretrieve(url, output_path)
        print(f"Saved to {output_path}")
        
        # Validation: Check first few lines
        with open(output_path, 'r') as f:
            for _ in range(5):
                print(f.readline().strip())
                
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    download_data()
