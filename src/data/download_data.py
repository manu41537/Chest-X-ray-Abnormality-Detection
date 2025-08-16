import os
import urllib.request
import tarfile
import zipfile
import shutil
import pandas as pd
from tqdm import tqdm
import ssl
import requests
import numpy as np
from PIL import Image

ssl._create_default_https_context = ssl._create_unverified_context

def download_file(url, destination):
    """Download a file with a progress bar using requests."""
    try:
        response = requests.get(url, stream=True, verify=False, 
                               headers={'User-Agent': 'Mozilla/5.0'}, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        
        with open(destination, 'wb') as file, tqdm(
            desc=os.path.basename(destination),
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    file.write(chunk)
                    bar.update(len(chunk))
        
        return True
    except Exception as e:
        print(f"Failed to download {url}: {str(e)}")
        return False

def create_sample_dataset(target_dir):
    """Create a sample synthetic dataset for testing purposes."""
    print("Creating synthetic sample dataset for testing...")
    
    # Create directories
    os.makedirs(os.path.join(target_dir, 'images'), exist_ok=True)
    
    # Generate sample data
    sample_data = []
    
    # Create some synthetic X-ray like images
    for i in range(50):  # 50 sample images
        # Create a synthetic grayscale image that resembles an X-ray
        img = np.random.randint(50, 200, (224, 224), dtype=np.uint8)
        
        # Add some structure to make it look more X-ray like
        # Add circular chest cavity
        center_x, center_y = 112, 112
        y, x = np.ogrid[:224, :224]
        mask = (x - center_x)**2 + (y - center_y)**2 < 80**2
        img[mask] = np.clip(img[mask] + 30, 0, 255)
        
        # Save as PNG
        img_pil = Image.fromarray(img, 'L')
        img_name = f"sample_{i:03d}.png"
        img_path = os.path.join(target_dir, 'images', img_name)
        img_pil.save(img_path)
        
        # Create label (0 for normal, 1 for abnormal)
        label = 0 if i < 25 else 1  # First 25 normal, rest abnormal
        sample_data.append({'image_path': img_name, 'label': label})
    
    # Create CSV file
    df = pd.DataFrame(sample_data)
    df.to_csv(os.path.join(target_dir, "binary_labels.csv"), index=False)
    
    print(f"Created {len(sample_data)} synthetic sample images")
    return True

def download_nih_dataset(target_dir, sample_only=True):
    """Download the NIH ChestX-ray dataset.
    
    Args:
        target_dir: Directory to save the dataset
        sample_only: If True, download only a small sample of the dataset
    """
    os.makedirs(target_dir, exist_ok=True)
    
    if sample_only:
        # Try to download from NIH, if it fails, create synthetic data
        sample_urls = [
            "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz",
            "https://cloud.githubusercontent.com/assets/12345/sample_chest_xrays.tar.gz"
        ]
        
        success = False
        for url in sample_urls:
            try:
                sample_path = os.path.join(target_dir, "sample_images.tar.gz")
                print(f"Trying to download from {url[:50]}...")
                
                if download_file(url, sample_path):
                    print("Extracting files...")
                    with tarfile.open(sample_path, "r:gz") as tar:
                        tar.extractall(path=target_dir)
                    success = True
                    break
            except Exception as e:
                print(f"Failed to download from {url}: {str(e)}")
                continue
        
        if not success:
            print("Could not download from official sources. Creating synthetic sample dataset...")
            create_sample_dataset(target_dir)
        
        # Try to download metadata, if fails create sample metadata
        try:
            metadata_urls = [
                "https://nihcc.box.com/shared/static/0aowwzs5ldhrceb3qp67ahp0rd1l1etg.xlsx"
            ]
            
            metadata_downloaded = False
            for metadata_url in metadata_urls:
                metadata_path = os.path.join(target_dir, "Data_Entry_2017.xlsx")
                if download_file(metadata_url, metadata_path):
                    # Convert to CSV
                    df = pd.read_excel(metadata_path)
                    df.to_csv(os.path.join(target_dir, "Data_Entry_2017.csv"), index=False)
                    
                    # Create binary labels if not already created
                    if not os.path.exists(os.path.join(target_dir, "binary_labels.csv")):
                        df['Finding Labels'] = df['Finding Labels'].apply(lambda x: 0 if x == 'No Finding' else 1)
                        df.rename(columns={'Finding Labels': 'label', 'Image Index': 'image_path'}, inplace=True)
                        df = df[['image_path', 'label']]
                        df.to_csv(os.path.join(target_dir, "binary_labels.csv"), index=False)
                    
                    metadata_downloaded = True
                    break
            
            if not metadata_downloaded:
                print("Could not download metadata. Using synthetic labels.")
                
        except Exception as e:
            print(f"Metadata download failed: {str(e)}. Using existing or synthetic labels.")
        
        print("Sample dataset prepared successfully!")
    else:
        # Instructions for downloading the full dataset
        print("To download the full NIH ChestX-ray dataset, please visit:")
        print("https://nihcc.app.box.com/v/ChestXray-NIHCC")
        print("\nThe full dataset is approximately 45GB and contains 112,120 X-ray images.")

def download_covidx_dataset(target_dir):
    """Download the COVIDx dataset.
    
    Args:
        target_dir: Directory to save the dataset
    """
    os.makedirs(target_dir, exist_ok=True)
    
    print("The COVIDx dataset requires manual download due to its structure.")
    print("Please visit: https://github.com/lindawangg/COVID-Net/blob/master/docs/COVIDx.md")
    print("Follow the instructions to download and prepare the dataset.")

def prepare_dataset_structure(data_dir, csv_path, output_dir):
    """Organize images into normal/abnormal folders based on labels.
    
    Args:
        data_dir: Directory containing the X-ray images
        csv_path: Path to CSV file with image paths and labels
        output_dir: Directory to save the organized dataset
    """
    os.makedirs(os.path.join(output_dir, 'normal'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'abnormal'), exist_ok=True)
    
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Organizing dataset"):
        # Look for image in multiple possible locations
        possible_paths = [
            os.path.join(data_dir, row['image_path']),
            os.path.join(data_dir, 'images', row['image_path']),
            os.path.join(data_dir, 'images', 'images', row['image_path'])
        ]
        
        img_path = None
        for path in possible_paths:
            if os.path.exists(path):
                img_path = path
                break
        
        if img_path is None:
            print(f"Warning: Image not found: {row['image_path']}")
            continue
        
        # Determine destination folder based on label
        dest_folder = 'normal' if row['label'] == 0 else 'abnormal'
        dest_path = os.path.join(output_dir, dest_folder, os.path.basename(row['image_path']))
        
        # Copy the image
        shutil.copy2(img_path, dest_path)
    
    print(f"Dataset organized into {output_dir}")

if __name__ == "__main__":
    # Create data directory
    data_dir = os.path.join(os.getcwd(), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    # Ask user which dataset to download
    print("Which dataset would you like to download?")
    print("1. NIH ChestX-ray (sample)")
    print("2. NIH ChestX-ray (full - instructions only)")
    print("3. COVIDx (instructions only)")
    
    choice = input("Enter your choice (1-3): ")
    
    if choice == "1":
        nih_dir = os.path.join(data_dir, "nih_sample")
        download_nih_dataset(nih_dir, sample_only=True)
        
        # Organize the dataset
        csv_path = os.path.join(nih_dir, "binary_labels.csv")
        if os.path.exists(csv_path):
            prepare_dataset_structure(
                nih_dir,
                csv_path,
                os.path.join(data_dir, "organized")
            )
        else:
            print("No labels CSV found, skipping dataset organization")
            
    elif choice == "2":
        nih_dir = os.path.join(data_dir, "nih_full")
        download_nih_dataset(nih_dir, sample_only=False)
    elif choice == "3":
        covidx_dir = os.path.join(data_dir, "covidx")
        download_covidx_dataset(covidx_dir)
    else:
        print("Invalid choice. Exiting.")