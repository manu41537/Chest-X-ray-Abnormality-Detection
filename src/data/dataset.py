import os
import numpy as np
import pandas as pd
import cv2
from tensorflow.keras.utils import Sequence, to_categorical
from sklearn.model_selection import train_test_split


class ChestXrayDataset:
    """Class to handle the chest X-ray dataset loading and preprocessing."""
    
    def __init__(self, data_dir, csv_path=None, img_size=(224, 224)):
        """Initialize the dataset handler.
        
        Args:
            data_dir: Directory containing the X-ray images
            csv_path: Path to CSV file with image paths and labels
            img_size: Target size for the images (height, width)
        """
        self.data_dir = data_dir
        self.img_size = img_size
        
        if csv_path and os.path.exists(csv_path):
            self.df = pd.read_csv(csv_path)
        else:
            # If no CSV provided, scan the directory structure
            self.df = self._create_dataframe_from_directory()
    
    def _create_dataframe_from_directory(self):
        """Create a dataframe from directory structure.
        Assumes data_dir has subdirectories 'normal' and 'abnormal'.
        """
        image_paths = []
        labels = []
        
        # Process normal images
        normal_dir = os.path.join(self.data_dir, 'normal')
        if os.path.exists(normal_dir):
            for img_name in os.listdir(normal_dir):
                if img_name.endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join('normal', img_name))
                    labels.append(0)  # 0 for normal
        
        # Process abnormal images
        abnormal_dir = os.path.join(self.data_dir, 'abnormal')
        if os.path.exists(abnormal_dir):
            for img_name in os.listdir(abnormal_dir):
                if img_name.endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join('abnormal', img_name))
                    labels.append(1)  # 1 for abnormal
        
        return pd.DataFrame({
            'image_path': image_paths,
            'label': labels
        })
    
    def split_dataset(self, test_size=0.2, val_size=0.2, random_state=42):
        """Split the dataset into training, validation and test sets."""
        # First split: separate test set
        train_val_df, test_df = train_test_split(
            self.df, test_size=test_size, random_state=random_state, stratify=self.df['label']
        )
        
        # Second split: separate validation set from training set
        train_df, val_df = train_test_split(
            train_val_df, test_size=val_size, random_state=random_state, stratify=train_val_df['label']
        )
        
        return train_df, val_df, test_df
    
    def get_data_generators(self, batch_size=32, augment_training=True):
        """Create data generators for training, validation and test sets."""
        train_df, val_df, test_df = self.split_dataset()
        
        train_gen = XrayDataGenerator(
            train_df, self.data_dir, self.img_size, batch_size, augment=augment_training
        )
        
        val_gen = XrayDataGenerator(
            val_df, self.data_dir, self.img_size, batch_size, augment=False
        )
        
        test_gen = XrayDataGenerator(
            test_df, self.data_dir, self.img_size, batch_size, augment=False
        )
        
        return train_gen, val_gen, test_gen


class XrayDataGenerator(Sequence):
    """Data generator for chest X-ray images."""
    
    def __init__(self, dataframe, data_dir, img_size, batch_size, augment=False, **kwargs):
        """Initialize the data generator.
        
        Args:
            dataframe: Pandas dataframe with image paths and labels
            data_dir: Base directory for the images
            img_size: Target size for the images (height, width)
            batch_size: Batch size for training
            augment: Whether to apply data augmentation
        """
        # ✅ CRITICAL FIX: This line prevents the pickle error
        super().__init__(**kwargs)
        
        self.dataframe = dataframe
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.augment = augment
        self.n = len(dataframe)
        self.indexes = np.arange(self.n)
    
    def __len__(self):
        """Return the number of batches per epoch."""
        return int(np.ceil(self.n / self.batch_size))
    
    def __getitem__(self, index):
        """Generate one batch of data."""
        # Generate indexes of the batch
        batch_indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        
        # Get the batch data
        batch_df = self.dataframe.iloc[batch_indexes]
        
        # Initialize batch arrays
        batch_x = np.zeros((len(batch_df), self.img_size[0], self.img_size[1], 1))
        batch_y = np.zeros((len(batch_df), 1))
        
        # Load and preprocess images
        for i, (_, row) in enumerate(batch_df.iterrows()):
            img_path = os.path.join(self.data_dir, row['image_path'])
            img = self._load_and_preprocess_image(img_path)
            
            if self.augment:
                img = self._apply_augmentation(img)
            
            batch_x[i] = img
            batch_y[i] = row['label']
        
        return batch_x, batch_y
    
    def on_epoch_end(self):
        """Updates indexes after each epoch."""
        np.random.shuffle(self.indexes)
    
    def _load_and_preprocess_image(self, img_path):
        """Load and preprocess an image."""
        # Read image in grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        # Resize to target size
        img = cv2.resize(img, self.img_size)
        
        # Normalize pixel values to [0, 1]
        img = img / 255.0
        
        # Add channel dimension
        img = np.expand_dims(img, axis=-1)
        
        return img
    
    def _apply_augmentation(self, img):
        """Apply data augmentation to an image."""
        # Random rotation (up to 15 degrees)
        if np.random.random() > 0.5:
            angle = np.random.uniform(-15, 15)
            h, w = img.shape[0:2]
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, rotation_matrix, (w, h))
        
        # Random horizontal flip
        if np.random.random() > 0.5:
            img = cv2.flip(img, 1)
        
        # Random brightness/contrast adjustment
        if np.random.random() > 0.5:
            alpha = np.random.uniform(0.8, 1.2)  # Contrast control
            beta = np.random.uniform(-0.1, 0.1)  # Brightness control
            img = np.clip(alpha * img + beta, 0, 1)
        
        # Add channel dimension back if lost during augmentation
        if len(img.shape) == 2:
            img = np.expand_dims(img, axis=-1)
        
        return img
