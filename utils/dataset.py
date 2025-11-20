import os
from torch.utils.data import Dataset
from PIL import Image

class CityscapesDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.segmentation_paths = []

        # Populate image and segmentation paths
        for root, _, files in os.walk(os.path.join(root_dir, 'images')):
            for file in files:
                if file.endswith('.png') or file.endswith('.jpg'):
                    self.image_paths.append(os.path.join(root, file))
                    seg_file = file.replace('images', 'segmentation')
                    self.segmentation_paths.append(os.path.join(root_dir, 'segmentation', seg_file))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        segmentation = Image.open(self.segmentation_paths[idx])

        if self.transform:
            image = self.transform(image)
            segmentation = self.transform(segmentation)

        return image, segmentation