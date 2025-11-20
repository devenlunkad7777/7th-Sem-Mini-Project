# Semantic Communication System for Image Transmission

This project implements a resource-optimized, end-to-end semantic communication system for image transmission. The system uses a **Semantic Segmentation Encoder**, a **Noisy Channel Model**, and a **SPADE Conditional GAN Decoder** to transmit and reconstruct images efficiently.

---

## **System Architecture**

```
+-----------------+      +---------------------------+      +-----------------+      +----------------------+      +-----------------+
|                 |      |                           |      |                 |      |                      |      |                 |
|  Original Image |----->|  Semantic Segmentation    |----->|   Channel Model |----->|  SPADE Generator     |----->| Reconstructed   |
|                 |      |  Encoder (e.g., DeepLab)  |      |  (e.g., AWGN)   |      |  (Decoder)           |      | Image           |
+-----------------+      +---------------------------+      +-----------------+      +----------------------+      +-----------------+
       |                         | ^                          | ^                          | ^                             |
       |                         | |                          | |                          | |                             |
       |                         | | (Ground Truth SegMap)    | | (Noisy SegMap)            | | (Adversarial Loss)          |
       |                         | |                          | |                          | |                             |
       v                         v |                          v |                          v |                             v
+-----------------+      +---------------------------+      +-----------------+      +----------------------+      +-----------------+
|                 |      |                           |      |                 |      |                      |      |                 |
| Ground Truth    |<-----|  Segmentation Loss (CE)    |      |                 |      |  SPADE Discriminator |<-----| Real/Fake       |
| Segmentation    |      |                           |      |                 |      |                      |      | Classification  |
| Map             |      +---------------------------+      +-----------------+      +----------------------+      +-----------------+
+-----------------+
```

---

## **Features**
- **Semantic Segmentation Encoder**: Extracts meaningful representations of images using DeepLabV3+.
- **Noisy Channel Model**: Simulates real-world impairments like additive white Gaussian noise (AWGN).
- **SPADE Conditional GAN Decoder**: Reconstructs photo-realistic images from noisy segmentation maps.
- **Resource Optimization**: Efficient transmission with low bitrate.
- **Evaluation Metrics**: Includes mIoU, PSNR, and SSIM for semantic fidelity and visual quality.

---

## **Installation**

1. Clone the repository:
   ```bash
   git clone https://github.com/your-repo/semantic_comm_system.git
   cd semantic_comm_system
   ```

2. Install the required libraries:
   ```bash
   pip install torch torchvision torchaudio
   pip install numpy matplotlib scikit-learn tqdm
   ```

3. (Optional) Install `wandb` for experiment tracking:
   ```bash
   pip install wandb
   ```

---

## **Dataset**

- **Cityscapes Dataset**: Download the dataset and place it in the `data/cityscapes/` directory.
  - Structure:
    ```
    data/cityscapes/
    ├── images/
    ├── segmentation/
    ```

---

## **Usage**

### **1. Train the Model**
Run the training script:
```bash
python train.py
```

### **2. Evaluate the Model**
Implement and run the `evaluate.py` script to calculate metrics like mIoU, PSNR, and SSIM.

---

## **Project Structure**
```
semantic_comm_system/
├── data/
│   ├── cityscapes/          # Dataset directory
├── models/
│   ├── encoder.py           # Semantic Segmentation Encoder
│   ├── channel.py           # Noisy Channel Model
│   ├── decoder.py           # SPADE Decoder
├── utils/
│   ├── dataset.py           # Dataset loader
│   ├── losses.py            # Loss functions
├── train.py                 # Training script
└── evaluate.py              # Evaluation script (to be implemented)
```

---

## **Future Work**
- **SPADE Integration**: Adapt the SPADE generator and discriminator.
- **Model Optimization**: Implement model pruning, weight quantization, and adaptive bitrate.
- **Additional Datasets**: Extend support for ADE20K, COCO-Stuff, etc.

---

## **License**
This project is licensed under the MIT License.