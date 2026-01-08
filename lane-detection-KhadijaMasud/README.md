# Lane Detection Pipeline — README

This README provides a **general overview of the lane detection pipeline**, including:

* Folder structure
* Step-by-step processing pipeline
* Manual implementations (no OpenCV built-ins for Canny/Hough)
* How to run the code
* Expected inputs/outputs
* Notes for debugging and extending the project

---

## 📁 Project Structure

```
project_root/
│
├── src/
│   ├── hsv.py
│   ├── canny_process.py
│   ├── roi.py
│   ├── hough.py
│   ├── linear.py
│   ├── main.py
│
├── images/
│   
│      ├── img1.png
│      ├── img2.png
│      └── ...
│  
│
├── README.md
└── requirements.txt
```

---

## 🔧 Requirements

Install Python packages:

```
pip install numpy matplotlib pillow
```

*(No OpenCV is used for core algorithms—only for optional display.)*

---

## 🛠️ Step-by-Step Pipeline

This pipeline represents the **manual lane detection system** you developed.

### **1️⃣ Load Image**

### **2️⃣ Convert to Grayscale + Apply Manual Gaussian Blur**

### **3️⃣ Manual Canny Edge Detection**

### **4️⃣ Region of Interest (ROI) Mask**

### **5️⃣ Manual Hough Transform for Line Detection**

### **6️⃣ Post-Filtering of Lines**

### **7️⃣ Linear Regression for Each Lane Boundary**

### **8️⃣ Draw Final Lane Lines on Image**

## ▶️ How to Run

### **Option A — Run full pipeline on all images**

```
python src/main.py --input_folder images/input --output_folder images/output
```

### **Option B — Process a single image**

```
python src/main.py --image images/input/road1.png
```

---

## 🧪 Outputs

The output includes:

* `edge.png` → after manual Canny
* `roi_edges.png` → masked edges
* `hough_space.png` (optional) → visual accumulator
* `final_lanes.png` → final drawn lane boundaries

---
