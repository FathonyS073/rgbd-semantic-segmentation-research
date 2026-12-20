
# RGB-D Computer Vision Research

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Computer Vision](<https://img.shields.io/badge/Research-Computer%20Vision-orange>)
![RGB-D](https://img.shields.io/badge/Data-RGB--D-green)
![Status](<https://img.shields.io/badge/Status-In%20Progress-yellow>)

## 1. Research Overview

This repository documents the ongoing development of an RGB-D computer vision research project as part of my master's research preparation.

The project focuses on investigating RGB and depth information for computer vision applications through systematic dataset analysis, data preprocessing, model development, and experimental evaluation.

This repository is maintained as a research development log to ensure transparency, reproducibility, and systematic documentation throughout the research process.

## 2. Research Objectives

- Investigate the characteristics of RGB-D datasets.
- Validate dataset integrity and consistency across modalities.
- Analyze RGB, depth, and annotation information.
- Develop a reproducible data preprocessing pipeline.
- Implement and evaluate baseline computer vision models.
- Investigate the potential contribution of depth information to model performance.
- Develop and evaluate a proposed research approach.

## 3. Dataset

The current research utilizes the GMRPD dataset.

### Dataset Characteristics

| Modality  | Number of Files | Resolution  | Image Format     |
| --------- | --------------: | ----------- | ---------------- |
| RGB       |           3,896 | 1280 × 720 | RGB              |
| Depth U16 |           3,896 | 1280 × 720 | 16-bit grayscale |
| Depth U8  |           3,896 | 1280 × 720 | 8-bit grayscale  |
| Label     |           3,896 | 1280 × 720 | Grayscale        |

The initial dataset audit confirms that all 3,896 compared samples have consistent spatial dimensions across the four modalities.

Further investigations are required to validate pixel-level correspondence, depth characteristics, and annotation integrity.

### Dataset Availability

The original dataset and processed dataset files are not included in this repository.

Users must obtain the dataset from its official source and comply with the applicable dataset license and usage restrictions.

## 4. Research Workflow

The research is organized into the following stages:

1. Dataset acquisition
2. Dataset auditing and validation
3. Exploratory data analysis
4. Data preprocessing
5. Baseline model implementation
6. Proposed method development
7. Experimental evaluation
8. Results analysis and documentation

## 5. Repository Structure

```text
rgbd-computer-vision-research/
│
├── audit_dataset/
│   ├── audit_gmrpd_01.py
│   └── audit_gmrpd_02.py
│
├── preprocessing/
├── models/
├── training/
├── evaluation/
├── visualization/
├── configs/
├── docs/
│
├── requirements.txt
├── .gitignore
└── README.md
```

The repository structure will evolve as the research progresses. Some directories represent planned development stages.

## 6. Research Progress

| Stage                                  | Status      |
| -------------------------------------- | ----------- |
| Dataset acquisition                    | Completed   |
| Dataset structure inspection           | In Progress |
| Image format and resolution validation | Completed   |
| Cross-modality dimension validation    | Completed   |
| Pixel-level correspondence analysis    | Pending     |
| Depth value analysis                   | Pending     |
| Annotation integrity analysis          | Pending     |
| Data preprocessing                     | Planned     |
| Baseline model development             | Planned     |
| Proposed method development            | Planned     |
| Model training                         | Planned     |
| Experimental evaluation                | Planned     |

## 7. Initial Dataset Audit Results

The initial dataset audit identified the following characteristics:

- Total samples compared: 3,896.
- Total image files across four modalities: 15,584.
- Image resolution: 1280 × 720 pixels.
- Consistent spatial dimensions across all compared samples.
- Number of dimension mismatches: 0.
- Availability of both 16-bit and 8-bit depth representations.

These findings establish an initial foundation for subsequent dataset validation and preprocessing.

Consistent image dimensions alone do not guarantee accurate spatial alignment or valid pixel-level correspondence between modalities.

## 8. Environment Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/rgbd-computer-vision-research.git
cd rgbd-computer-vision-research
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies once the dependency file is available:

```bash
pip install -r requirements.txt
```

Configure the local dataset path before executing the research scripts.

## 9. Running the Dataset Audit

```bash
python audit_dataset/audit_gmrpd_01.py
```

```bash
python audit_dataset/audit_gmrpd_02.py
```

## 10. Research Reproducibility

This repository aims to support research reproducibility through:

- Version-controlled source code.
- Documented dataset validation procedures.
- Consistent experimental configurations.
- Systematic evaluation protocols.
- Transparent documentation of experimental findings.

Dataset files, trained model weights, and large experimental outputs are excluded from version control.

## 11. Research Status

**Current stage: Dataset Auditing and Validation**

This project is under active development. Research objectives, methodologies, experimental configurations, and repository structure may be refined as the research progresses.

The current implementation does not represent a finalized research methodology or validated model performance.

## 12. Author

**Fathony**

Research Interests:

- Computer Vision
- RGB-D Image Processing
- Deep Learning
- Artificial Intelligence
- Multimodal Learning

## 13. License and Usage

The source code license has not yet been finalized.

Third-party datasets and resources remain subject to their respective licenses and usage policies.

---

*This repository serves as a continuous record of academic research development, experimentation, and technical implementation.*
