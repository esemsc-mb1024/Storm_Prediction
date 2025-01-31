# Predicting the Unpredictable

This repository contains several models that predict various aspects of storm data.

The provided dataset includes four types of satellite storm images taken from the United States:

- **Visible** (VIS)
- **Infrared (Water Vapor)** (IR069)
- **Infrared (Cloud/Surface Temperature)** (IR107)
- **Radar (Vertically Integrated Liquid or VIL)**

These images are captured at 5-minute intervals, with 36 frames available for each of the four channels per storm. Additionally, the dataset includes information about lightning flashes, including the time and location of their occurrence. There are a total of 800 storms in the dataset.

![Satellite storm images](https://github.com/user-attachments/assets/e19be23d-3e8a-46d5-846e-3a911f2a136c)

### Models in this Repository

The repository contains the following four models:

1. **VIL Future Prediction:** Given a sequence of 12 "VIL" images from a single storm, the model generates 12 future "VIL" image predictions.
2. **VIL Prediction with Multiple Channels:** Builds on the previous solution to predict 12 "VIL" images by using additional image channels along with the "VIL" images as input.
3. **VIL Generation from Other Channels:** This model uses a sequence of "VIS," "IR069," and "IR107" images to generate the corresponding sequence of "VIL" images.
4. **Lightning Prediction:** This model uses a sequence of "VIS," "IR069," "IR107," and "VIL" images to predict the location and timing of lightning flashes.

The notebooks provided with the models also discuss their scalability and attempt to explain the underlying mechanisms of their functionality.

### Final submmission
The submission notebooks can be found at the following locations:
The `notebooks-final` directory inside the root directory contains notebooks where each model is ran.
Furthermore, a separate notebook inside that directory, called `surprise_results.ipynb` contains the results for the surprise storms.


### Usage Instructions

To create a virtual environment and run this repository locally, execute the following command from the root of the repository:

```bash
conda env create -f environment.yml
```

Alternatively, you can create an environment manually and install the dependencies with:

```bash
pip install -r requirements.txt
```

### View documentation
Make sure you are running the following from within the environment and have the dependencies installed.
Navigate to the root of the repository and run

```bash
make html  # macOS/Linux
make.bat html  # Windows
```

Finally, open the documentation locally in your browser by running the following:

```bash
open build/html/index.html  # macOS
xdg-open build/html/index.html  # Linux
start build\html\index.html  # Windows (cmd)
```
<img width="1077" alt="Screenshot 2025-01-31 at 08 59 48" src="https://github.com/user-attachments/assets/75b0f479-7e5c-420d-ba76-2dadc77d1174" />

### License

This repository is distributed under the MIT License, which allows for free use, modification, and distribution of the code, provided that the original license and copyright notice are included in all copies or substantial portions of the software.

### Provided Material and Submission Information

- [Project Introduction Slides](https://docs.google.com/presentation/d/1TfCMbso8uVv_xyymKZ02XQw0zAMt9ixM/edit?usp=sharing&ouid=115479103401816059872&rtpof=true&sd=true)
- [Colab Notebook: Example Data Downloading and Exploration](https://colab.research.google.com/drive/1A5o3X2BgpYU-h94dOCpBOqhE64w6AuO9?usp=sharing)
- [Colab Notebook: Surprise Storms - Description and Submission Instructions](https://colab.research.google.com/drive/18dCAJNVnErHZVFSztM-EJnwiVH-Eb3D3?usp=sharing)

Please place your final Jupyter notebooks in a top-level folder called `notebooks-final`. **Note:** We will not run these notebooks when marking them! Be sure to run the notebooks yourself before saving them.
