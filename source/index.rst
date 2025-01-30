.. Lightning Predictions Project - Group Lee documentation master file, created by
   sphinx-quickstart on Thu Jan 30 15:37:11 2025.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Predicting the Unpredictable
============================

This project contains several models that predict various aspects of storm data.

Dataset
-------

The provided dataset includes four types of satellite storm images taken from the United States:

- **Visible** (VIS)
- **Infrared (Water Vapor)** (IR069)
- **Infrared (Cloud/Surface Temperature)** (IR107)
- **Radar (Vertically Integrated Liquid or VIL)**

These images are captured at 5-minute intervals, with 36 frames available for each of the four channels per storm. Additionally, the dataset includes information about lightning flashes, including the time and location of their occurrence. There are a total of 800 storms in the dataset.

Models in this Repository
-------------------------

The repository contains the following four models:

1. **VIL Future Prediction:** Given a sequence of 12 "VIL" images from a single storm, the model generates 12 future "VIL" image predictions.
2. **VIL Prediction with Multiple Channels:** Builds on the previous solution to predict 12 "VIL" images by using additional image channels along with the "VIL" images as input.
3. **VIL Generation from Other Channels:** This model uses a sequence of "VIS," "IR069," and "IR107" images to generate the corresponding sequence of "VIL" images.
4. **Lightning Prediction:** This model uses a sequence of "VIS," "IR069," "IR107," and "VIL" images to predict the location and timing of lightning flashes.

The notebooks provided with the models also discuss their scalability and attempt to explain the underlying mechanisms of their functionality.

Usage Instructions
------------------

To create a virtual environment and run this repository locally, execute the following command from the root of the repository:

.. code-block:: bash

   conda env create -f environment.yml

Alternatively, you can create an environment manually and install the dependencies with:

.. code-block:: bash

   pip install -r requirements.txt

License
-------

This repository is distributed under the MIT License, which allows for free use, modification, and distribution of the code, provided that the original license and copyright notice are included in all copies or substantial portions of the software.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   modules


