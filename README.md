# Find_Circle

Windows GUI tool for testing OpenCV Contrib `EdgeDrawing` circle detection inside a user-selected ROI.

## Features

- Load an image and draw an ROI with the left mouse button
- Zoom with the mouse wheel and pan by dragging with the middle mouse button
- Preview a pixel-diameter measurement with `Ctrl + left drag`
- Tune `EdgeDrawing` parameters manually
- Run automatic calibration against a target diameter and tolerance
- Show or hide detection results

## Project Files

- `edcircles_gui.py`: main GUI application
- `run_edcircles_gui.bat`: Windows launcher for the conda environment
- `environment.yml`: recommended conda environment
- `requirements.txt`: pip fallback dependencies
- `TASK.md`: technical notes and calibration spec
- `samples/`: optional sample images used during development

## Recommended Setup on Another Windows Machine

### Option A: Conda

1. Clone the repository:

   ```powershell
   git clone https://github.com/Leo5050xvjf/Find_Circle.git
   cd Find_Circle
   ```

2. Create the environment:

   ```powershell
   conda env create -f environment.yml
   ```

3. Activate it:

   ```powershell
   conda activate edcircles_gui
   ```

4. Run the GUI:

   ```powershell
   python edcircles_gui.py
   ```

   Or:

   ```powershell
   .\run_edcircles_gui.bat
   ```

### Option B: pip

Use this only if Python 3.10+ and Tkinter are already available on the target machine.

1. Clone the repository:

   ```powershell
   git clone https://github.com/Leo5050xvjf/Find_Circle.git
   cd Find_Circle
   ```

2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Run:

   ```powershell
   python edcircles_gui.py
   ```

## GUI Usage

- Left drag: draw ROI
- Mouse wheel: zoom in/out
- Middle mouse drag: pan image
- `Ctrl + left drag`: temporary diameter measurement preview in pixels
- `Detect Circles`: run detection with the current parameters
- `Auto Calibrate`: search for a better parameter set using the target diameter and tolerance
- `Hide Results`: hide/show detected circles and the best calibration circle

## Notes

- The app requires `opencv-contrib-python`, not plain `opencv-python`, because it uses `cv2.ximgproc.createEdgeDrawing()`.
- Target diameter and tolerance are in pixels.
- The sample images are not required for running the application.
